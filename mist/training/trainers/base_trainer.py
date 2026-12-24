"""Base trainer class for MIST."""

import contextlib
import copy
import json
import math
import os
import random
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rich
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rich.table import Table
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from mist.loss_functions.alpha_schedulers import (
    get_alpha_scheduler,
    get_default_scheduler_config,
)
from mist.loss_functions.deep_supervision_wrapper import DeepSupervisionLoss
from mist.loss_functions.loss_registry import check_loss_params, get_loss
from mist.loss_functions.losses.dice import DiceLoss
from mist.models.model_loader import (
    load_pretrained_encoder,
    validate_encoder_compatibility,
)
from mist.models.model_registry import canonical_architecture, get_model_from_registry
from mist.training import config_validation, patch_planning, precision_test, training_utils
from mist.training.lr_schedulers.lr_scheduler_registry import get_lr_scheduler
from mist.training.optimizers.optimizer_registry import get_optimizer
from mist.training.planning_constants import PlanningConstants
from mist.training.trainers.trainer_constants import TrainerConstants
from mist.utils import data_format, hardware, io, progress_bar, zarr_config
from mist.utils.console import (
    console,
    print_error,
    print_info,
    print_section_header,
    print_success,
    print_warning,
)


class BaseTrainer(ABC):
    """Base trainer that provides common functionality for training models."""

    def __init__(self, mist_args):
        """Initialize the trainer class."""
        self.mist_args = mist_args
        self.results_dir = Path(self.mist_args.results).expanduser().resolve()
        # Preprocessed data, from --numpy or --zarr. numpy_dir is kept for NumPy
        # data, and None for a Zarr store.
        self.data = data_format.from_args(self.mist_args)
        self.numpy_dir = Path(self.data.location) if self.data.format == data_format.NUMPY else None
        self.models_dir = self.results_dir / "models"
        self.logs_dir = self.results_dir / "logs"
        self.checkpoints_dir = self.results_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        # Required files.
        paths_csv = self.results_dir / "train_paths.csv"
        self.paths = pd.read_csv(paths_csv)

        self.config_json = self.results_dir / "config.json"
        self.config = io.read_json_file(self.config_json)

        # Point out mistakes from editing the file by hand. This runs once, since
        # spawned training processes don't rerun __init__.
        for problem in config_validation.find_config_problems(self.config):
            print_warning(f"config.json: {problem}")
        if self.numpy_dir is not None:
            for problem in training_utils.preprocessed_data_problems(self.numpy_dir):
                print_warning(problem)
        slow_half_precision = hardware.slow_half_precision_warning()
        if slow_half_precision is not None:
            print_warning(slow_half_precision)

        # Snapshot config before CLI overrides so resume checks can compare.
        _original_config = copy.deepcopy(self.config)

        # Merge command line overrides into the config.
        self._overwrite_config_from_args()

        # Set up console early so _check_resume_overrides can print.
        self.console = rich.console.Console()

        # Warn or raise if --resume is combined with config-altering overrides.
        if getattr(self.mist_args, "resume", False):
            self._check_resume_overrides(_original_config)

        # Fail now, not after data setup, on a misspelled loss parameter.
        if self.config["training"]["loss"].get("params"):
            self._loss_params()

        # Resolve hardware configuration.
        self._update_num_gpus_in_config()

        # Plan the patch and batch size the first time training runs; later runs
        # reuse them, with a warning if they don't suit this machine's GPU.
        self._resolve_patch_and_batch()

        # Set up batch size based on the number of GPUs.
        self.batch_size = self.config["training"]["batch_size_per_gpu"] * max(
            1, self.config["training"]["hardware"]["num_gpus"]
        )

        # Prepare folds.
        self._setup_folds()
        from mist.training import data_loading_planning

        first_fold = self.config["training"].get("folds")
        fold = first_fold[0] if first_fold else 0
        data_loading_planning.resolve_runtime(
            self.config, self.data, getattr(self, "folds", {}).get(fold, {})
        )
        zarr_config.record_runtime(self.config, self.data)
        io.write_json_file(self.config_json, self.config)

        # Set up validation loss.
        self.validation_loss = DiceLoss(exclude_background=True)

        # Validate pretrained encoder config if provided. This runs once in
        # the main process before any spawned training processes start, so
        # incompatible configs fail fast.
        self._validate_pretrained_config()

    def __getstate__(self):
        """Customize pickling so mp.spawn can serialize this object."""
        state = self.__dict__.copy()
        # Drop unpicklable attributes (contain thread locks, file handles, etc.)
        state["console"] = None
        return state

    def __setstate__(self, state):
        """Recreate transient/unpicklable attributes after unpickling."""
        self.__dict__.update(state)
        # Recreate the console on the child process.
        if self.__dict__.get("console") is None:
            self.console = rich.console.Console()

    @abstractmethod
    def build_dataloaders(self, fold_data, rank, world_size):
        """Abstract method to build data loaders for training and validation."""
        raise NotImplementedError(  # pragma: no cover
            "build_dataloaders method must be implemented in the subclass."
        )

    @abstractmethod
    def training_step(self, **kwargs):
        """Abstract method for training step."""
        raise NotImplementedError(  # pragma: no cover
            "training_step method must be implemented in the subclass."
        )

    @abstractmethod
    def validation_step(self, **kwargs):
        """Abstract method for validation step."""
        raise NotImplementedError(  # pragma: no cover
            "validation_step method must be implemented in the subclass."
        )

    def _set_seed(self, seed: int) -> None:
        """Seed Python, NumPy, and PyTorch RNGs (DDP-aware).

        Uses the provided base `seed`, offset by the process rank so that each
        rank gets a distinct but reproducible RNG stream. Also sets
        PYTHONHASHSEED for consistent hashing across runs.
        """
        # Determine rank (works before/after dist.init_process_group).
        rank = int(os.environ.get("RANK", 0))
        try:
            if dist.is_initialized():
                rank = dist.get_rank()
        except (AttributeError, RuntimeError, ValueError, TypeError):
            # torch.distributed may be unavailable or not yet initialized;
            # keep the rank read from the RANK environment variable above.
            pass

        final_seed = int(seed) + int(rank)

        # Python and env.
        os.environ["PYTHONHASHSEED"] = str(final_seed)
        random.seed(final_seed)

        # NumPy.
        np.random.seed(final_seed)

        # PyTorch (CPU & CUDA).
        torch.manual_seed(final_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(final_seed)
            torch.cuda.manual_seed_all(final_seed)

    def _overwrite_config_from_args(self):
        """Overwrite certain config parameters from command line arguments."""
        # Overwrite model settings from command line arguments.
        # Overwrite the architecture if if is specified in command line
        # arguments.
        if self.mist_args.model is not None:
            self.config["model"]["architecture"] = self.mist_args.model

        # Overwrite the patch size if it is specified in command line arguments.
        if self.mist_args.patch_size is not None:
            self.config["spatial_config"]["patch_size"] = [
                int(dim) for dim in self.mist_args.patch_size
            ]

        # Overwrite training parameters from command line arguments.
        # If the user specified to run only on certain folds, then update the
        # configuration with which folds to use.
        if self.mist_args.folds is not None:
            # Check that the folds are a subset of the enumeration of the
            # total number of folds.
            if not set(self.mist_args.folds).issubset(
                set(range(self.config["training"]["nfolds"]))
            ):
                raise ValueError(
                    "Folds specified in command line arguments must be a "
                    "subset of [0, 1, ..., nfolds-1]. Found folds: "
                    f"{self.mist_args.folds}."
                )
            self.config["training"]["folds"] = [int(fold) for fold in self.mist_args.folds]

        # If the user specifies a number of epochs, then update the
        # configuration with the number of epochs.
        if self.mist_args.epochs is not None:
            self.config["training"]["epochs"] = int(self.mist_args.epochs)

        # If the user specifies a different batch size to use on each GPU,
        # then update the configuration with the new batch size.
        if self.mist_args.batch_size_per_gpu is not None:
            self.config["training"]["batch_size_per_gpu"] = int(self.mist_args.batch_size_per_gpu)

        # Overwrite the loss function and its parameters if specified in
        # command line arguments.
        # Overwrite the loss function name.
        if self.mist_args.loss is not None:
            loss_config = self.config["training"]["loss"]
            if self.mist_args.loss != loss_config["name"] and loss_config.get("params"):
                # Most parameters belong to the previous loss. exclude_background
                # means the same thing for every loss with a CE term, so it
                # carries over; Dice alone needs the background.
                old_params = loss_config["params"]
                shared = () if self.mist_args.loss == "dice" else ("exclude_background",)
                loss_config["params"] = {k: v for k, v in old_params.items() if k in shared}
                cleared = {k: v for k, v in old_params.items() if k not in shared}
                if cleared:
                    print_warning(
                        f"--loss {self.mist_args.loss}: clearing training.loss.params "
                        f"{cleared}, which were set for '{loss_config['name']}'."
                    )
            loss_config["name"] = self.mist_args.loss

        # Overwrite the composite loss weighting if specified. Populate with
        # scheduler defaults so users can see and tune all available params.
        if self.mist_args.composite_loss_weighting is not None:
            self.config["training"]["loss"]["composite_loss_weighting"] = (
                get_default_scheduler_config(self.mist_args.composite_loss_weighting)
            )

        # Overwrite the optimizer and its parameters if specified in command
        # line arguments.
        if self.mist_args.optimizer is not None:
            self.config["training"]["optimizer"] = self.mist_args.optimizer

        if self.mist_args.l2_penalty is not None:
            self.config["training"]["l2_penalty"] = float(self.mist_args.l2_penalty)

        # Overwrite the learning rate scheduler and its parameters if specified
        # in command line arguments.
        if self.mist_args.learning_rate is not None:
            self.config["training"]["learning_rate"] = float(self.mist_args.learning_rate)

        if self.mist_args.lr_scheduler is not None:
            self.config["training"]["lr_scheduler"] = self.mist_args.lr_scheduler

        if getattr(self.mist_args, "warmup_epochs", None) is not None:
            self.config["training"]["warmup_epochs"] = int(self.mist_args.warmup_epochs)

        # Overwrite the validation percentage if specified in command line.
        if self.mist_args.val_percent is not None:
            self.config["training"]["val_percent"] = float(self.mist_args.val_percent)

        # Overwrite how often validation runs if specified in command line.
        if getattr(self.mist_args, "validate_every", None) is not None:
            self.config["training"]["validate_every"] = int(self.mist_args.validate_every)

        # Overwrite the cap on held-out validation cases if specified.
        if getattr(self.mist_args, "max_val_cases", None) is not None:
            self.config["training"]["max_val_cases"] = int(self.mist_args.max_val_cases)

        # Resolve AMP against the current hardware. BF16 autocast is only
        # hardware-accelerated on Ampere or newer GPUs; downgrade to FP32 on
        # pre-Ampere/CPU. Resolving here (once, in the parent process) persists
        # the effective value to config.json so every training step and all
        # downstream inference read a hardware-appropriate setting. "auto" waits
        # for _resolve_patch_and_batch, which needs the plan to choose.
        if self.config["training"]["amp"] != "auto":
            self.config["training"]["amp"] = hardware.resolve_amp(self.config["training"]["amp"])

        # Resolve the communication backend against the current hardware, the
        # same way: "auto" becomes "nccl" on CUDA/ROCm (ROCm routes "nccl"
        # transparently to RCCL) or "gloo" on CPU-only hardware, while an
        # explicit value from config.json is left untouched. Resolved here
        # for the same reason as AMP -- the analyze-time machine that wrote
        # the original config may differ from the train-time machine.
        hw = self.config["training"]["hardware"]
        workers = getattr(self.mist_args, "num_cpu_workers", None)
        if workers is not None:
            hw["num_cpu_workers"] = workers
            if workers != "auto":
                self.config.get("planning", {}).get("data_loading", {})["workers_auto"] = False
        hw["communication_backend"] = hardware.resolve_communication_backend(
            hw["communication_backend"]
        )

        # "auto" and 2.x's "dali" become the generic loader. `.get(..., "auto")`
        # tolerates a config.json written before this key existed at all.
        hw["data_loader"] = hardware.resolve_data_loader(hw.get("data_loader", "auto"))

        # Write the updated configuration to the config.json file.
        io.write_json_file(self.config_json, self.config)

    def _check_resume_overrides(self, original_config: dict[str, Any]) -> None:
        """Warn or raise when --resume is combined with config-altering flags.

        Architecture and patch-size changes are incompatible with a saved
        checkpoint (weights won't load) and raise immediately. Changes to
        loss, optimizer, or learning-rate schedule alter training dynamics
        mid-run and emit a yellow warning so the user can make an informed
        decision.

        Args:
            original_config: Deep copy of the config as it was on disk before
                any CLI overrides were applied.
        """
        new = self.config
        old = original_config

        # --- Hard errors: checkpoint weights will not load ----------------
        incompatible = []
        old_arch = canonical_architecture(old["model"]["architecture"])
        new_arch = canonical_architecture(new["model"]["architecture"])
        if old_arch != new_arch:
            incompatible.append(
                f"  --model: '{old_arch}' → '{new_arch}' (checkpoint weights are incompatible)"
            )

        old_patch = old["spatial_config"]["patch_size"]
        new_patch = new["spatial_config"]["patch_size"]
        if old_patch != new_patch:
            incompatible.append(
                f"  --patch-size: {old_patch} → {new_patch} (checkpoint weights are incompatible)"
            )

        if incompatible:
            raise ValueError(
                "--resume is set but the following overrides are incompatible "
                "with the saved checkpoint:\n"
                + "\n".join(incompatible)
                + "\nRemove these flags or start a fresh run with --overwrite."
            )

        # --- Warnings: training dynamics change mid-run -------------------
        warnings = []
        tr_old = old["training"]
        tr_new = new["training"]

        if tr_old["loss"]["name"] != tr_new["loss"]["name"]:
            warnings.append(f"  --loss: '{tr_old['loss']['name']}' → '{tr_new['loss']['name']}'")

        old_params = tr_old["loss"].get("params") or {}
        new_params = tr_new["loss"].get("params") or {}
        if old_params != new_params:
            warnings.append(f"  training.loss.params: {old_params} → {new_params}")

        old_clw = tr_old["loss"]["composite_loss_weighting"]
        new_clw = tr_new["loss"]["composite_loss_weighting"]
        if old_clw != new_clw:
            warnings.append(f"  --composite-loss-weighting: {old_clw} → {new_clw}")

        if tr_old["optimizer"] != tr_new["optimizer"]:
            warnings.append(f"  --optimizer: '{tr_old['optimizer']}' → '{tr_new['optimizer']}'")

        if tr_old["learning_rate"] != tr_new["learning_rate"]:
            warnings.append(
                f"  --learning-rate: {tr_old['learning_rate']} → {tr_new['learning_rate']}"
            )

        if tr_old["lr_scheduler"] != tr_new["lr_scheduler"]:
            warnings.append(
                f"  --lr-scheduler: '{tr_old['lr_scheduler']}' → '{tr_new['lr_scheduler']}'"
            )

        old_warmup = tr_old.get("warmup_epochs", 0)
        new_warmup = tr_new.get("warmup_epochs", 0)
        if old_warmup != new_warmup:
            warnings.append(f"  --warmup-epochs: {old_warmup} → {new_warmup}")

        if tr_old["l2_penalty"] != tr_new["l2_penalty"]:
            warnings.append(f"  --l2-penalty: {tr_old['l2_penalty']} → {tr_new['l2_penalty']}")

        if tr_old["val_percent"] != tr_new["val_percent"]:
            warnings.append(
                f"  --val-percent: {tr_old['val_percent']} → {tr_new['val_percent']} "
                "(changes the validation split and whether the best or final "
                "model is saved)"
            )

        old_every = tr_old.get("validate_every", 1)
        new_every = tr_new.get("validate_every", 1)
        if old_every != new_every:
            warnings.append(f"  --validate-every: {old_every} → {new_every}")

        if warnings:
            print_warning(
                "--resume is set but the following overrides change training "
                "configuration from the saved run. Training dynamics may be "
                "inconsistent from the resumed epoch onwards."
            )
            for w in warnings:
                print_info(w)
            print_info("")

    def _update_num_gpus_in_config(self) -> None:
        """Get the number of GPUs (CUDA/ROCm) and add it to the configuration.

        CPU-only hardware has no GPU count to report: num_gpus is set to 0
        there, rather than raising. Downstream batch-size math
        (`max(1, num_gpus)`, just below) and `fit()`'s own CPU world_size
        fallback already treat 0 the same as a single process.
        """
        if hardware.get_accelerator_type() == "cpu":
            self.config["training"]["hardware"]["num_gpus"] = 0
            io.write_json_file(self.config_json, self.config)
            return

        # CUDA/ROCm: torch.cuda.is_available() is already known True here --
        # that's exactly what makes get_accelerator_type() return something
        # other than "cpu" -- so device_count() is meaningful. A count of 0
        # despite is_available() being True would mean torch itself is
        # reporting an inconsistent state (e.g. a driver/container
        # misconfiguration), which is still worth a clear error.
        num_gpus = torch.cuda.device_count()
        if num_gpus <= 0:
            raise ValueError(
                "torch.cuda.is_available() is True but device_count() == 0. "
                "Check CUDA_VISIBLE_DEVICES or container runtime GPU flags"
            )

        self.config["training"]["hardware"]["num_gpus"] = num_gpus
        io.write_json_file(self.config_json, self.config)

    def _reset_plan_if_network_changed(self) -> None:
        """Mark a saved plan for replanning if it was made for a different network.

        A patch that suits one network may not suit another. Only values that came
        from the plan are reset; anything set by hand, on the command line or in
        config.json, is kept. An alias and the name it stands for are the same
        network. --resume never gets here with a changed network, since
        _check_resume_overrides rejects it. A precision that MIST chose is chosen
        again, since which is faster can depend on the network.
        """
        planning = self.config.get("planning")
        if not planning or "architecture" not in planning:
            return
        architecture = self.config["model"]["architecture"]
        if canonical_architecture(planning["architecture"]) == canonical_architecture(architecture):
            return

        spatial = self.config["spatial_config"]
        training = self.config["training"]
        if spatial["patch_size"] == planning.get("patch_size"):
            spatial["patch_size"] = patch_planning.AUTO
        if training["batch_size_per_gpu"] == planning.get("batch_size_per_gpu"):
            training["batch_size_per_gpu"] = patch_planning.AUTO
        if planning.get("amp_auto"):
            training["amp"] = "auto"
        print_info(
            f"The saved plan was made for {planning['architecture']}, so planning again for "
            f"{architecture}. Values set by hand are kept."
        )

    def _resolve_patch_and_batch(self) -> None:
        """Plan any "auto" patch, batch size, or precision and save them to config.json."""
        spatial = self.config["spatial_config"]
        training = self.config["training"]
        self._reset_plan_if_network_changed()

        # Any GPU has a choice to make: BF16, FP32, or FP16 with BF16 hardware, and
        # FP32 or FP16 without. Planning starts from the default, BF16 or FP32.
        amp_auto = training["amp"] == "auto"
        test_precision = amp_auto and patch_planning.detect_gpu_memory_bytes()[1] > 0
        if amp_auto:
            training["amp"] = hardware.resolve_amp("auto")

        plan_needed = patch_planning.is_auto(spatial["patch_size"]) or patch_planning.is_auto(
            training["batch_size_per_gpu"]
        )
        if not (plan_needed or test_precision):
            print_info(
                f"Using patch {spatial['patch_size']} and batch size "
                f"{training['batch_size_per_gpu']} per GPU from config.json."
            )
            if amp_auto:
                io.write_json_file(self.config_json, self.config)
            patch_planning.check_plan_fits(
                self.config, patch_was_set=getattr(self.mist_args, "patch_size", None) is not None
            )
            return

        architecture = self.config["model"]["architecture"]
        num_gpus = max(1, training["hardware"]["num_gpus"])
        memory = patch_planning.detect_gpu_memory_bytes()[0]
        gib = 1024**3
        planned_for = (
            memory if memory is not None else (PlanningConstants.DEFAULT_GPU_MEMORY_GB * gib)
        )
        if test_precision:
            precision = "BF16, FP32, or FP16" if training["amp"] else "FP32 or FP16"
        else:
            precision = {hardware.FP16: "FP16", True: "BF16", False: "FP32"}[
                training["amp"] if training["amp"] == hardware.FP16 else bool(training["amp"])
            ]

        budget_gb = patch_planning.memory_budget_gb(self.config)
        usable = planned_for * PlanningConstants.MEMORY_FRACTION
        gpu = (
            f"this {planned_for / gib:.1f} GiB GPU"
            if memory is not None
            else f"an assumed {planned_for / gib:.1f} GiB GPU, since none was found"
        )
        target = (
            f"{usable / gib:.1f} GiB, 90% of {gpu}"
            if budget_gb is None
            else f"a budget of {budget_gb:g} GiB on {gpu}"
        )

        print_section_header("Planning patch and batch size")
        print_info(f"Planning {architecture} for {target}, {precision}.")
        with console.status("Estimating GPU memory..."):
            plan = patch_planning.plan_for_config(self.config, len(self.paths), num_gpus)
        if test_precision:
            plan = self._choose_precision(plan, planned_for, num_gpus)
        spatial["patch_size"] = plan.patch_size
        training["batch_size_per_gpu"] = plan.batch_size_per_gpu

        self.config.setdefault("planning", {}).update(
            {
                "architecture": architecture,
                "patch_size": plan.patch_size,
                "batch_size_per_gpu": plan.batch_size_per_gpu,
                "gpu_memory_gb": round(planned_for / gib, 1),
                "memory_budget_gb": budget_gb,
                "amp": training["amp"]
                if training["amp"] == hardware.FP16
                else bool(training["amp"]),
                "amp_auto": amp_auto,
                "estimated_gpu_memory_gb": round(plan.estimated_bytes / gib, 1),
            }
        )
        io.write_json_file(self.config_json, self.config)
        print_success(
            f"Patch {plan.patch_size}, batch size {plan.batch_size_per_gpu} per GPU, about "
            f"{plan.estimated_bytes / gib:.1f} GiB estimated. Saved to config.json."
        )
        if plan.estimated_bytes > usable:
            print_warning(
                f"This may not fit in {usable / gib:.1f} GiB, even at the smallest patch."
            )

    def _choose_precision(
        self, default_plan: patch_planning.Plan, memory: float, num_gpus: int
    ) -> patch_planning.Plan:
        """Time the candidate precisions, set training.amp, and return the winner's plan.

        Args:
            default_plan: The plan for the default precision, training.amp as resolved
                from "auto": BF16 with BF16 hardware, else FP32.
            memory: Memory of the GPU training will run on.
            num_gpus: Number of GPUs that will train.

        Returns:
            The plan for the chosen precision.
        """
        training = self.config["training"]
        default = training["amp"]
        candidates = [True, False, hardware.FP16] if default else [False, hardware.FP16]
        plans = {}
        for amp in candidates:
            if amp == default:
                plans[amp] = default_plan
                continue
            config = {**self.config, "training": {**training, "amp": amp}}
            plans[amp] = patch_planning.plan_for_config(config, len(self.paths), num_gpus)
        with console.status("Timing training precisions..."):
            choice = precision_test.choose_precision(
                self.config["model"]["architecture"],
                {**self.config["model"]["params"], **self.config["spatial_config"]},
                plans,
                memory,
                hardware.resolve_compile(training.get("compile", False)),
            )
        print_info(choice.reason)
        training["amp"] = choice.amp
        return plans[choice.amp]

    def _validate_pretrained_config(self) -> None:
        """Validate pretrained encoder compatibility if --pretrained-weights set.

        Runs once in the main process before training starts so that config
        mismatches fail fast rather than inside a spawned worker.
        """
        pretrained_weights = getattr(self.mist_args, "pretrained_weights", None)
        pretrained_config_path = getattr(self.mist_args, "pretrained_config", None)

        if not pretrained_weights:
            return

        if not pretrained_config_path:
            warnings.warn(
                "--pretrained-weights is set but --pretrained-config was not "
                "provided. Skipping encoder compatibility validation.",
                stacklevel=2,
            )
            return

        source_config = io.read_json_file(pretrained_config_path)
        validate_encoder_compatibility(source_config, self.config)

    def _loss_params(self) -> dict[str, Any]:
        """Keyword arguments for the loss: training.loss.params plus what MIST sets.

        Raises:
            ValueError: If training.loss.params names a parameter the loss
                doesn't accept, or one MIST sets itself.
        """
        loss_config = self.config["training"]["loss"]
        loss_name = loss_config["name"]
        params = loss_config.get("params") or {}
        spacing_aware = loss_name in TrainerConstants.SPACING_AWARE_LOSSES
        check_loss_params(
            loss_name,
            get_loss(loss_name),
            params,
            reserved=TrainerConstants.SPACING_LOSS_PARAMS if spacing_aware else (),
        )
        loss_params = dict(params)
        if spacing_aware:
            loss_params["sddl_spacing_xyz"] = self.config["spatial_config"]["target_spacing"]
        return loss_params

    def _use_dtms(self) -> bool:
        """Return True when the selected loss requires distance transform maps."""
        return self.config["training"]["loss"]["name"] in TrainerConstants.DTM_AWARE_LOSSES

    def _setup_folds(self) -> None:
        """Setup data paths and parameters for a specific fold.

        Args:
            fold: The fold number to set up data for.
        """
        # Get fold setup from the paths dataframe. For each fold, we will
        # create a dictionary with the training and validation images and
        # labels. If we are using distance transform maps, we will also
        # create a dictionary with the training distance transform maps. We will
        # also determine the number of training steps per epoch, which is
        # max(250, len(train_images) // batch_size).
        training = self.config["training"]
        self.folds = {}
        for fold in range(training["nfolds"]):
            self.folds[fold] = {}
            train_ids = list(self.paths.loc[self.paths["fold"] != fold]["id"])
            test_ids = list(self.paths.loc[self.paths["fold"] == fold]["id"])

            # Get list of training images and labels.
            train_images = training_utils.get_data_paths(self.data, data_format.IMAGE, train_ids)
            train_labels = training_utils.get_data_paths(self.data, data_format.LABEL, train_ids)

            # Get list of validation images and labels.
            val_images = training_utils.get_data_paths(self.data, data_format.IMAGE, test_ids)
            val_labels = training_utils.get_data_paths(self.data, data_format.LABEL, test_ids)

            # If we are using distance transform maps, get the list of training
            # distance transform maps.
            train_dtms = None
            if self._use_dtms():
                train_dtms = training_utils.get_data_paths(self.data, data_format.DTM, train_ids)

            # Split training data into training and validation sets if the
            # validation percentage is greater than zero. The idea here is to
            # leave the original validation set as an unseen test set and use
            # the smaller partition of the training dataset as the validation
            # set to pick the best model.
            if training["val_percent"] > 0.0:
                split_inputs = [train_images, train_labels]
                if self._use_dtms():
                    split_inputs.append(train_dtms)

                splits = train_test_split(
                    *split_inputs,
                    test_size=training["val_percent"],
                    random_state=training["seed"],
                )

                # Unpack while handling optional DTMs.
                (train_images, val_images, train_labels, val_labels, *maybe_dtms) = splits
                if self._use_dtms():
                    train_dtms, _ = maybe_dtms

                if len(val_images) < TrainerConstants.MIN_VAL_CASES_FOR_SELECTION:
                    print_warning(
                        f"Fold {fold}: val_percent={training['val_percent']} holds "
                        f"out only {len(val_images)} of {len(train_images) + len(val_images)} "
                        "training cases for validation, so selecting the best "
                        "model will be noisy. Consider a larger val_percent or "
                        "val_percent 0.0 to use the final-epoch model."
                    )

            else:
                val_images, val_labels = self._capped_validation_cases(fold, val_images, val_labels)

            # Sanity check the fold data.
            training_utils.sanity_check_fold_data(
                fold=fold,
                train_images=train_images,
                train_labels=train_labels,
                val_images=val_images,
                val_labels=val_labels,
                train_dtms=train_dtms,
            )

            # Save the fold configuration.
            self.folds[fold]["train_images"] = train_images
            self.folds[fold]["train_labels"] = train_labels
            self.folds[fold]["val_images"] = val_images
            self.folds[fold]["val_labels"] = val_labels
            self.folds[fold]["train_dtms"] = train_dtms
            self.folds[fold]["steps_per_epoch"] = max(
                training["min_steps_per_epoch"],
                math.ceil(len(train_images) / max(1, self.batch_size)),
            )

    def _capped_validation_cases(
        self, fold: int, val_images: list[str], val_labels: list[str]
    ) -> tuple[list[str], list[str]]:
        """Keep at most training.max_val_cases held-out cases for validation.

        Without a validation split, validation only tracks the held-out fold and
        never chooses the model, and on large datasets scoring every held-out
        case with sliding-window inference can take longer than training. The
        cases kept are chosen from training.seed and the fold, so every
        validation scores the same ones. test_on_fold still predicts every
        held-out case. At least one case per GPU is kept.
        """
        cap = self.config["training"].get("max_val_cases")
        if cap is None:
            return val_images, val_labels
        cap = max(int(cap), self.config["training"]["hardware"].get("num_gpus") or 1)
        if len(val_images) <= cap:
            return val_images, val_labels
        seed = self.config["training"]["seed"] + fold
        keep = sorted(random.Random(seed).sample(range(len(val_images)), cap))
        return [val_images[i] for i in keep], [val_labels[i] for i in keep]

    def _build_model(self) -> nn.Module:
        """Construct the model from the configuration (before device placement).

        Merges spatial_config so adaptive architectures receive patch_size and
        target_spacing alongside model-specific params.
        """
        model_kwargs = {
            **self.config["model"]["params"],
            **self.config["spatial_config"],
        }
        return get_model_from_registry(self.config["model"]["architecture"], **model_kwargs)

    def _print_training_summary(self, world_size: int) -> None:
        """Print a one-time summary of the training configuration (rank 0)."""
        model = self._build_model()
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        rows = training_utils.training_summary_rows(self.config, num_params, world_size)
        table = Table(title="Training configuration", show_header=False)
        table.add_column(style="bold")
        table.add_column()
        for label, value in rows:
            table.add_row(label, value)
        self.console.print(table)

    def build_components(self, rank: int, world_size: int) -> dict[str, Any]:
        """Build the model, loss function, and optimizer components."""
        training = self.config["training"]

        # Build the model from the configuration.
        model = self._build_model()

        # Load pretrained encoder weights if requested. This runs on every rank
        # so each process starts from the same initialization.
        pretrained_weights = getattr(self.mist_args, "pretrained_weights", None)
        if pretrained_weights:
            strategy = getattr(self.mist_args, "input_channel_strategy", "average")
            model, transfer_summary = load_pretrained_encoder(model, pretrained_weights, strategy)
            if rank == 0:
                n_loaded = len(transfer_summary["loaded"])
                n_applied = len(transfer_summary["channel_strategy_applied"])
                n_skipped = len(transfer_summary["skipped"])
                transferred_keys = set(
                    transfer_summary["loaded"] + transfer_summary["channel_strategy_applied"]
                )
                # Count each tensor once: some models register the same
                # parameter under two names (e.g., ResEnc's ConvNormAct holds
                # its convolution as both "conv" and "all_modules.0"), and
                # those keys share storage.
                model_sd = model.state_dict()
                unique_tensors = {
                    model_sd[k].data_ptr(): model_sd[k].numel()
                    for k in transferred_keys
                    if k in model_sd
                }
                loaded_scalars = sum(unique_tensors.values())
                print_info(
                    f"Pretrained encoder loaded from {pretrained_weights}\n"
                    f"  Loaded:                   {n_loaded} tensors "
                    f"({loaded_scalars:,} scalar parameters)\n"
                    f"  Channel strategy applied: {n_applied} tensor(s) "
                    f"(input conv adapted via '{strategy}')\n"
                    f"  Skipped:                  {n_skipped} tensor(s) "
                    f"(shape mismatch — kept random init)"
                )

        use_ddp = world_size > 1
        # Make batch normalization compatible with DDP. This only matters if
        # the model uses batch normalization layers. None of the current MIST
        # models use batch normalization, but this is a good practice to
        # ensure compatibility with DDP if a new model is added in the future.
        if use_ddp:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

        # Send model to device: "cuda:<rank>" on CUDA and ROCm, "cpu" on CPU.
        model.to(hardware.get_device_for_rank(rank))

        # Compile in place rather than with torch.compile(model), whose wrapper would
        # add "_orig_mod." to the name of every weight in the checkpoints. Configs
        # from before this setting don't have it, and train as they always have.
        if hardware.resolve_compile(training.get("compile", False)):
            if getattr(model, "supports_compile", True):
                model.compile()
            elif rank == 0:
                print_warning(
                    f"{type(model).__name__} uses dynamic meshes; running without torch.compile."
                )

        # Set up model for distributed data parallel training. device_ids only
        # makes sense for a CUDA/ROCm rank. fit() always trains on one process on
        # CPU-only hardware; the multi-process regression test reaches this
        # on CPU by spawning run_cross_validation itself, so CI can run real DDP.
        if use_ddp:
            on_cpu = hardware.get_accelerator_type() == "cpu"
            model = DDP(model, device_ids=None if on_cpu else [rank])

        # Get loss function. First get the loss function from the registry.
        # We then wrap it in a DeepSupervisionLoss, which will handle
        # deep supervision if the model supports it.
        loss_name = training["loss"]["name"]
        loss_cls = get_loss(loss_name)
        loss_function = loss_cls(**self._loss_params())
        loss_function = DeepSupervisionLoss(loss_function)

        # Build the alpha scheduler for composite losses. Only applies when the
        # selected loss blends two terms via alpha (e.g. bl, gsl, cldice).
        clw_cfg = training["loss"]["composite_loss_weighting"]
        if loss_name in TrainerConstants.COMPOSITE_LOSSES and clw_cfg is not None:
            composite_loss_weighting = get_alpha_scheduler(
                clw_cfg["name"],
                num_epochs=training["epochs"],
                **clw_cfg.get("params", {}),
            )
        else:
            composite_loss_weighting = None

        # Get the optimizer.
        optimizer = get_optimizer(
            name=training["optimizer"],
            params=model.parameters(),
            learning_rate=training["learning_rate"],
            weight_decay=training["l2_penalty"],
            eps=TrainerConstants.OPTIMIZER_EPS,
        )

        # Get learning rate scheduler.
        lr_scheduler = get_lr_scheduler(
            name=training["lr_scheduler"],
            optimizer=optimizer,
            epochs=training["epochs"],
            warmup_epochs=training.get("warmup_epochs", 0),
        )

        return {
            "model": model,
            "loss_function": loss_function,
            "composite_loss_weighting": composite_loss_weighting,
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
            "grad_scaler": self._grad_scaler(training["amp"] == hardware.FP16),
            "nonfinite_steps": 0,
            "epoch": 0,
            "global_step": 0,
            "best_val_loss": np.inf,
            "smoothed_val_loss": None,
            "alpha": 0.5,
        }

    @staticmethod
    def _grad_scaler(enabled: bool) -> torch.amp.GradScaler:
        """Return a gradient scaler, which does nothing unless enabled for FP16."""
        device = "cpu" if hardware.get_accelerator_type() == "cpu" else "cuda"
        return torch.amp.GradScaler(device, enabled=enabled)

    def _leave_fp16_if_failing(self, state: dict[str, Any], mean_loss: float, rank: int) -> bool:
        """Check FP16 training after a step, and leave FP16 if it keeps failing.

        Gradient scaling skips the occasional step whose gradients overflow, so a
        single NaN or inf loss is expected. Many in a row, or a gradient scale
        that keeps shrinking, mean FP16 isn't working for this run, so the rest
        of the fold trains in BF16 if the GPU has it, or FP32. Every rank sees the
        same loss and gradients, so all of them decide the same way.

        Args:
            state: The training state.
            mean_loss: This step's loss, averaged across ranks.
            rank: This process's rank.

        Returns:
            Whether training is still in FP16 and so the loss needn't stop it.
        """
        scaler = state["grad_scaler"]
        if not scaler.is_enabled():
            return False
        finite = bool(np.isfinite(mean_loss))
        state["nonfinite_steps"] = 0 if finite else state["nonfinite_steps"] + 1
        too_many = state["nonfinite_steps"] >= TrainerConstants.FP16_MAX_NONFINITE_STEPS
        collapsed = scaler.get_scale() < TrainerConstants.FP16_MIN_GRAD_SCALE
        if not (too_many or collapsed):
            return True

        fallback = hardware.bf16_supported()
        self.config["training"]["amp"] = fallback
        state["grad_scaler"] = self._grad_scaler(False)
        state["nonfinite_steps"] = 0
        if rank == 0:
            reason = (
                f"{TrainerConstants.FP16_MAX_NONFINITE_STEPS} steps in a row had a NaN or inf loss"
                if too_many
                else "the gradient scale kept shrinking"
            )
            print_warning(
                f"FP16 training isn't working for this fold: {reason}. Training the rest "
                f"of the fold in {'BF16' if fallback else 'FP32'}. Set training.amp to "
                'false or "auto" in config.json to avoid FP16.'
            )
        return finite

    def _checkpoint_path(self, fold: int) -> Path:
        """Return the checkpoint path for a given fold."""
        return self.checkpoints_dir / f"fold_{fold}_checkpoint.pt"

    def save_checkpoint(self, fold: int, state: dict[str, Any]) -> None:
        """Save a training checkpoint for the given fold (rank 0 only).

        Saves the current model weights, optimizer, and LR scheduler states
        alongside training bookkeeping (epoch, global step, best validation
        loss) so that training can be resumed exactly from this point.

        Args:
            fold: The fold index being trained.
            state: The current training state dictionary.
        """
        model = state["model"]
        unwrapped = model.module if hasattr(model, "module") else model
        checkpoint = {
            "fold": fold,
            "epoch": state["epoch"],
            "global_step": state["global_step"],
            "best_val_loss": state["best_val_loss"],
            "smoothed_val_loss": state["smoothed_val_loss"],
            "model_state_dict": unwrapped.state_dict(),
            "optimizer_state_dict": state["optimizer"].state_dict(),
            "lr_scheduler_state_dict": state["lr_scheduler"].state_dict(),
            "grad_scaler_state_dict": state["grad_scaler"].state_dict(),
        }
        # Write to a temp file then atomically rename so a mid-write SIGKILL
        # never leaves a corrupted checkpoint on disk.
        path = self._checkpoint_path(fold)
        tmp = path.with_suffix(".tmp")
        torch.save(checkpoint, tmp)
        tmp.rename(path)

    def load_checkpoint(self, fold: int, state: dict[str, Any]) -> bool:
        """Load a training checkpoint into state (all ranks).

        Restores model weights, optimizer, and LR scheduler states from the
        latest checkpoint for the given fold. If no checkpoint exists, returns
        False and leaves state unchanged.

        Args:
            fold: The fold index being trained.
            state: The training state dictionary to restore into.

        Returns:
            True if a checkpoint was loaded, False if none was found.
        """
        path = self._checkpoint_path(fold)
        if not path.exists():
            return False

        # map_location="cpu": without it, torch.load tries to recreate
        # tensors on whatever device type they were saved from, which
        # crashes outright if that device type isn't available on this
        # machine (e.g. resuming a checkpoint saved during CUDA or ROCm
        # training on a CPU-only machine, or moving a job between a CUDA
        # and a ROCm node). Loading to CPU first is always safe regardless
        # of whether this run is actually on the same device type as the
        # original save -- load_state_dict() below moves values onto each
        # destination tensor's own (possibly CUDA/ROCm) device automatically,
        # the same safe pattern mist/models/model_loader.py already uses.
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")

        # Restore model weights (unwrap DDP before loading).
        model = state["model"]
        unwrapped = model.module if hasattr(model, "module") else model
        unwrapped.load_state_dict(checkpoint["model_state_dict"])

        # Restore optimizer and scheduler states.
        state["optimizer"].load_state_dict(checkpoint["optimizer_state_dict"])
        state["lr_scheduler"].load_state_dict(checkpoint["lr_scheduler_state_dict"])

        # The gradient scale carries on where it was, in FP16. Checkpoints from
        # before FP16 support, or saved outside FP16, have no scale to restore.
        scaler_state = checkpoint.get("grad_scaler_state_dict")
        if scaler_state and state["grad_scaler"].is_enabled():
            state["grad_scaler"].load_state_dict(scaler_state)

        # Restore bookkeeping — epoch is incremented so the loop starts on the
        # next unfinished epoch.
        state["epoch"] = checkpoint["epoch"] + 1
        state["global_step"] = checkpoint["global_step"]
        state["best_val_loss"] = checkpoint["best_val_loss"]
        # Checkpoints written before 2.5.0 have no smoothed loss; smoothing
        # restarts from the next validation.
        state["smoothed_val_loss"] = checkpoint.get("smoothed_val_loss")

        return True

    def setup(self, rank: int, world_size: int) -> None:
        """Initialize the process group for distributed training."""
        if dist.is_initialized() or world_size == 1:
            return

        # Set the environment variables for distributed training.
        hw = self.config["training"]["hardware"]
        os.environ["MASTER_ADDR"] = hw["master_addr"]
        os.environ["MASTER_PORT"] = str(hw["master_port"])

        init_kwargs = {}
        if hardware.get_accelerator_type() != "cpu":
            # device_id tells NCCL/RCCL which GPU this rank's collective ops
            # (e.g. barrier()) run on explicitly, instead of relying on the
            # ambient "current CUDA device" set by train_fold's
            # torch.cuda.set_device(rank) call just before this -- silences a
            # UserWarning on newer torch versions and is what that warning
            # itself recommends. Gloo (CPU, no GPU devices) has no
            # equivalent concept.
            init_kwargs["device_id"] = torch.device("cuda", rank)

        dist.init_process_group(
            hw["communication_backend"],
            rank=rank,
            world_size=world_size,
            **init_kwargs,
        )

    # Clean up processes after distributed training
    def cleanup(self) -> None:
        """Clean up processes after distributed training."""
        if dist.is_initialized():
            dist.destroy_process_group()

    @staticmethod
    def _save_model(state: dict[str, Any], model_name: str) -> None:
        """Save the model weights used for inference (rank 0 only).

        Unwraps DDP so the weights load cleanly in non-DDP contexts.
        """
        model = state["model"]
        to_save = model.module if hasattr(model, "module") else model
        torch.save(to_save.state_dict(), model_name)

    def _update_best_model(
        self, state: dict[str, Any], val_mean_loss: float, model_name: str
    ) -> None:
        """Smooth the validation loss and save the model if it improved.

        The loss is smoothed with an exponential moving average so that a
        single lucky epoch does not pick the model.

        Args:
            state: The current training state dictionary.
            val_mean_loss: Mean validation loss for this epoch.
            model_name: Path to save the best model to.
        """
        decay = TrainerConstants.VAL_LOSS_EMA_DECAY
        previous = state["smoothed_val_loss"]
        smoothed = (
            val_mean_loss
            if previous is None or not np.isfinite(previous)
            else decay * previous + (1.0 - decay) * val_mean_loss
        )
        state["smoothed_val_loss"] = smoothed

        if smoothed < state["best_val_loss"]:
            print_success(
                f"Smoothed validation loss improved from "
                f"{state['best_val_loss']:.4f} to {smoothed:.4f} "
                f"(this epoch: {val_mean_loss:.4f})"
            )
            state["best_val_loss"] = smoothed
            self._save_model(state, model_name)
        else:
            print_info(
                f"Smoothed validation loss did not improve ({smoothed:.4f}; "
                f"this epoch: {val_mean_loss:.4f})."
            )

    def train_fold(self, fold: int, rank: int, world_size: int) -> None:
        """Generic training loop for a single fold."""
        # Set up for distributed training.
        use_ddp = world_size > 1
        if hardware.get_accelerator_type() != "cpu":
            torch.cuda.set_device(rank)
        self.setup(rank, world_size)

        # Set random seed for reproducibility.
        self._set_seed(self.config["training"]["seed"])

        # Get the fold data.
        fold_data = self.folds[fold]
        if use_ddp and len(fold_data["val_images"]) < world_size:
            raise ValueError(
                "Not enough validation data for the number of GPUs. "
                "Ensure that the validation set is large enough for the number "
                "of GPUs being used or reduce the number of GPUs."
            )
        val_steps = math.ceil(len(fold_data["val_images"]) / max(1, world_size))

        # Model selection and validation frequency. Only a validation split
        # carved from the training data (val_percent > 0) may pick the best
        # model; otherwise the held-out fold would choose its own model and
        # bias the cross-validation results.
        training = self.config["training"]
        select_best = training["val_percent"] > 0.0
        validate_every = training.get("validate_every", 1)
        last_epoch = training["epochs"] - 1

        # Build components for the fold.
        state = self.build_components(rank=rank, world_size=world_size)

        # Resume from checkpoint if requested.
        if getattr(self.mist_args, "resume", False):
            loaded = self.load_checkpoint(fold, state)
            if rank == 0:
                if loaded:
                    print_info(f"Resuming fold {fold} from epoch {state['epoch']}")
                else:
                    print_warning(f"No checkpoint found for fold {fold}, starting from scratch.")

        # Build data loaders for the fold.
        train_loader, val_loader = self.build_dataloaders(
            fold_data=self.folds[fold],
            rank=rank,
            world_size=world_size,
        )

        # Only log metrics on first process (i.e., rank 0).
        if rank == 0:
            # Compute running averages for training and validation losses.
            running_train_loss = training_utils.RunningMean()
            running_val_loss = training_utils.RunningMean()

            # Set up tensorboard summary writer.
            logs_writer = SummaryWriter(str(self.logs_dir / f"fold_{fold}"))

            # Path for the model used for inference: the best model when a
            # validation split is held out, otherwise the final-epoch model.
            model_name = str(self.models_dir / f"fold_{fold}.pt")

        # Stop training flag if we encounter nan or inf losses. Same
        # accelerator-aware device as build_components()'s model.to() above.
        stop_training = torch.tensor(
            [0], dtype=torch.int, device=hardware.get_device_for_rank(rank)
        )

        # Start training for the specified number of epochs.
        for epoch in range(state["epoch"], self.config["training"]["epochs"]):
            # Update the epoch in the state.
            state["epoch"] = epoch

            # Compute alpha once per epoch so training_step doesn't repeat it.
            clw = state["composite_loss_weighting"]
            state["alpha"] = clw(epoch) if clw is not None else 0.5

            # Set up model for training.
            state["model"].train()
            stats_model = state["model"].module if use_ddp else state["model"]
            if hasattr(stats_model, "reset_training_stats"):
                stats_model.reset_training_stats()

            # Run the training steps for this epoch. Rank 0 shows a progress
            # bar; other ranks run the same steps silently.
            pb_ctx = (
                progress_bar.TrainProgressBar(
                    current_epoch=epoch + 1,
                    fold=fold,
                    epochs=self.config["training"]["epochs"],
                    train_steps=fold_data["steps_per_epoch"],
                )
                if rank == 0
                else contextlib.nullcontext()
            )
            with pb_ctx as pb:
                for _ in range(fold_data["steps_per_epoch"]):
                    # Get a batch of training data.
                    batch = train_loader.next()[0]

                    # Compute loss and perform training step.
                    loss = self.training_step(state=state, data=batch)

                    # Update the global step in the state.
                    state["global_step"] += 1

                    # Detach and aggregate across all ranks (mean).
                    with torch.no_grad():
                        loss_det = loss.detach()
                        if use_ddp:
                            dist.all_reduce(loss_det, op=dist.ReduceOp.SUM)
                            mean_loss = (loss_det / world_size).item()
                        else:
                            mean_loss = loss_det.item()

                    # Check for NaN/Inf and flag for early exit. FP16 training
                    # tolerates some, since gradient scaling skips those steps.
                    if self._leave_fp16_if_failing(state, mean_loss, rank):
                        pass
                    elif not np.isfinite(mean_loss):
                        if rank == 0:
                            print_error("Stopping training: Detected NaN or inf loss value!")
                        stop_training[0] = 1

                    # Update running average and progress bar (rank 0 only). A
                    # skipped FP16 step's loss would spoil the average.
                    if rank == 0:
                        if np.isfinite(mean_loss):
                            running_train_loss(mean_loss)
                        train_mean_loss = running_train_loss.result()
                        pb.update(
                            loss=train_mean_loss,
                            lr=state["optimizer"].param_groups[0]["lr"],
                        )

            # Broadcast stop flag so all ranks exit together if needed.
            if use_ddp:
                dist.broadcast(stop_training, src=0)
            if stop_training.item() == 1:
                if rank == 0:
                    logs_writer.close()
                # Note: the process group is NOT torn down here. It is shared
                # across every fold run_cross_validation loops over in this
                # process, and is only destroyed once, after that loop exits
                # (see run_cross_validation). Destroying and re-creating it
                # per fold raced ranks against each other (one rank could
                # start re-initializing for the next fold while another was
                # still tearing down the previous group) and produced
                # intermittent NCCL "connection refused" crashes between
                # folds on multi-GPU runs.
                return  # Exit training early.

            # Update learning rate scheduler.
            state["lr_scheduler"].step()

            # Wait for all processes to finish the training part of the epoch.
            if use_ddp:
                dist.barrier()

            # Validate every `validate_every` epochs. With a validation split,
            # always validate the last epoch too, since it can be the best model.
            # Without one, skip the last epoch: test_on_fold predicts every
            # held-out case right after training.
            run_validation = ((epoch + 1) % validate_every == 0 or epoch == last_epoch) and (
                select_best or epoch != last_epoch
            )

            # Run the validation steps for this epoch. Rank 0 shows a progress
            # bar and tracks the loss; other ranks run silently.
            if run_validation:
                state["model"].eval()
                with torch.inference_mode():
                    pbv_ctx = (
                        progress_bar.ValidationProgressBar(val_steps)
                        if rank == 0
                        else contextlib.nullcontext()
                    )
                    with pbv_ctx as pbv:
                        for _ in range(val_steps):
                            # Get a batch of validation data.
                            batch = val_loader.next()[0]

                            # Compute validation loss.
                            val_loss = self.validation_step(state=state, data=batch)

                            # Aggregate mean across ranks.
                            val_det = val_loss.detach()
                            if use_ddp:
                                dist.all_reduce(val_det, op=dist.ReduceOp.SUM)
                                mean_val = (val_det / world_size).item()
                            else:
                                mean_val = val_det.item()

                            # Update running average and progress bar (rank 0 only).
                            if rank == 0:
                                val_mean_loss = running_val_loss(mean_val)
                                pbv.update(loss=val_mean_loss)

                if rank == 0:
                    if select_best:
                        self._update_best_model(state, val_mean_loss, model_name)
                    else:
                        print_info(f"Validation loss: {val_mean_loss:.4f}")

            # Without a validation split, the saved model is the final one.
            # Save it before the last checkpoint so that a fold whose last
            # checkpoint exists (and is skipped on resume) always has a model.
            if rank == 0 and not select_best and epoch == last_epoch:
                self._save_model(state, model_name)

            # Reset the dataloaders for the next epoch. The validation loader
            # is only reset after a pass over it.
            train_loader.reset()
            if run_validation:
                val_loader.reset()

            # Log the running losses to tensorboard.
            if rank == 0:
                summary_data = {"train": float(train_mean_loss)}
                if run_validation:
                    summary_data["validation"] = float(val_mean_loss)
                    if select_best:
                        summary_data["validation_smoothed"] = float(state["smoothed_val_loss"])
                logs_writer.add_scalars("losses", summary_data, epoch + 1)

                # Log learning rate.
                logs_writer.add_scalar(
                    "learning_rate",
                    state["optimizer"].param_groups[0]["lr"],
                    epoch + 1,
                )

                # Log alpha only for composite losses (non-composite losses
                # do not use alpha, so logging it would be meaningless).
                if state["composite_loss_weighting"] is not None:
                    logs_writer.add_scalar("alpha", float(state["alpha"]), epoch + 1)

                logs_writer.flush()

                if hasattr(stats_model, "get_training_stats"):
                    # Training-only, sample-weighted counters from rank zero.
                    # Validation forwards update last_stats but not these means.
                    mesh_stats = stats_model.get_training_stats()
                    for key, value in mesh_stats.items():
                        logs_writer.add_scalar(f"model_stats/{key}", value, epoch + 1)
                    with (self.logs_dir / f"model_stats_fold_{fold}.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps(
                                {
                                    "epoch": epoch + 1,
                                    "global_step": state["global_step"],
                                    "rank": rank,
                                    "train_loss": float(train_mean_loss),
                                    **mesh_stats,
                                }
                            )
                            + "\n"
                        )
                    logs_writer.flush()

                # Reset states of running losses for the next epoch.
                running_train_loss.reset_states()
                running_val_loss.reset_states()

            # Save checkpoint after every epoch (rank 0 only).
            if rank == 0:
                self.save_checkpoint(fold, state)

            # Wait for all processes to finish before starting the next epoch.
            if use_ddp:
                dist.barrier()

        # Close the tensorboard writer.
        if rank == 0:
            logs_writer.close()

        # Note: the process group is intentionally left up here. It is shared
        # across every fold run_cross_validation loops over in this process,
        # and is only destroyed once that loop exits (see run_cross_validation
        # and its call to self.cleanup()). Tearing it down and re-initializing
        # it fresh for each fold raced ranks against each other and produced
        # intermittent NCCL "connection refused" crashes between folds on
        # multi-GPU runs.

    def run_cross_validation(self, rank: int, world_size: int) -> None:
        """Run cross-validation for selected folds."""
        # These settings belong to each process, and mp.spawn's processes don't
        # inherit them, so every rank sets its own here.
        hardware.tune_gpu_math()

        # Display the start of training message and a run summary.
        if rank == 0:
            print_section_header("Starting training")
            self._print_training_summary(world_size)

        for fold in self.config["training"]["folds"]:
            # Skip folds that are already complete when resuming.
            if getattr(self.mist_args, "resume", False):
                path = self._checkpoint_path(fold)
                if path.exists():
                    # map_location="cpu": see load_checkpoint()'s comment --
                    # this only reads checkpoint["epoch"] (an int) but still
                    # has to fully deserialize the tensors to get there, so
                    # it's exposed to the exact same cross-device crash.
                    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
                    if checkpoint["epoch"] >= self.config["training"]["epochs"] - 1:
                        if rank == 0:
                            print_info(f"Fold {fold} already complete, skipping.")
                        continue

            # Train the model for the current fold.
            self.train_fold(fold=fold, rank=rank, world_size=world_size)

        # Clean up the process group once, after all folds this process is
        # responsible for have finished (or aborted). See the comments in
        # train_fold for why this must not happen per-fold.
        self.cleanup()

    def fit(self):
        """Fit the model using multiprocessing.

        This function uses multiprocessing to train the model on multiple GPUs.
        It uses the `torch.multiprocessing.spawn` function to create multiple
        instances of the training function, each on a separate GPU.
        """
        accelerator = hardware.get_accelerator_type()

        # Train model. torch.cuda.device_count() is 0 on CPU-only hardware
        # (there are no CUDA/ROCm devices to count), so it can't be used
        # directly as the process count -- CPU training always runs as a
        # single process.
        world_size = torch.cuda.device_count() if accelerator != "cpu" else 1
        if world_size > 1:
            mp.spawn(  # type: ignore
                self.run_cross_validation,
                args=(world_size,),
                nprocs=world_size,
                join=True,
            )
        # To enable pdb do not spawn multiprocessing for world_size = 1.
        else:
            self.run_cross_validation(0, world_size)

        print_success("Training complete.")
