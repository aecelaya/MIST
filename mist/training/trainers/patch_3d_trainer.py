"""3D patch trainer for MIST built on top of BaseTrainer."""

from typing import Any

import torch

from mist.data_loading import array_sources, augmentation, data_loader_registry
from mist.inference.inferers.sliding_window import predict_with_fallback
from mist.loss_functions.validation import cpu_validation_dice
from mist.training import patch_planning
from mist.training.trainers.base_trainer import BaseTrainer
from mist.training.trainers.trainer_constants import TrainerConstants as constants
from mist.utils import data_format, hardware, zarr_config


def foreground_prob(training: dict[str, Any]) -> float:
    """Chance that a training patch is centered on foreground.

    MIST 2.x configs call this setting `dali_foreground_prob`.
    """
    return training.get("foreground_prob", training.get("dali_foreground_prob", 0.6))


class Patch3DTrainer(BaseTrainer):
    """Trainer for 3D patch-based training in MIST."""

    # Chosen at the first validation step, when the model is on its GPU.
    _validation_batch_size: int | None = None

    def build_dataloaders(
        self,
        fold_data: dict[str, Any],
        rank: int,
        world_size: int,
    ) -> tuple[Any, Any]:
        """Build dataloaders for training and validation.

        Looks up the data loader resolved into `training.hardware.data_loader`
        (see `hardware.resolve_data_loader()`) in the registry and uses it to
        construct the training and validation data loaders for MIST's 3D patch
        training. Loaders share a `.next()`/`.reset()` iterator contract (see
        `generic_loader.py`).

        Args:
            fold_data: Dictionary containing the following key-value pairs:
                - "train_images": List of paths to training images.
                - "train_labels": List of paths to training labels.
                - "train_dtms": List of paths to DTM images (optional).
                - "val_images": List of paths to validation images.
                - "val_labels": List of paths to validation labels.
            rank: The rank of the current process in distributed training.
            world_size: The total number of processes in distributed training.

        Returns:
            Tuple containing:
                - train_loader: Training data loader. Yields batches of
                    randomly sampled patches from the training images,
                    applying the specified augmentations.
                - val_loader: Validation data loader. Yields full images for
                    validation, without random sampling.
        """
        # Build training loader. The loader extracts patches, enlarged by a
        # margin when rotation or scaling is on, and the augmenter applies
        # every augmentation to each batch on the training device.
        training = self.config["training"]
        train_labels = self.config["dataset_info"]["labels"][1:]
        patch_size = self.config["spatial_config"]["patch_size"]
        settings = augmentation.settings_from_config(training["augmentation"])
        loader = data_loader_registry.get_data_loader_from_registry(
            training["hardware"]["data_loader"]
        )
        extra = {}
        if self.data.format == data_format.ZARR:
            extra["zarr_settings"] = zarr_config.runtime_settings(self.config)
            array_sources.configure(extra["zarr_settings"])
        train_loader = loader.get_training_dataset(
            **extra,
            extract_patches=True,
            image_paths=fold_data["train_images"],
            label_paths=fold_data["train_labels"],
            dtm_paths=fold_data["train_dtms"],
            batch_size=training["batch_size_per_gpu"],
            oversampling=foreground_prob(training),
            labels=train_labels,
            roi_size=patch_size,
            seed=training["seed"],
            num_workers=training["hardware"]["num_cpu_workers"],
            patch_margin=augmentation.spatial_margin(patch_size, settings),
            rank=rank,
            world_size=world_size,
        )
        if settings.any_enabled:
            train_loader = augmentation.AugmentedIterator(
                train_loader,
                augmentation.BatchAugmenter(
                    patch_size=patch_size,
                    settings=settings,
                    seed=training["seed"] + rank,
                    normalized_dtms=self.config.get("preprocessing", {}).get(
                        "normalize_dtms", True
                    ),
                ),
            )

        # Build validation loader.
        val_loader = loader.get_validation_dataset(
            image_paths=fold_data["val_images"],
            label_paths=fold_data["val_labels"],
            seed=training["seed"],
            num_workers=training["hardware"]["num_cpu_workers"],
            rank=rank,
            world_size=world_size,
        )
        return train_loader, val_loader

    def training_step(self, **kwargs) -> torch.Tensor:
        """Perform a single training step.

        This method executes a training step by performing a forward pass
        through the model, computing the loss, and returning the loss value.

        Args:
            **kwargs: Keyword arguments for the training step. For this specific
                implementation, it expects the following keys:
                - "state": Dictionary containing the current training state,
                    including the model and optimizer.
                - "data": Batch of data containing the input images and labels.

        Returns:
            The training loss.
        """
        # Unpack the state and batch from kwargs.
        state = kwargs["state"]
        batch = kwargs["data"]

        # Unpack the state. This includes the model, optimizer, loss function
        # (i.e., criterion), and the alpha weight for composite losses
        # (pre-computed once per epoch by the training loop).
        model = state["model"]
        optimizer = state["optimizer"]
        criterion = state["loss_function"]
        alpha = state["alpha"]

        image = batch["image"]
        label = batch["label"]
        dtm = batch.get("dtm", None)

        max_norm = self.config["training"].get("grad_clip_norm", constants.GRAD_CLIP_VALUE)
        amp_enabled = self.config["training"]["amp"]

        amp_context = hardware.autocast_context(amp_enabled)

        optimizer.zero_grad()
        if amp_enabled == hardware.FP16:
            # The loss's softmax, logs, and sums can overflow FP16, so it's
            # computed in FP32 from the network's FP16 outputs.
            with amp_context:
                output = model(image)
            y_deep_supervision = output.get("deep_supervision", None)
            if y_deep_supervision is not None:
                y_deep_supervision = tuple(extra.float() for extra in y_deep_supervision)
            loss = criterion(
                y_true=label,
                y_pred=output["prediction"].float(),
                y_supervision=y_deep_supervision,
                alpha=alpha,
                dtm=dtm,
            )
        else:
            with amp_context:
                output = model(image)

                y_deep_supervision = output.get("deep_supervision", None)
                loss = criterion(
                    y_true=label,
                    y_pred=output["prediction"],
                    y_supervision=y_deep_supervision,
                    alpha=alpha,
                    dtm=dtm,
                )

        # Some models expose supervised policy/auxiliary heads separately from
        # segmentation deep supervision. Labels are supplied here, never to
        # model.forward or inference. DDP still sees their logits in output.
        unwrapped = model.module if isinstance(
            model, torch.nn.parallel.DistributedDataParallel
        ) else model
        auxiliary_loss = getattr(unwrapped, "compute_auxiliary_loss", None)
        if auxiliary_loss is not None:
            extra = auxiliary_loss(output, label)
            if extra is not None:
                loss = loss + extra

        # Gradient scaling keeps small FP16 gradients from becoming zero, and
        # skips steps whose gradients overflow. It does nothing unless training
        # uses FP16.
        scaler = state["grad_scaler"]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        scaler.step(optimizer)
        scaler.update()
        return loss

    def validation_step(self, **kwargs) -> torch.Tensor:
        """Perform a single validation step.

        This method executes a validation step by performing a sliding window
        inference on the validation images, computing the loss, and returning
        the loss value.

        Args:
            **kwargs: Keyword arguments for the validation step. For this
                specific implementation, it expects the following keys:
                - "state": Dictionary containing the current training state,
                    including the model.
                - "data": Batch of data containing the input images and labels.

        Returns:
            The validation loss.
        """
        # Unpack the state and batch from kwargs.
        state = kwargs["state"]
        batch = kwargs["data"]

        # Unpack the model from the state.
        model = state["model"]
        patch_size = self.config["spatial_config"]["patch_size"]

        # Unpack overlap parameters from the configuration.
        overlap = self.config["inference"]["inferer"]["params"]["patch_overlap"]

        # Unpack the batch. This includes the input image and label.
        # Note that the input image is expected to be a full image, not patches.
        # The label is also expected to be the full label image.
        image = batch["image"]
        label = batch["label"]

        # Perform sliding window inference for validation.
        if self._validation_batch_size is None:
            self._validation_batch_size = self.config["inference"]["inferer"]["params"].get(
                "sw_batch_size"
            ) or patch_planning.inference_batch_size(self.config, image.device)
        amp_context = hardware.autocast_context(self.config["training"]["amp"])
        with amp_context:
            pred = predict_with_fallback(
                inputs=image,
                roi_size=patch_size,
                overlap=overlap,
                sw_batch_size=self._validation_batch_size,
                predictor=model,
                device=image.device,
            )

        # Full-volume one-hot labels and Dice intermediates can exceed GPU RAM.
        # Keep inference on its device, compute bounded FP32 tiles on CPU, and
        # send only the resulting scalar back for distributed reduction.
        return cpu_validation_dice(self.validation_loss, label, pred).to(image.device)
