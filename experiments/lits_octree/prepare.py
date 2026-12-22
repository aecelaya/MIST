"""Prepare fresh, matched full-volume LiTS fold-zero result directories."""

import argparse
import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path

from mist.utils.data_format import DataLocation, check_format


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    ref = args.reference_results.resolve()
    store = data_root / "lits.zarr"
    config = json.loads((ref / "config.json").read_text())
    if (
        config["dataset_info"]["labels"] != [0, 1, 2]
        or config["preprocessing"]["crop_to_foreground"]
    ):
        raise ValueError("Reference must use full-volume three-class LiTS preprocessing.")
    rows = list(csv.DictReader((ref / "train_paths.csv").open()))
    train, test = [r for r in rows if r["fold"] != "0"], [r for r in rows if r["fold"] == "0"]
    print(f"Checking {len(train)} training / {len(test)} held-out cases", flush=True)
    shapes = {}
    for row in rows:
        patient = row["id"]
        for key, prefix in (("CT", "volume"), ("mask", "segmentation")):
            row[key] = str(
                data_root
                / "raw/train"
                / patient
                / f"{prefix}-{patient.removeprefix('lits_')}.nii.gz"
            )
            if not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
        image = json.loads((store / patient / "image/zarr.json").read_text())
        label = json.loads((store / patient / "label/zarr.json").read_text())
        if image["shape"] != label["shape"] or len(image["shape"]) != 4 or image["shape"][-1] != 1:
            raise ValueError(f"Invalid stored geometry for {patient}")
        shapes[patient] = image["shape"]
    check_format(DataLocation("zarr", str(store)))
    print("Compatible full-volume Zarr store", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, architecture in (
        ("adaptive", "octree-adaptive"),
        ("uniform_fine", "octree-uniform-fine"),
    ):
        out = args.output / name
        out.mkdir()
        cfg = copy.deepcopy(config)
        cfg["mist_version"] = "3.1.1"
        cfg["spatial_config"]["patch_size"] = [128] * 3
        cfg["model"] = {
            "architecture": architecture,
            "params": {
                "in_channels": 1,
                "out_channels": 3,
                "coarse": 16,
                "levels": 3,
                "dim": 256,
                "depth": 8,
                "heads": 8,
                "marking": "topk",
                "refine_frac": 0.25,
                "theta": 0.6,
                "train_frac_range": [0.05, 0.6],
                "band_eps": None,
                "merge_tol": 0.01,
                "share_refine_weights": False,
                "indicator": "cells",
            },
        }
        cfg["training"].update(
            epochs=1000,
            min_steps_per_epoch=250,
            batch_size_per_gpu=2,
            folds=[0],
            val_percent=0.0,
            validate_every=25,
            max_val_cases=20,
            amp=True,
            compile=False,
            seed=42,
        )
        cfg["training"].pop("gpu_memory_budget_gb", None)
        cfg["training"]["hardware"].update(num_gpus=1, num_cpu_workers=4, data_loader="generic")
        cfg["training"]["hardware"]["zarr"]["prefetch_factor"] = 2
        cfg["planning"] = {"storage": cfg.get("planning", {}).get("storage", {})}
        cfg["inference"]["inferer"]["params"]["sw_batch_size"] = 1
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        with (out / "train_paths.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "fold", "mask", "CT"])
            writer.writeheader()
            writer.writerows(rows)
        shutil.copy2(ref / "fg_bboxes.csv", out / "fg_bboxes.csv")
        (out / "logs").mkdir()
    record = {
        "data_root": str(data_root),
        "zarr": str(store),
        "reference_results": str(ref),
        "train_ids": [r["id"] for r in train],
        "test_ids": [r["id"] for r in test],
        "shapes": shapes,
        "preprocessing": config["preprocessing"],
        "split_sha256": hashlib.sha256((ref / "train_paths.csv").read_bytes()).hexdigest(),
    }
    (args.output / "data_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
