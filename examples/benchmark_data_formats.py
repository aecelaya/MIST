"""Time MIST's training data loader on NumPy files and on a Zarr store.

Builds the same training iterator mist_train builds for fold 0 (same patch
size, batch size, margin, foreground oversampling, and workers, read from
config.json) and times how long each batch takes to reach the device. Run it on
the machine and filesystem you train on, with the same dataset preprocessed
both ways:

    mist_preprocess --results RESULTS --numpy /nfs/lits/numpy
    mist_preprocess --results RESULTS --zarr /nfs/lits/lits.zarr
    python examples/benchmark_data_formats.py --results RESULTS \\
        --numpy /nfs/lits/numpy --zarr /nfs/lits/lits.zarr

RESULTS must have a planned patch and batch size (run mist_train once, or set
them in config.json). Augmentation and the network aren't run, so this measures
reading only. The first steps start the workers and fill the page cache; they
are timed apart as "warmup". To compare cold reads, drop the page cache (or use
a fresh node) before each run and pass one format at a time.
"""

import argparse
import statistics
import time

import pandas as pd

from mist.data_loading import augmentation, generic_loader
from mist.training import training_utils
from mist.training.trainers.patch_3d_trainer import foreground_prob
from mist.utils import data_format, io


def _time_format(
    data: data_format.DataLocation, config: dict, ids: list[str], args: argparse.Namespace
) -> None:
    training = config["training"]
    patch = config["spatial_config"]["patch_size"]
    if not isinstance(patch, list):
        raise SystemExit("config.json has no planned patch size. Run mist_train once first.")
    data_format.check_format(data)
    settings = augmentation.settings_from_config(training["augmentation"])
    dtms = training_utils.get_data_paths(data, data_format.DTM, ids) if args.dtms else None
    iterator = generic_loader.get_training_dataset(
        image_paths=training_utils.get_data_paths(data, data_format.IMAGE, ids),
        label_paths=training_utils.get_data_paths(data, data_format.LABEL, ids),
        dtm_paths=dtms,
        batch_size=args.batch_size or training["batch_size_per_gpu"],
        roi_size=patch,
        labels=config["dataset_info"]["labels"][1:],
        oversampling=foreground_prob(training),
        seed=training["seed"],
        num_workers=args.workers
        if args.workers is not None
        else training["hardware"]["num_cpu_workers"],
        rank=0,
        world_size=1,
        patch_margin=augmentation.spatial_margin(patch, settings),
    )

    def run(steps: int) -> list[float]:
        times = []
        for _ in range(steps):
            start = time.perf_counter()
            iterator.next()
            times.append(time.perf_counter() - start)
        return times

    warmup = run(args.warmup)
    timed = run(args.steps)
    print(
        f"{data.flag:8} warmup {sum(warmup):7.1f} s for {args.warmup} steps | "
        f"{statistics.mean(timed):.3f} s/step mean, {statistics.median(timed):.3f} median, "
        f"{max(timed):.3f} max over {args.steps} steps"
    )


def main() -> None:
    """Parse arguments and time each format given."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, help="Results folder with config.json.")
    parser.add_argument("--numpy", help="NumPy data written by mist_preprocess --numpy.")
    parser.add_argument("--zarr", help="Zarr store written by mist_preprocess --zarr.")
    parser.add_argument("--steps", type=int, default=200, help="Timed steps per format.")
    parser.add_argument("--warmup", type=int, default=20, help="Untimed steps first.")
    parser.add_argument("--workers", type=int, help="Loader workers (default: config).")
    parser.add_argument("--batch-size", type=int, help="Batch size (default: config).")
    parser.add_argument("--dtms", action="store_true", help="Read DTMs too, as bl/hdos/gsl do.")
    args = parser.parse_args()
    if not (args.numpy or args.zarr):
        parser.error("Pass --numpy, --zarr, or both.")

    config = io.read_json_file(f"{args.results}/config.json")
    paths = pd.read_csv(f"{args.results}/train_paths.csv")
    ids = [str(pid) for pid in paths.loc[paths["fold"] != 0, "id"]]

    if args.numpy:
        _time_format(data_format.from_args(argparse.Namespace(numpy=args.numpy)), config, ids, args)
    if args.zarr:
        _time_format(data_format.from_args(argparse.Namespace(zarr=args.zarr)), config, ids, args)


if __name__ == "__main__":
    main()
