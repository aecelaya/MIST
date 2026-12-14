Medical Imaging Segmentation Toolkit
===

![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/mist-medical/MIST/python-publish.yml?style=flat)
[![Docs](https://img.shields.io/badge/docs-passing-brightgreen?style=flat)](https://mist-medical.readthedocs.io/en/latest/)
![GitHub Repo stars](https://img.shields.io/github/stars/mist-medical/MIST?style=flat)
![Coverage](coverage.svg)

MIST is a simple, scalable, end-to-end framework for 3D medical image
segmentation. It handles everything from raw NIfTI files to trained models and
evaluated predictions, with sensible defaults that work well out of the box and
a configuration file for when you need more control.

<!-- prettier-ignore -->
> [!TIP]
> **Try MIST in your browser — no setup required.** The
> [**end-to-end Colab demo**](https://colab.research.google.com/github/mist-medical/MIST/blob/main/examples/mist_heart_demo.ipynb)
> runs the whole pipeline — analyze → preprocess → train → evaluate → predict →
> postprocess → rank → visualize — on a heart MRI dataset using a free Colab T4
> GPU.
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mist-medical/MIST/blob/main/examples/mist_heart_demo.ipynb)

## Installation

We recommend installing MIST with Zarr support (Python 3.11+):

```bash
pip install "mist-medical[zarr]"
```

Zarr stores preprocessed data compressed: in our tests it trains as fast as
NumPy and takes about 8x less disk (KiTS: 255 GB as NumPy, about 30 GB as Zarr).
On Python 3.10, use `pip install mist-medical` and NumPy storage.

This works on CPUs and NVIDIA GPUs. For AMD GPUs, install a ROCm build of
PyTorch first (see [Accelerator support](https://mist-medical.readthedocs.io/en/latest/advanced_topics/#accelerator-support-nvidia-amd-rocm-cpu)).
Docker: `docker pull mistmedical/mist:latest` (includes Zarr). Upgrading? See
[Upgrading to 3.1](https://mist-medical.readthedocs.io/en/latest/upgrading_3_1/)
or, from 2.x, [Upgrading to 3.0](https://mist-medical.readthedocs.io/en/latest/upgrading/).

## Quick Start

**1. Prepare a dataset JSON** describing your data:

```json
{
  "task": "brats2023",
  "modality": "mr",
  "train-data": "/full/path/to/raw/data/train",
  "test-data": "/full/path/to/raw/data/validation",
  "mask": ["seg.nii.gz"],
  "images": {
    "t1": ["t1n.nii.gz"],
    "t2": ["t2w.nii.gz"],
    "tc": ["t1c.nii.gz"],
    "fl": ["t2f.nii.gz"]
  },
  "labels": [0, 1, 2, 3],
  "final_classes": { "WT": [1, 2, 3], "TC": [1, 3], "ET": [3] }
}
```

**2. Run the full pipeline** (analyze → preprocess → train → evaluate):

```bash
mist_run_all --data dataset.json \
             --zarr /path/to/data.zarr \
             --results /path/to/results
```

**3. Run inference** on new data:

```bash
mist_predict --models-dir /path/to/results/models \
             --config /path/to/results/config.json \
             --paths-csv /path/to/test.csv \
             --output /path/to/predictions
```

## Key Features

- **Automatic configuration** — analysis chooses target spacing,
  normalization, and foreground cropping from your data; the first training run
  chooses patch size, batch size, and precision for the GPU
- **Five-fold cross-validation** by default, with custom fold assignment support
- **Multi-GPU training** via PyTorch DDP on NVIDIA CUDA or AMD ROCm; uses all
  visible GPUs automatically
- **Fast data loading** that reads only each training patch, with augmentation
  on the GPU — on NVIDIA, AMD ROCm, or CPU-only hardware, with no
  NVIDIA-specific dependencies
- **Optional Zarr storage** with automatic chunk selection during preprocessing
  and GPU-aware worker calibration during training
- **Sliding window inference** with configurable overlap and patch blending
- **Test-time augmentation** and **multi-model ensembling** at inference
- **Postprocessing** with per-class morphological strategies defined in JSON
- **CPU training and inference** — the full pipeline, `mist_train` included,
  runs on any machine, including Macs and laptops without an NVIDIA GPU

## Supported Architectures

| Model        | Variants                                                                                                                    |
| ------------ | --------------------------------------------------------------------------------------------------------------------------- |
| nnU-Net      | `nnunet-plain` (default), `nnunet-plain-pocket`, `nnunet-res` (alias `nnunet`), `nnunet-res-pocket` (alias `nnunet-pocket`) |
| ResEnc UNet  | `resenc`, `resenc-pocket`                                                                                                   |
| MedNeXt      | `mednext-small`, `mednext-base`, `mednext-medium`, `mednext-large`                                                          |
| SwinUNETR-V2 | `swinunetr-small`, `swinunetr-base`, `swinunetr-large`                                                                      |
| Primus       | `primus-medium`, `primus-large`, `primus-x`                                                                                 |
| PrimusV2     | `primusv2-small`, `primusv2-base`, `primusv2-medium`, `primusv2-large`                                                      |
| FMG-Net      | `fmgnet`                                                                                                                    |
| W-Net        | `wnet`                                                                                                                      |

Change the architecture in `config.json` or pass `--model <key>` at the command
line.

## Supported Loss Functions

| Loss                         | Key               | Notes     |
| ---------------------------- | ----------------- | --------- |
| Dice                         | `dice`            |           |
| Dice + Cross-Entropy         | `dice_ce`         |           |
| clDice                       | `cldice`          | Composite |
| Boundary Loss                | `bl`              | Composite |
| Generalized Surface Loss     | `gsl`             | Composite |
| Hausdorff Distance One-Sided | `hdos`            | Composite |
| Volumetric SDDL              | `volumetric_sddl` | Composite |
| Vessel SDDL                  | `vessel_sddl`     | Composite |

Composite losses blend a region-based term with a boundary/distance term,
weighted by a scheduled alpha. Schedules: `constant`, `linear`, `cosine`.

## Pipeline Commands

| Command                | Description                                                                                  |
| ---------------------- | -------------------------------------------------------------------------------------------- |
| `mist_run_all`         | Run the full pipeline end-to-end                                                             |
| `mist_analyze`         | Analyze dataset and generate `config.json`                                                   |
| `mist_preprocess`      | Preprocess images into NumPy arrays                                                          |
| `mist_train`           | Train models                                                                                 |
| `mist_finalize`        | Aggregate out-of-fold predictions into `results.csv` and run test-set inference              |
| `mist_predict`         | Run inference on new data                                                                    |
| `mist_ensemble`        | Combine predictions from multiple models via STAPLE, majority vote, or probability averaging |
| `mist_evaluate`        | Evaluate predictions against ground truth                                                    |
| `mist_postprocess`     | Apply postprocessing strategies                                                              |
| `mist_rank`            | Rank multiple evaluation result CSVs BraTS-style                                             |
| `mist_average_weights` | Average model weights across folds                                                           |
| `mist_convert_msd`     | Convert Medical Segmentation Decathlon datasets                                              |
| `mist_convert_csv`     | Convert CSV-formatted datasets                                                               |

## Documentation

Full documentation, including configuration reference and advanced topics, is at
[**mist-medical.readthedocs.io**](https://mist-medical.readthedocs.io/).

## What's New

- **MIST 3.1** — Zarr storage for preprocessed data (as fast as NumPy in our
  tests, about 8x smaller), automatic chunk and loader-worker planning, lower
  validation and inference memory, and a fix for shifted predictions on the
  original image grid. See [Upgrading to 3.1](docs/upgrading_3_1.md).
- November 2026 — **MIST 3.0** — NVIDIA DALI is gone, and MIST's own data
  loader is the only one, on NVIDIA, AMD, and CPU machines. It trained full LiTS
  in 13 s per epoch on an H100, against 67 s with DALI. Patch size, batch size, and
  precision are planned for the GPU at training time, FP16 works on any GPU, and
  `nnunet-plain` is the new default network. In a matched five-fold comparison
  on LiTS, MIST ranked ahead of nnU-Net overall and matched it on tumors. Models
  trained with 2.x keep working; see
  [Upgrading to 3.0](https://mist-medical.readthedocs.io/en/latest/upgrading/).
- November 2026 — **MIST 2.4.0** — new ResEnc UNet (`resenc`), Primus, and
  PrimusV2 architectures, and fine-tuning from the openly available
  nnFoundationCNN and nnFoundationViT pretrained encoders with
  `--pretrained-weights`. Try it in the
  [fine-tuning notebook](https://colab.research.google.com/github/mist-medical/MIST/blob/main/examples/mist_nnfoundation_spleen_demo.ipynb).
- October 2026 — **MIST 2.3.0, the first stable release** — CPU and AMD ROCm
  training, `mist_finalize` for per-fold distributed training, probability-level
  and parallel ensembling, and no more ANTs dependency.
- July 2026 — **Interactive Colab demo** — run the full pipeline on a free Colab
  GPU with the
  [heart segmentation notebook](https://colab.research.google.com/github/mist-medical/MIST/blob/main/examples/mist_heart_demo.ipynb).
- 2024 and 2025 — **3rd place in the BraTS adult glioma challenge** at
  [MICCAI 2024](https://www.synapse.org/Synapse:syn53708249/wiki/630150) and
  [MICCAI 2025](https://www.synapse.org/Synapse:syn64153130/wiki/633062).

See the [changelog](CHANGELOG.md) for the full release history.

## Citation

If you use MIST in your work, please cite:

```bibtex
@article{celaya2024mist,
  title   = {MIST: A Simple and Scalable End-To-End 3D Medical Imaging Segmentation Framework},
  author  = {Celaya, Adrian and others},
  journal = {arXiv preprint arXiv:2407.21343},
  year    = {2024}
}

@article{celaya2022pocketnet,
  title   = {PocketNet: A Smaller Neural Network For Medical Image Analysis},
  author  = {Celaya, Adrian and others},
  journal = {IEEE Transactions on Medical Imaging},
  doi     = {10.1109/TMI.2022.3224873},
  year    = {2022}
}
```
