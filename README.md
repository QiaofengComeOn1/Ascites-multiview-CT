# Multi-view CT classification of ascites and tumour origin

This repository provides a reference implementation of the two imaging models described in the manuscript. Each model processes arterial-phase contrast-enhanced CT images from three anatomical views and produces one prediction per patient.

| Model | Task | Backbone | Slices per view |
| --- | --- | --- | ---: |
| M1 | Distinguish benign from malignant ascites | DenseNet161 | 6 |
| M2 | Rank four categories of primary tumour origin | ResNet152 | 16 |

A shared encoder maps each slice to a 512-dimensional feature vector. The model averages slice features within each view, then combines axial, coronal and sagittal representations using a learned, attention-weighted sum. The two tasks have separate cohorts, checkpoints and evaluations. M2 uses the reference-defined tumour-origin cohort.

## Installation

Use Python 3.11 in a virtual environment. From the repository root, install the imaging package and inspect the available commands.

```bash
python -m pip install -e ".[imaging]"
python -m ascites_ct --help
```

For ViT comparisons, install `".[imaging,transformers]"`. For partition checks and evaluation of exported probabilities alone, use `python -m pip install -e .`.

## Analyses

- [Inputs](docs/INPUTS.md) describes the image layout, labels, partitions and prediction tables.
- [Workflow](docs/WORKFLOW.md) covers training, backbone comparisons, view ablation, prediction, scoring and class-specific Grad-CAM.
- [Task profiles](src/ascites_ct/profiles.json) specify class order, slice counts, default encoders and study cutoffs.
- [Training configuration](src/ascites_ct/training.json) defines the optimiser, learning-rate schedule, early stopping and augmentation parameters.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic inputs and temporary files. They run offline. The imaging tests use the imaging dependencies and a small encoder for the training workflow.

## Scope and provenance

Version 0.2.0 implements the model methods described in the manuscript. The scheduler settings and augmentation ranges are specified for this implementation. The original training runs and clinical performance estimates have not been reproduced with this version.

The package starts from view-specific NIfTI images and produces model predictions, performance point estimates and activation maps. Study data, patient allocations and trained weights remain separate. The repository covers model development and evaluation. The reader study, statistical inference and publication figures are separate analyses.
