# Model workflow

Run these examples from the repository root after [installation](../README.md#installation). They assume [private inputs](INPUTS.md) under `../study`. Each command creates a new output directory. Choose a fresh path for each run.

## 1. Verify allocations

```bash
python -m ascites_ct check-splits --splits ../study/m1.json --out ../study/runs/check_m1
python -m ascites_ct check-splits --splits ../study/m2.json --out ../study/runs/check_m2
python -m ascites_ct check-splits --splits ../study/ablation.json --parent ../study/m1.json --out ../study/runs/check_ablation
```

The checks validate disjoint partitions and write `counts.json`. The optional `--parent` check requires each patient to retain the same partition as in the full cohort. Use the original frozen allocations for study analyses.

For a new dataset, the optional split utility creates a new allocation. Exclude external patients from the input.

```bash
python -m ascites_ct split --task m1 --labels ../study/development_m1.csv --out ../study/runs/new_split
```

M1 shuffles sorted identifiers with seed 999999, holds out approximately 10% for internal testing and assigns 80% of the remainder to training. For M2, the utility sets aside one class 3 patient each for validation and internal testing, allocates the rest of that category to training and stratifies the other categories using seed 99. Check suitability for the new cohort. The output is a new `splits.json`.

## 2. Train M1 and M2

```bash
python -m ascites_ct train --task m1 --labels ../study/m1.csv --splits ../study/m1.json --images ../study/images --device cuda --out ../study/runs/train_m1
python -m ascites_ct train --task m2 --labels ../study/m2.csv --splits ../study/m2.json --images ../study/images --device cuda --out ../study/runs/train_m2
```

These examples use a CUDA device. The CLI defaults to CPU. Training starts from ImageNet weights and may download them on first use. For an offline software check with random weights, add `--random-init`.

Each training pass samples slices without replacement. Within each view, slices share spatial transformations. Training augmentation includes rotation, horizontal flipping, cropping, scaling, intensity changes and Gaussian noise. Sampling during validation and testing is fixed by the seed, patient identifier and view. Evaluation uses no augmentation.

The encoder produces 512 features per slice. For each view, the model averages the slice vectors. A shared linear layer scores the views. Softmax normalises these scores across the available views. The classifier applies dropout with probability 0.5 to the attention-weighted sum, followed by a linear projection. Training uses cross-entropy on logits and inference uses softmax probabilities.

| Setting | Default |
| --- | --- |
| Optimiser | Adam with initial learning rate 0.0001 and weight decay 0.00001 |
| Batch size | 8 patients |
| Training limit | 100 epochs |
| Validation criterion | M1 AUC or M2 class-frequency-weighted one-versus-rest AUC |
| Early stopping | 10 consecutive epochs without a higher validation score |
| Checkpoint | Earliest epoch with the highest validation score |

The [configuration file](../src/ascites_ct/training.json) specifies the numerical choices for this implementation. ReduceLROnPlateau monitors the same validation criterion as checkpoint selection. It halves the learning rate after four consecutive epochs without improvement, down to 0.000001. The training loop uses TRAIN and VALID only. Each run produces `run.json`, `history.csv`, `best.pth` and `selection.json`.

### Backbone comparisons and view ablation

Use `--backbone` to select `resnet101`, `resnet152`, `densenet161`, `densenet201`, `inceptionv3`, `vit` (ViT-Base) or `swin_t` (Swin-T). Use the dedicated M1 comparison subsets for backbone evaluation and the corresponding frozen ablation subsets for comparisons across view combinations. Keep the preprocessing and training protocol fixed within each experiment. Compare validation scores before evaluating selected models on the test cohorts.

```bash
python -m ascites_ct train --task m1 --backbone resnet101 --labels ../study/m1.csv --splits ../study/backbones.json --images ../study/images --device cuda --out ../study/runs/compare_resnet101
python -m ascites_ct train --task m1 --views sagittal --labels ../study/m1.csv --splits ../study/ablation.json --images ../study/images --device cuda --out ../study/runs/sagittal
python -m ascites_ct train --task m1 --views axial coronal --labels ../study/m1.csv --splits ../study/ablation.json --images ../study/images --device cuda --out ../study/runs/axial_coronal
python -m ascites_ct train --task m1 --labels ../study/m1.csv --splits ../study/ablation.json --images ../study/images --device cuda --out ../study/runs/three_views
```

Select any M1 view combination in axial, coronal, sagittal order. Single-view models use the pooled view directly. Match the backbone and views when loading a checkpoint.

## 3. Predict and score M1

```bash
python -m ascites_ct predict --task m1 --cohort VALID --labels ../study/m1.csv --splits ../study/m1.json --images ../study/images --weights ../study/runs/train_m1/best.pth --device cuda --out ../study/runs/m1_valid
python -m ascites_ct score --task m1 --cohort VALID --predictions ../study/runs/m1_valid/predictions.csv --threshold youden --out ../study/runs/m1_rule
python -m ascites_ct predict --task m1 --cohort TEST1 --labels ../study/m1.csv --splits ../study/m1.json --images ../study/images --weights ../study/runs/train_m1/best.pth --device cuda --out ../study/runs/m1_external
python -m ascites_ct score --task m1 --cohort TEST1 --predictions ../study/runs/m1_external/predictions.csv --threshold ../study/runs/m1_rule/metrics.json --out ../study/runs/m1_external_scores
```

For internal testing, repeat the last two commands with `TEST0` and fresh output paths. Use the same validation result for both test cohorts. The scorer selects the highest finite threshold maximising the Youden index on VALID and checks that validation and evaluation exports share a model identifier. It classifies a case as positive when `p1 >= threshold`.

For the original study probability tables, `--threshold reported` uses the study threshold of 0.01996. Independent probability tables can also use a prespecified numeric threshold. New checkpoints require their own validation result.

M1 output includes AUC, accuracy, sensitivity, specificity, precision, F1, the confusion matrix and the Brier score. Selective evaluation retains cases with normalised binary entropy at or below 0.20 and applies the same classification threshold. It reports coverage, review count, selective accuracy and AUC.

## 4. Predict and score M2

```bash
python -m ascites_ct predict --task m2 --cohort TEST1 --labels ../study/m2.csv --splits ../study/m2.json --images ../study/images --weights ../study/runs/train_m2/best.pth --device cuda --out ../study/runs/m2_external
python -m ascites_ct score --task m2 --cohort TEST1 --predictions ../study/runs/m2_external/predictions.csv --out ../study/runs/m2_external_scores
```

The most probable class determines the prediction. Top-k accuracy counts a case as correct if its reference category ranks among the top k probabilities. Ties favour the lower class index. Sensitivity, specificity, precision, F1 and one-versus-rest AUC use class-frequency weights within each evaluated cohort. Consequently, weighted sensitivity equals overall accuracy. The Brier score averages squared probability errors over patients and all four categories.

For both tasks, confusion matrix rows denote reference classes and columns denote predictions. Entries are counts. AUCs without positive and negative examples are null. The weighted AUC uses the support of estimable classes. Precision is set to zero for a class with no predictions. Scoring writes point estimates to `metrics.json`.

## 5. Generate class-specific Grad-CAM maps

```bash
python -m ascites_ct cam --task m2 --cohort TEST1 --row 0 --target 1 --labels ../study/m2.csv --splits ../study/m2.json --images ../study/images --weights ../study/runs/train_m2/best.pth --device cuda --out ../study/runs/m2_cam
```

`--row` selects a zero-based position in the partition. `--target` selects a class, defaulting to the highest logit. To explain malignancy with M1, set `--target 1`. The optional `--slot` selects a zero-based position within each sampled view. Its default is the middle position in sampling order.

Grad-CAM differentiates the patient-level class logit through the complete classifier for ResNet or DenseNet. Each view yields a greyscale CT slice, a separately normalised activation map and a colour overlay. The display window spans three standard deviations on either side of the slice mean. The run record includes the target, probabilities and slice indices.

## Run records

Training, prediction and visualisation store the configuration, software versions, device information and SHA-256 digests of the supplied labels, allocation and any input checkpoint in `run.json`. Scoring records the prediction file digest. Record the image version alongside the private data and preserve the software environment for each run.
