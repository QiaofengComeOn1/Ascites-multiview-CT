# Inputs

Keep patient data, study allocations, model weights and all run outputs in a protected directory outside the repository. Examples use fictitious identifiers.

## Labels

Use a UTF-8 CSV or the first worksheet of an XLSX file. The required columns are `ptid` and `label`.

```csv
ptid,label
demo_a,0
demo_b,1
```

| Label | M1 | M2 |
| ---: | --- | --- |
| 0 | Benign | Digestive system |
| 1 | Malignant | Gynaecological system |
| 2 | — | Metastasis from an extra-abdominopelvic primary |
| 3 | — | Other origins |

For M2, use the reference category of the primary tumour. Metastatic disease of digestive or gynaecological origin retains class 0 or 1, respectively. Supply one task-specific reference label per patient.

Use a stable pseudonym as a text field, preserving leading zeros. Identifiers accept ASCII letters, digits, underscores, hyphens and dots. Begin with a letter or digit and avoid a trailing dot. The checks reject duplicate identifiers regardless of case. Verify the patient mapping separately when different identifiers could denote the same person.

## Cohort allocation

Supply a JSON file for each task. Each list must contain distinct identifiers. The first three partitions are required. Add `TEST1` for external testing. This example illustrates the schema.

```json
{
  "TRAIN": ["demo_a", "demo_b"],
  "VALID": ["demo_c", "demo_d"],
  "TEST0": ["demo_e", "demo_f"],
  "TEST1": ["demo_g", "demo_h"]
}
```

| Study allocation | TRAIN | VALID | TEST0, internal | TEST1, external |
| --- | ---: | ---: | ---: | ---: |
| M1 | 1,270 | 318 | 177 | 175 |
| M2 | 576 | 143 | 80 | 213 |

The two tasks were partitioned separately. M1 external testing uses the second institutional cohort. The M2 external cohort combines 101 patients from that institution and 112 from The Cancer Imaging Archive. For source-specific scoring, select the corresponding rows from the same M2 prediction export and preserve class order.

Training requires images and labels for TRAIN and VALID. Both partitions must contain all classes. Prediction and Grad-CAM require images and labels for the requested partition. A separate external label table and image root can be supplied at prediction time.

## CT images

Supply one anonymised arterial-phase 3D NIfTI volume for each patient and selected view. The directory passed to `--images` follows this layout.

```text
images_AP_axial_normalization/demo_a.nii.gz
images_AP_coronal_normalization/demo_a.nii.gz
images_AP_sagittal_normalization/demo_a.nii.gz
```

Convert DICOM data and establish the orientation of each plane before running the package. Axis 2 indexes the slices in that view. Verify the image affine and patient correspondence across views. Coordinates must be in millimetres. When spatial units are absent in the header, the loader assumes millimetres.

The loader resamples each volume to a 1 mm isotropic grid when required. The resulting depth must permit sampling without replacement, with at least six slices per view for M1 or sixteen for M2. The pipeline resizes each sampled slice to 384 × 384 pixels, standardises intensities by its mean and standard deviation, and replicates the processed slice across three channels.

## Checkpoints and predictions

Use a trusted `best.pth` produced by this version of `train`. The loader checks the format, task, class order, backbone, views, slice count and parameter shapes. It uses PyTorch's restricted weights loader.

`predict` exports a CSV containing `task`, `cohort`, `ptid`, `label`, probabilities, zero-based `slice_indices` in view order and a `model_id` derived from the checkpoint digest, format and sampling seed. M2 also includes `argmax`. M1 decisions are made at scoring time. Keep the model identifier when scoring these exports.

The scorer also accepts independent single-cohort probability tables. Use `ptid`, `cohort`, `label` and `p0` through `p1` or `p3`. M1 may provide `p1` alone. For example, a synthetic validation table has the following form.

```csv
ptid,cohort,label,p0,p1
demo_c,VALID,0,0.99,0.01
demo_d,VALID,1,0.32,0.68
```

Cohort-prefixed exports use `Train`, `Valid`, `Test0` or `Test1`. For validation, the identifier and label columns are `Valid_ptids` and `Valid_true`. The probability columns are `Valid_probs` for M1 and `Valid_probs_0` through `Valid_probs_3` for M2. All values must be finite and within [0, 1]. Each probability vector must sum to one within 0.00001.
