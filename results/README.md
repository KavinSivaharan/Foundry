# Held-out test scores

[Study overview](../README.md) · [Evaluation protocol](../docs/experiments.md#final-evaluation) · [Summary CSV](summary.csv) · [Selected checkpoints](test.csv) · [Round history](rounds.csv)

All scores use a 0–1 scale. Each class contributes equally to macro precision, macro recall and macro F1. F1 is averaged after computing it for each class. Accuracy counts correct predictions across rows.

Values show mean ± sample standard deviation for seeds 42, 123 and 456. Each seed contributes its best validation checkpoint per strategy. The first table averages the four datasets within each seed before computing the mean and SD. The pretrained model used the same fixed inference settings for all comparisons, so there is one baseline score per dataset and no estimate of its seed variation.

The 4,045 held-out records were scored by ten models per dataset. Test scores played no role in checkpoint selection. The change column uses unrounded macro F1 minus the corresponding pretrained score.

## Four-dataset mean

| Model | Macro F1 | Accuracy | Macro precision | Macro recall | F1 change |
|---|---:|---:|---:|---:|---:|
| Pretrained | 0.71591 | 0.84719 | 0.79894 | 0.71203 | — |
| Random | 0.71732 ± 0.00095 | 0.84556 ± 0.00158 | 0.80298 ± 0.00181 | 0.71208 ± 0.00119 | +0.00141 |
| Rule-based | 0.71821 ± 0.00146 | 0.84567 ± 0.00068 | 0.79766 ± 0.00689 | 0.71243 ± 0.00060 | +0.00230 |
| Qwen3 1.7B | 0.71504 ± 0.00012 | 0.84630 ± 0.00078 | 0.80032 ± 0.00045 | 0.71120 ± 0.00006 | -0.00087 |

## Student Dropout (442 test rows)

| Model | Macro F1 | Accuracy | Macro precision | Macro recall | F1 change |
|---|---:|---:|---:|---:|---:|
| Pretrained | 0.44204 | 0.59502 | 0.48995 | 0.46691 | — |
| Random | 0.44756 ± 0.00455 | 0.58824 ± 0.00599 | 0.50801 ± 0.00664 | 0.46557 ± 0.00458 | +0.00552 |
| Rule-based | 0.45261 ± 0.00434 | 0.59125 ± 0.00346 | 0.51575 ± 0.00245 | 0.46855 ± 0.00278 | +0.01057 |
| Qwen3 1.7B | 0.43832 ± 0.00159 | 0.59125 ± 0.00261 | 0.49538 ± 0.00086 | 0.46328 ± 0.00196 | -0.00372 |

## Bank Marketing (452 test rows)

| Model | Macro F1 | Accuracy | Macro precision | Macro recall | F1 change |
|---|---:|---:|---:|---:|---:|
| Pretrained | 0.55575 | 0.89159 | 0.80433 | 0.54558 | — |
| Random | 0.55575 ± 0.00000 | 0.89159 ± 0.00000 | 0.80433 ± 0.00000 | 0.54558 ± 0.00000 | +0.00000 |
| Rule-based | 0.55439 ± 0.00118 | 0.89012 ± 0.00128 | 0.77449 ± 0.02584 | 0.54474 ± 0.00072 | -0.00136 |
| Qwen3 1.7B | 0.55575 ± 0.00000 | 0.89159 ± 0.00000 | 0.80433 ± 0.00000 | 0.54558 ± 0.00000 | +0.00000 |

## Dry Bean (1,361 test rows)

| Model | Macro F1 | Accuracy | Macro precision | Macro recall | F1 change |
|---|---:|---:|---:|---:|---:|
| Pretrained | 0.93932 | 0.92506 | 0.94307 | 0.93598 | — |
| Random | 0.93914 ± 0.00081 | 0.92530 ± 0.00085 | 0.94304 ± 0.00095 | 0.93568 ± 0.00070 | -0.00018 |
| Rule-based | 0.93797 ± 0.00062 | 0.92383 ± 0.00042 | 0.94169 ± 0.00060 | 0.93471 ± 0.00064 | -0.00135 |
| Qwen3 1.7B | 0.93890 ± 0.00124 | 0.92506 ± 0.00127 | 0.94302 ± 0.00126 | 0.93525 ± 0.00120 | -0.00042 |

## HTRU2 (1,790 test rows)

| Model | Macro F1 | Accuracy | Macro precision | Macro recall | F1 change |
|---|---:|---:|---:|---:|---:|
| Pretrained | 0.92653 | 0.97709 | 0.95838 | 0.89967 | — |
| Random | 0.92682 ± 0.00025 | 0.97709 ± 0.00000 | 0.95654 ± 0.00159 | 0.90150 ± 0.00158 | +0.00029 |
| Rule-based | 0.92786 ± 0.00116 | 0.97747 ± 0.00032 | 0.95873 ± 0.00030 | 0.90170 ± 0.00176 | +0.00134 |
| Qwen3 1.7B | 0.92720 ± 0.00116 | 0.97728 ± 0.00032 | 0.95856 ± 0.00030 | 0.90069 ± 0.00176 | +0.00067 |
