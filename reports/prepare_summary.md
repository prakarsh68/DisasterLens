# Prepare summary

## `informative`

Rows: rows_raw=18082, label_source=image_info, missing_annotation=1, relabelled_vs_hf=2660, dropped_missing_label=1, dropped_missing_file=0, dropped_duplicates=0, leaked_ids=0, test_dup_in_train=57, labels_agree_test=1534, rows_clean=18081

| label | train | dev | test | total |
|---|---:|---:|---:|---:|
| `informative` | 7058 | 1164 | 1151 | 9373 |
| `not_informative` | 6549 | 1073 | 1086 | 8708 |

## `humanitarian`

Rows: rows_raw=18082, label_source=image_human, missing_annotation=1, relabelled_vs_hf=4972, dropped_missing_label=1, dropped_not_informative=8708, dropped_missing_file=0, dropped_duplicates=0, leaked_ids=0, test_dup_in_train=21, labels_agree_test=497, rows_clean=9373

| label | train | dev | test | total |
|---|---:|---:|---:|---:|
| `affected_people` | 498 | 87 | 101 | 686 |
| `infrastructure_damage` | 2991 | 443 | 493 | 3927 |
| `not_humanitarian` | 1860 | 338 | 331 | 2529 |
| `rescue_volunteering_donation` | 1694 | 281 | 256 | 2231 |

## `damage`

Rows: rows_raw=3526, label_source=image_damage, missing_annotation=0, relabelled_vs_hf=0, dropped_missing_label=0, dropped_missing_file=0, dropped_duplicates=0, leaked_ids=0, test_dup_in_train=10, labels_agree_test=529, rows_clean=3526

| label | train | dev | test | total |
|---|---:|---:|---:|---:|
| `little_or_no_damage` | 333 | 71 | 71 | 475 |
| `mild_damage` | 587 | 126 | 126 | 839 |
| `severe_damage` | 1548 | 332 | 332 | 2212 |
