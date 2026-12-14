# Prepare summary

## `informative`

Rows: rows_raw=18082, dropped_missing_label=0, dropped_missing_file=0, dropped_duplicates=0, leaked_ids=0, rows_clean=18082

| label | train | dev | test | total |
|---|---:|---:|---:|---:|
| `informative` | 8341 | 1407 | 1373 | 11121 |
| `not_informative` | 5267 | 830 | 864 | 6961 |

## `humanitarian`

Rows: rows_raw=18082, dropped_missing_label=0, dropped_not_informative=6961, dropped_missing_file=0, dropped_duplicates=0, leaked_ids=0, rows_clean=11121

| label | train | dev | test | total |
|---|---:|---:|---:|---:|
| `affected_people` | 614 | 107 | 115 | 836 |
| `infrastructure_damage` | 1913 | 256 | 312 | 2481 |
| `not_humanitarian` | 3830 | 720 | 679 | 5229 |
| `rescue_volunteering_donation` | 1981 | 303 | 291 | 2575 |

## `damage`

Rows: rows_raw=3526, dropped_missing_label=0, dropped_missing_file=0, dropped_duplicates=0, leaked_ids=0, rows_clean=3526

| label | train | dev | test | total |
|---|---:|---:|---:|---:|
| `little_or_no_damage` | 333 | 71 | 71 | 475 |
| `mild_damage` | 587 | 126 | 126 | 839 |
| `severe_damage` | 1548 | 332 | 332 | 2212 |
