# CrisisMMD data profile

Dataset root: `data/raw/CrisisMMD`

## Image folder

- Event folders (7): california_wildfires, hurricane_harvey, hurricane_irma, hurricane_maria, iraq_iran_earthquake, mexico_earthquake, srilanka_floods
- Image files on disk: 18082

## Task: `informative`

### train (`train.json`): 13608 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 13608}

| label (raw) | count | % |
|---|---:|---:|
| `informative` | 8341 | 61.3 |
| `not_informative` | 5267 | 38.7 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_maria` | 3462 | 25.4 |
| `hurricane_irma` | 3421 | 25.1 |
| `hurricane_harvey` | 3285 | 24.1 |
| `california_wildfires` | 1139 | 8.4 |
| `mexico_earthquake` | 1044 | 7.7 |
| `srilanka_floods` | 805 | 5.9 |
| `iraq_iran_earthquake` | 452 | 3.3 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/california_wildfires/10_10_2017/917791291823591425_0.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 60-1200, height range 60-1200.

Example record:

```json
{
  "event_name": "california_wildfires",
  "tweet_id": 917791291823591425,
  "image_id": "917791291823591425_0",
  "tweet_text": "RT @Cal_OES: PLS SHARE: We\u00e2\u20ac\u2122re capturing wildfire response, recovery info here:",
  "image_path": "data_image/california_wildfires/10_10_2017/917791291823591425_0.jpg",
  "label": "informative"
}
```

### dev (`dev.json`): 2237 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 2237}

| label (raw) | count | % |
|---|---:|---:|
| `informative` | 1407 | 62.9 |
| `not_informative` | 830 | 37.1 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_harvey` | 581 | 26.0 |
| `hurricane_maria` | 552 | 24.7 |
| `hurricane_irma` | 535 | 23.9 |
| `california_wildfires` | 210 | 9.4 |
| `mexico_earthquake` | 177 | 7.9 |
| `srilanka_floods` | 110 | 4.9 |
| `iraq_iran_earthquake` | 72 | 3.2 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/iraq_iran_earthquake/17_11_2017/931465546129989632_0.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 60-1200, height range 37-1200.

Example record:

```json
{
  "event_name": "iraq_iran_earthquake",
  "tweet_id": 931465546129989632,
  "image_id": "931465546129989632_0",
  "tweet_text": "#Iran #earthquake damage put at over 5bn pounds https://t.co/xYYMI8eIWz #Interna",
  "image_path": "data_image/iraq_iran_earthquake/17_11_2017/931465546129989632_0.jpg",
  "label": "not_informative"
}
```

### test (`test.json`): 2237 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 2237}

| label (raw) | count | % |
|---|---:|---:|
| `informative` | 1373 | 61.4 |
| `not_informative` | 864 | 38.6 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_harvey` | 568 | 25.4 |
| `hurricane_irma` | 548 | 24.5 |
| `hurricane_maria` | 542 | 24.2 |
| `california_wildfires` | 240 | 10.7 |
| `mexico_earthquake` | 159 | 7.1 |
| `srilanka_floods` | 107 | 4.8 |
| `iraq_iran_earthquake` | 73 | 3.3 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/srilanka_floods/23_6_2017/878185882431389696_0.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 62-1200, height range 24-1200.

Example record:

```json
{
  "event_name": "srilanka_floods",
  "tweet_id": 878185882431389696,
  "image_id": "878185882431389696_0",
  "tweet_text": "Cristofer CLEMENTE MORA now in 2nd at aguille du posettes. He's hunting \u00e2\u0161\u00a1\u00ef\u00b8\u008f #",
  "image_path": "data_image/srilanka_floods/23_6_2017/878185882431389696_0.jpg",
  "label": "not_informative"
}
```

## Task: `humanitarian`

### train (`train.json`): 13608 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 13608}

| label (raw) | count | % |
|---|---:|---:|
| `not_humanitarian` | 5260 | 38.7 |
| `other_relevant_information` | 3294 | 24.2 |
| `rescue_volunteering_or_donation_effort` | 2323 | 17.1 |
| `infrastructure_and_utility_damage` | 1905 | 14.0 |
| `affected_individuals` | 424 | 3.1 |
| `injured_or_dead_people` | 244 | 1.8 |
| `vehicle_damage` | 134 | 1.0 |
| `missing_or_found_people` | 24 | 0.2 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_maria` | 3453 | 25.4 |
| `hurricane_irma` | 3390 | 24.9 |
| `hurricane_harvey` | 3337 | 24.5 |
| `california_wildfires` | 1156 | 8.5 |
| `mexico_earthquake` | 1027 | 7.5 |
| `srilanka_floods` | 788 | 5.8 |
| `iraq_iran_earthquake` | 457 | 3.4 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/california_wildfires/10_10_2017/917791291823591425_1.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 62-1200, height range 24-1200.

Example record:

```json
{
  "event_name": "california_wildfires",
  "tweet_id": 917791291823591425,
  "image_id": "917791291823591425_1",
  "tweet_text": "RT @Cal_OES: PLS SHARE: We\u00e2\u20ac\u2122re capturing wildfire response, recovery info here:",
  "image_path": "data_image/california_wildfires/10_10_2017/917791291823591425_1.jpg",
  "label": "not_humanitarian"
}
```

### dev (`dev.json`): 2237 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 2237}

| label (raw) | count | % |
|---|---:|---:|
| `not_humanitarian` | 889 | 39.7 |
| `other_relevant_information` | 605 | 27.0 |
| `rescue_volunteering_or_donation_effort` | 353 | 15.8 |
| `infrastructure_and_utility_damage` | 251 | 11.2 |
| `affected_individuals` | 71 | 3.2 |
| `injured_or_dead_people` | 42 | 1.9 |
| `vehicle_damage` | 22 | 1.0 |
| `missing_or_found_people` | 4 | 0.2 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_maria` | 585 | 26.2 |
| `hurricane_irma` | 555 | 24.8 |
| `hurricane_harvey` | 525 | 23.5 |
| `california_wildfires` | 217 | 9.7 |
| `mexico_earthquake` | 177 | 7.9 |
| `srilanka_floods` | 111 | 5.0 |
| `iraq_iran_earthquake` | 67 | 3.0 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/hurricane_maria/1_10_2017/914509757070770176_0.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 96-1200, height range 16-1200.

Example record:

```json
{
  "event_name": "hurricane_maria",
  "tweet_id": 914509757070770176,
  "image_id": "914509757070770176_0",
  "tweet_text": "Hurricane Maria Refugees Arrive in New Jersey: 33 Dogs &amp; 58 Cats Await New H",
  "image_path": "data_image/hurricane_maria/1_10_2017/914509757070770176_0.jpg",
  "label": "not_humanitarian"
}
```

### test (`test.json`): 2237 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 2237}

| label (raw) | count | % |
|---|---:|---:|
| `not_humanitarian` | 849 | 38.0 |
| `other_relevant_information` | 578 | 25.8 |
| `rescue_volunteering_or_donation_effort` | 340 | 15.2 |
| `infrastructure_and_utility_damage` | 319 | 14.3 |
| `affected_individuals` | 86 | 3.8 |
| `injured_or_dead_people` | 41 | 1.8 |
| `vehicle_damage` | 19 | 0.8 |
| `missing_or_found_people` | 5 | 0.2 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_harvey` | 572 | 25.6 |
| `hurricane_irma` | 559 | 25.0 |
| `hurricane_maria` | 518 | 23.2 |
| `california_wildfires` | 216 | 9.7 |
| `mexico_earthquake` | 176 | 7.9 |
| `srilanka_floods` | 123 | 5.5 |
| `iraq_iran_earthquake` | 73 | 3.3 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/hurricane_harvey/8_9_2017/905952332923338752_0.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 100-1200, height range 85-1200.

Example record:

```json
{
  "event_name": "hurricane_harvey",
  "tweet_id": 905952332923338752,
  "image_id": "905952332923338752_0",
  "tweet_text": ".@Lendio has a great event tomorrow for both #BYU and #Utah fans to support Hurr",
  "image_path": "data_image/hurricane_harvey/8_9_2017/905952332923338752_0.jpg",
  "label": "rescue_volunteering_or_donation_effort"
}
```

## Task: `damage`

### train (`train.json`): 2468 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 2468}

| label (raw) | count | % |
|---|---:|---:|
| `severe_damage` | 1548 | 62.7 |
| `mild_damage` | 587 | 23.8 |
| `little_or_no_damage` | 333 | 13.5 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_harvey` | 622 | 25.2 |
| `hurricane_maria` | 598 | 24.2 |
| `hurricane_irma` | 566 | 22.9 |
| `california_wildfires` | 358 | 14.5 |
| `mexico_earthquake` | 135 | 5.5 |
| `iraq_iran_earthquake` | 123 | 5.0 |
| `srilanka_floods` | 66 | 2.7 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/hurricane_harvey/8_9_2017/905960092822003712_0.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 156-1200, height range 94-1200.

Example record:

```json
{
  "event_name": "hurricane_harvey",
  "tweet_id": 905960092822003712,
  "image_id": "905960092822003712_0",
  "tweet_text": "RT @tveitdal: Where Harvey is hitting hardest, 80 percent lack flood insurance h",
  "image_path": "data_image/hurricane_harvey/8_9_2017/905960092822003712_0.jpg",
  "label": "severe_damage"
}
```

### dev (`dev.json`): 529 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 529}

| label (raw) | count | % |
|---|---:|---:|
| `severe_damage` | 332 | 62.8 |
| `mild_damage` | 126 | 23.8 |
| `little_or_no_damage` | 71 | 13.4 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_harvey` | 138 | 26.1 |
| `hurricane_maria` | 131 | 24.8 |
| `hurricane_irma` | 109 | 20.6 |
| `california_wildfires` | 86 | 16.3 |
| `iraq_iran_earthquake` | 27 | 5.1 |
| `mexico_earthquake` | 22 | 4.2 |
| `srilanka_floods` | 16 | 3.0 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/california_wildfires/16_10_2017/919946322177802241_0.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 80-1200, height range 80-1200.

Example record:

```json
{
  "event_name": "california_wildfires",
  "tweet_id": 919946322177802241,
  "image_id": "919946322177802241_0",
  "tweet_text": "California wildfires: winds die down, helping containment\u00c2 efforts https://t.co/",
  "image_path": "data_image/california_wildfires/16_10_2017/919946322177802241_0.jpg",
  "label": "severe_damage"
}
```

### test (`test.json`): 529 rows

Columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`

Label value types: {'str': 529}

| label (raw) | count | % |
|---|---:|---:|
| `severe_damage` | 332 | 62.8 |
| `mild_damage` | 126 | 23.8 |
| `little_or_no_damage` | 71 | 13.4 |

Missing values: none

| event_name | count | % |
|---|---:|---:|
| `hurricane_maria` | 133 | 25.1 |
| `hurricane_harvey` | 132 | 25.0 |
| `hurricane_irma` | 120 | 22.7 |
| `california_wildfires` | 87 | 16.4 |
| `iraq_iran_earthquake` | 23 | 4.3 |
| `mexico_earthquake` | 21 | 4.0 |
| `srilanka_floods` | 13 | 2.5 |

Duplicate `image_id` within split: 0

Image path column: `image_path`. Example: `data_image/hurricane_maria/24_9_2017/912065374929264640_1.jpg`
Referenced images missing on disk: **0**

Opened 200 random images: 0 unreadable. Width range 80-1200, height range 80-1200.

Example record:

```json
{
  "event_name": "hurricane_maria",
  "tweet_id": 912065374929264640,
  "image_id": "912065374929264640_1",
  "tweet_text": "\u1f1f5\u1f1f7\u1f1f5\u1f1f7\u1f1f5\u1f1f7#HurricaneMaria #huracanmaria hato rey https://t.co/NvqYn5Ce7E",
  "image_path": "data_image/hurricane_maria/24_9_2017/912065374929264640_1.jpg",
  "label": "little_or_no_damage"
}
```

## Leakage check (same image_id in more than one split)

- `informative`: {'train-dev': 0, 'train-test': 0, 'dev-test': 0}
- `humanitarian`: {'train-dev': 0, 'train-test': 0, 'dev-test': 0}
- `damage`: {'train-dev': 0, 'train-test': 0, 'dev-test': 0}

## Cross-task overlap

- humanitarian image_ids also in informative: 18082 / 18082
- damage image_ids also in informative: 3525 / 3526
