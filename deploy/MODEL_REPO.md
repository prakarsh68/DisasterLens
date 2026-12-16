---
license: cc-by-nc-sa-4.0
library_name: timm
pipeline_tag: image-classification
tags: [disaster-response, humanitarian, crisismmd, clip, vit]
---

# DisasterLens models (fp16)

This repo holds the inference weights for [DisasterLens](https://github.com/prakarsh68/DisasterLens). DisasterLens
sorts disaster photos from social media so responders see the most urgent ones first. It uses three fine-tuned CLIP
ViT-B/16 classifiers (timm `vit_base_patch16_clip_224.openai`), stored here in fp16. On the demo images their
predictions are identical to the fp32 originals.

| file | model | test macro-F1 (CrisisMMD) |
|---|---|---:|
| `models/informative/informative_clip_v2_noflip_ema_conf/best.pt` | Model 1: informative filter | 0.880 |
| `models/humanitarian/humanitarian_clip_v1/best.pt` | Model 2A: humanitarian category (4 classes) | 0.831 |
| `models/damage/damage_clip_v3_soft/best.pt` | Model 2B: damage severity (3 classes) | 0.667 |

Each checkpoint is a dict holding `state_dict`, `backbone`, `num_classes`, `label_map`, `img_size`, `mean`, `std`,
`config` and `metrics`. Load them with `disasterlens.models.factory.load_checkpoint`. The dashboard downloads them
automatically when it runs with `DISASTERLENS_BACKEND=local`. `outputs/demo_images/` holds 12 demo images from the
CrisisMMD test split.

**Intended use:** decision support for humanitarian image triage, research and education. Not for autonomous
decisions, and not for identifying people. Accuracy drops on unseen disasters, most of all for damage severity. See
the model card in the GitHub repo.

**Licence:** trained on CrisisMMD v2.0 (Alam, Ofli & Imran, ICWSM 2018), which is CC BY-NC-SA 4.0. These weights and
the demo images are for **non-commercial** use only, under the same licence.
