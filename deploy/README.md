---
title: DisasterLens
emoji: 🛰️
colorFrom: purple
colorTo: yellow
sdk: docker
app_port: 7860
license: cc-by-nc-sa-4.0
short_description: Triage disaster photos by humanitarian priority
---

# DisasterLens

Sorts disaster photos from social media so responders see the most urgent ones first
(UN SDG 11.5 and 13).

Upload images or try the demo set. Three fine-tuned CLIP ViT-B/16 models run in sequence:

1. **Model 1:** informative or not.
2. **Model 2A:** humanitarian category (affected people, infrastructure damage, rescue/donation, not humanitarian).
3. **Model 2B:** damage severity.

A priority score from 0 to 100 then ranks the images. Low-confidence results are flagged for review, and
Grad-CAM heatmaps show what each model looked at.

| model | test macro-F1 (CrisisMMD) |
|---|---:|
| Model 1 · informative filter | 0.880 |
| Model 2A · humanitarian category | 0.831 |
| Model 2B · damage severity | 0.667 |

**Research prototype, decision support only.**
- Trained on CrisisMMD (7 disasters, all from 2017). Accuracy drops on unseen disasters, most of all for damage severity.
- Every decision stays with a person.
- Do not use it to identify people. Use *Blur faces* when sharing the screen.

This Space runs on CPU (about 0.3 s per image) with fp16 copies of the trained weights.

**Data and licence:** CrisisMMD v2.0, Alam, Ofli & Imran, ICWSM 2018, CC BY-NC-SA 4.0. The models and the demo
images are for **non-commercial** research and education only. The demo images are from the CrisisMMD test split.
The face detector is YuNet (OpenCV Zoo, MIT).
