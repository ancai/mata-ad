# `ours` ablation / sensitivity (mvtec-ad, shot=1, seeds=[42])

Macro mean over categories.

## Branches & fusion weight (pixel AUROC)

| normalization | CLIP dense weight w | pixel AUROC |
|---|---:|---:|
| mm | 0.00 (DINO only) | 0.9545 |
| mm | 0.05 | 0.9561 |
| mm | 0.10 | 0.9571 |
| mm | 0.15 | 0.9573 |
| mm | 0.20 | 0.9565 |
| mm | 0.30 | 0.9516 |
| mm | 0.50 | 0.9245 |
| mm | 0.75 | 0.8405 |
| mm | 1.00 (CLIP dense only) | 0.7170 |
| z | 0.00 (DINO only) | 0.9545 |
| z | 0.05 | 0.9557 |
| z | 0.10 | 0.9567 |
| z | 0.15 | 0.9572 |
| z | 0.20 | 0.9572 |
| z | 0.30 | 0.9551 |
| z | 0.50 | 0.9380 |
| z | 0.75 | 0.8672 |
| z | 1.00 (CLIP dense only) | 0.7170 |

## Image score mode & alpha (mm, w=0.15)

| local score | alpha (CLIP global weight) | image AUROC |
|---|---:|---:|
| max | 0.00 | 0.9492 |
| max | 0.10 | 0.9541 |
| max | 0.20 | 0.9573 |
| max | 0.25 | 0.9577 |
| max | 0.30 | 0.9582 |
| max | 0.40 | 0.9581 |
| max | 0.50 | 0.9556 |
| max | 0.75 | 0.9298 |
| max | 1.00 | 0.8809 |
| topk2 | 0.00 | 0.9506 |
| topk2 | 0.10 | 0.9535 |
| topk2 | 0.20 | 0.9547 |
| topk2 | 0.25 | 0.9554 |
| topk2 | 0.30 | 0.9554 |
| topk2 | 0.40 | 0.9540 |
| topk2 | 0.50 | 0.9510 |
| topk2 | 0.75 | 0.9257 |
| topk2 | 1.00 | 0.8809 |

Notes: baseline config used in the paper = `mm`, w=0.15, local `max`, alpha=0.40 (pixel: `mm:w0.15`; image: `max:a0.40`).
