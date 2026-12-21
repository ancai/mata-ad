# Efficiency

Wall-clock per full-dataset run (fit + predict + save scores) from `results/runs/*/meta.json`; `ms/img` divides by the dataset's test image count.

| dataset | method | shot | n runs | mean s | sd s | min s | ms/img |
|---|---|---:|---:|---:|---:|---:|---:|
| mvtec-ad | ours | 0 | 3 | 211.2 | 14.7 | 196.4 | 122.4 |
| mvtec-ad | ours | 1 | 3 | 329.6 | 20.8 | 300.4 | 191.1 |
| mvtec-ad | ours | 2 | 3 | 323.8 | 40.3 | 272.2 | 187.7 |
| mvtec-ad | ours | 4 | 3 | 291.2 | 6.6 | 282.4 | 168.8 |
| mvtec-ad | ours | 8 | 3 | 280.1 | 5.7 | 275.5 | 162.4 |
| mvtec-ad | winclip | 0 | 1 | 143.5 | 0.0 | 143.5 | 83.2 |
| mvtec-ad | patchcore | 1 | 3 | 138.8 | 0.2 | 138.6 | 80.4 |
| mvtec-ad | patchcore | 2 | 3 | 142.6 | 1.6 | 141.2 | 82.7 |
| mvtec-ad | patchcore | 4 | 3 | 150.9 | 11.1 | 141.5 | 87.5 |
| mvtec-ad | patchcore | 8 | 3 | 162.9 | 6.8 | 156.7 | 94.4 |
| visa | ours | 0 | 3 | 194.9 | 1.3 | 193.1 | 90.2 |
| visa | ours | 1 | 3 | 275.7 | 1.8 | 273.6 | 127.5 |
| visa | ours | 2 | 3 | 275.6 | 4.7 | 269.4 | 127.5 |
| visa | ours | 4 | 3 | 282.5 | 3.6 | 278.3 | 130.7 |
| visa | ours | 8 | 3 | 285.8 | 1.7 | 283.4 | 132.2 |
| visa | winclip | 0 | 1 | 312.8 | 0.0 | 312.8 | 144.7 |
| visa | patchcore | 1 | 3 | 169.9 | 61.0 | 125.6 | 78.6 |
| visa | patchcore | 2 | 3 | 127.1 | 2.9 | 124.3 | 58.8 |
| visa | patchcore | 4 | 3 | 186.9 | 57.1 | 129.1 | 86.4 |
| visa | patchcore | 8 | 3 | 160.0 | 2.4 | 156.7 | 74.0 |

## Frozen backbone parameters (M, inference only; no gradient training)

| method | component | params (M) |
|---|---|---:|
| ours | CLIP ViT-B-16 | 149.6 |
| ours | DINOv2 dinov2_vits14 | 22.1 |
| patchcore | DINOv2 dinov2_vits14 | 22.1 |
| winclip | CLIP ViT-B-16-plus-240 | 208.4 |
| ours | **total** | **171.7** |
| winclip | **total** | **208.4** |
| patchcore | **total** | **22.1** |

