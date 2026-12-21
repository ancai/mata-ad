# Paired comparisons vs reference (same dataset, shot and seed)

| dataset | shot | metric | ref | baseline | n | Δ (ref-baseline) | 95% CI | t | p | p_holm | wins |
|---|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|
| mvtec-ad | 1 | image_auroc | ours | patchcore | 3 | +0.0375 | [0.0325, 0.0425] | 12.94 | 0.005917 | 0.005917 | 3/3 |
| mvtec-ad | 1 | pixel_auroc | ours | patchcore | 3 | +0.0183 | [0.0156, 0.0201] | 13.41 | 0.005516 | 0.005516 | 3/3 |
| mvtec-ad | 1 | pixel_ap | ours | patchcore | 3 | +0.0236 | [0.0175, 0.0274] | 7.72 | 0.01636 | 0.01636 | 3/3 |
| mvtec-ad | 1 | pixel_auprom | ours | patchcore | 3 | +0.0322 | [0.0286, 0.0352] | 16.72 | 0.003558 | 0.003558 | 3/3 |
| mvtec-ad | 2 | image_auroc | ours | patchcore | 3 | +0.0215 | [0.0156, 0.0281] | 5.97 | 0.02692 | 0.02692 | 3/3 |
| mvtec-ad | 2 | pixel_auroc | ours | patchcore | 3 | +0.0110 | [0.0095, 0.0133] | 9.70 | 0.01047 | 0.01047 | 3/3 |
| mvtec-ad | 2 | pixel_ap | ours | patchcore | 3 | +0.0138 | [0.0100, 0.0193] | 4.86 | 0.0398 | 0.0398 | 3/3 |
| mvtec-ad | 2 | pixel_auprom | ours | patchcore | 3 | +0.0224 | [0.0188, 0.0247] | 12.22 | 0.006626 | 0.006626 | 3/3 |
| mvtec-ad | 4 | image_auroc | ours | patchcore | 3 | +0.0144 | [0.0111, 0.0171] | 8.18 | 0.0146 | 0.0146 | 3/3 |
| mvtec-ad | 4 | pixel_auroc | ours | patchcore | 3 | +0.0082 | [0.0076, 0.0089] | 21.70 | 0.002117 | 0.002117 | 3/3 |
| mvtec-ad | 4 | pixel_ap | ours | patchcore | 3 | +0.0079 | [0.0058, 0.0110] | 5.02 | 0.03744 | 0.03744 | 3/3 |
| mvtec-ad | 4 | pixel_auprom | ours | patchcore | 3 | +0.0166 | [0.0144, 0.0195] | 10.96 | 0.008221 | 0.008221 | 3/3 |
| mvtec-ad | 8 | image_auroc | ours | patchcore | 3 | +0.0082 | [0.0057, 0.0096] | 6.59 | 0.02227 | 0.02227 | 3/3 |
| mvtec-ad | 8 | pixel_auroc | ours | patchcore | 3 | +0.0052 | [0.0045, 0.0056] | 16.15 | 0.003812 | 0.003812 | 3/3 |
| mvtec-ad | 8 | pixel_ap | ours | patchcore | 3 | +0.0057 | [0.0037, 0.0075] | 5.16 | 0.03561 | 0.03561 | 3/3 |
| mvtec-ad | 8 | pixel_auprom | ours | patchcore | 3 | +0.0106 | [0.0097, 0.0122] | 12.81 | 0.006039 | 0.006039 | 3/3 |
| visa | 1 | image_auroc | ours | patchcore | 3 | +0.0603 | [0.0494, 0.0780] | 6.77 | 0.02115 | 0.02115 | 3/3 |
| visa | 1 | pixel_auroc | ours | patchcore | 3 | +0.0394 | [0.0369, 0.0433] | 19.84 | 0.00253 | 0.00253 | 3/3 |
| visa | 1 | pixel_ap | ours | patchcore | 3 | +0.0361 | [0.0282, 0.0406] | 9.10 | 0.01185 | 0.01185 | 3/3 |
| visa | 1 | pixel_auprom | ours | patchcore | 3 | +0.0857 | [0.0823, 0.0892] | 43.41 | 0.0005301 | 0.0005301 | 3/3 |
| visa | 2 | image_auroc | ours | patchcore | 3 | +0.0473 | [0.0429, 0.0535] | 14.82 | 0.004524 | 0.004524 | 3/3 |
| visa | 2 | pixel_auroc | ours | patchcore | 3 | +0.0233 | [0.0221, 0.0246] | 32.62 | 0.0009386 | 0.0009386 | 3/3 |
| visa | 2 | pixel_ap | ours | patchcore | 3 | +0.0250 | [0.0225, 0.0290] | 12.37 | 0.006473 | 0.006473 | 3/3 |
| visa | 2 | pixel_auprom | ours | patchcore | 3 | +0.0623 | [0.0562, 0.0654] | 20.30 | 0.002419 | 0.002419 | 3/3 |
| visa | 4 | image_auroc | ours | patchcore | 3 | +0.0290 | [0.0273, 0.0309] | 28.43 | 0.001235 | 0.001235 | 3/3 |
| visa | 4 | pixel_auroc | ours | patchcore | 3 | +0.0160 | [0.0141, 0.0178] | 15.17 | 0.004316 | 0.004316 | 3/3 |
| visa | 4 | pixel_ap | ours | patchcore | 3 | +0.0214 | [0.0207, 0.0223] | 44.39 | 0.0005071 | 0.0005071 | 3/3 |
| visa | 4 | pixel_auprom | ours | patchcore | 3 | +0.0436 | [0.0432, 0.0442] | 126.99 | 6.2e-05 | 6.2e-05 | 3/3 |
| visa | 8 | image_auroc | ours | patchcore | 3 | +0.0170 | [0.0165, 0.0176] | 52.00 | 0.0003696 | 0.0003696 | 3/3 |
| visa | 8 | pixel_auroc | ours | patchcore | 3 | +0.0112 | [0.0104, 0.0117] | 26.58 | 0.001412 | 0.001412 | 3/3 |
| visa | 8 | pixel_ap | ours | patchcore | 3 | +0.0163 | [0.0146, 0.0181] | 16.09 | 0.003839 | 0.003839 | 3/3 |
| visa | 8 | pixel_auprom | ours | patchcore | 3 | +0.0326 | [0.0265, 0.0396] | 8.60 | 0.01326 | 0.01326 | 3/3 |
