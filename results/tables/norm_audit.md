# Non-transductive normalization audit (mvtec-ad, visa)

Maps: `w=0.15`; image scores: `alpha=0.40` unless stated. Per-category macro mean±sd over seeds; `k=0` is seed independent. `T` = current per-category min–max over the whole test batch (transductive); `P_mm`/`P_z` = per-image min–max / z-score of both maps; `P_mixC`/`P_mixD` normalize only the CLIP or only the DINO map per image.

Fixed image calibration: `g_n = sigmoid((g - -0.003254) / 0.012410)`, constants fitted once on mvtec-ad k=1 seed=42; selected alpha_f = 0.50 on the same setting. `loc_only` = max of the per-image min–max fused map.

## Pixel AUROC

| Dataset | k | T (current) | P_mm (per-image) | Δ P_mm | P_z (per-image) | Δ P_z |
|---|---:|---:|---:|---:|---:|---:|
| mvtec-ad | 0 | 0.7170 | 0.7156 | -0.0014 | 0.7153 | -0.0017 |
| mvtec-ad | 1 | 0.9566±0.0006 | 0.9476±0.0017 | -0.0091 | 0.9234±0.0013 | -0.0332 |
| mvtec-ad | 2 | 0.9629±0.0017 | 0.9519±0.0014 | -0.0110 | 0.9291±0.0005 | -0.0338 |
| mvtec-ad | 4 | 0.9657±0.0009 | 0.9555±0.0011 | -0.0103 | 0.9329±0.0007 | -0.0328 |
| mvtec-ad | 8 | 0.9690±0.0010 | 0.9588±0.0008 | -0.0102 | 0.9356±0.0002 | -0.0334 |
| visa | 0 | 0.6577 | 0.5979 | -0.0598 | 0.5961 | -0.0616 |
| visa | 1 | 0.9558±0.0026 | 0.9268±0.0053 | -0.0290 | 0.9225±0.0036 | -0.0333 |
| visa | 2 | 0.9630±0.0015 | 0.9294±0.0043 | -0.0336 | 0.9303±0.0012 | -0.0327 |
| visa | 4 | 0.9676±0.0007 | 0.9336±0.0033 | -0.0340 | 0.9356±0.0008 | -0.0321 |
| visa | 8 | 0.9712±0.0004 | 0.9350±0.0006 | -0.0362 | 0.9398±0.0010 | -0.0314 |

### Pixel AUROC — single branches and mixed normalization (seed 42)

| Dataset | k | CLIP batch (Tc) | CLIP per-image (Pc) | DINO batch (Td) | DINO per-image (Pd) | P_mixC | P_mixD |
|---|---:|---:|---:|---:|---:|---:|---:|
| mvtec-ad | 1 | 0.7170 | 0.7156 | 0.9545 | 0.9418 | 0.9584 | 0.9476 |
| mvtec-ad | 2 | 0.7170 | 0.7156 | 0.9587 | 0.9463 | 0.9615 | 0.9521 |
| mvtec-ad | 4 | 0.7170 | 0.7156 | 0.9649 | 0.9512 | 0.9664 | 0.9564 |
| mvtec-ad | 8 | 0.7170 | 0.7156 | 0.9691 | 0.9553 | 0.9700 | 0.9603 |
| visa | 1 | 0.6577 | 0.5979 | 0.9591 | 0.9353 | 0.9522 | 0.9371 |
| visa | 2 | 0.6577 | 0.5979 | 0.9651 | 0.9367 | 0.9584 | 0.9397 |
| visa | 4 | 0.6577 | 0.5979 | 0.9691 | 0.9393 | 0.9622 | 0.9422 |
| visa | 8 | 0.6577 | 0.5979 | 0.9726 | 0.9390 | 0.9656 | 0.9418 |

## Image AUROC

| Dataset | k | T (current) | per-image maps + batch-mm scores (α=.40) | fixed cal α=.40 | fixed cal α_f | Δ fixed α_f vs T | local only (per-image) | g only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mvtec-ad | 1 | 0.9482±0.0094 | 0.8393±0.0025 | 0.8875±0.0035 | 0.8917±0.0032 | -0.0565 | 0.7309±0.0058 | 0.8809±0.0000 |
| mvtec-ad | 2 | 0.9554±0.0078 | 0.8377±0.0007 | 0.8862±0.0002 | 0.8907±0.0006 | -0.0647 | 0.7323±0.0038 | 0.8809±0.0000 |
| mvtec-ad | 4 | 0.9669±0.0025 | 0.8428±0.0032 | 0.8898±0.0023 | 0.8927±0.0022 | -0.0742 | 0.7364±0.0048 | 0.8809±0.0000 |
| mvtec-ad | 8 | 0.9690±0.0021 | 0.8464±0.0118 | 0.8933±0.0052 | 0.8957±0.0042 | -0.0733 | 0.7429±0.0166 | 0.8809±0.0000 |
| visa | 1 | 0.8653±0.0151 | 0.6827±0.0177 | 0.7521±0.0088 | 0.7635±0.0063 | -0.1019 | 0.5842±0.0249 | 0.7602±0.0000 |
| visa | 2 | 0.8870±0.0132 | 0.6939±0.0208 | 0.7577±0.0109 | 0.7674±0.0080 | -0.1196 | 0.5991±0.0261 | 0.7602±0.0000 |
| visa | 4 | 0.8958±0.0080 | 0.6900±0.0117 | 0.7565±0.0069 | 0.7665±0.0050 | -0.1293 | 0.5956±0.0163 | 0.7602±0.0000 |
| visa | 8 | 0.9038±0.0051 | 0.6880±0.0115 | 0.7549±0.0082 | 0.7658±0.0060 | -0.1380 | 0.5925±0.0130 | 0.7602±0.0000 |

Notes: image AUROC of `g_only` is invariant to any monotone normalization; the transductive effect on image AUROC enters only through the linear mixture of the global and local score. `k=0` returns the raw global score, so its image AUROC equals `g_only`.

## Reproduction check (MVTec AD, k=1, seed 42)

- pixel AUROC: audit 0.9572636127471924 vs ablation 0.9572636074332009 (Δ 5.3139914690802925e-09)
- image AUROC: audit 0.9581430016714817 vs ablation 0.9581430016714817 (Δ 0.0)

