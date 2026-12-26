"""Generate the Graphical Abstract for the MATA paper (IEEE Access).

Output:
  paper/graphical_abstract/gagraphic.jpg           660x295 JPG, < 45 KB (submission)
  paper/graphical_abstract/gagraphic.png           660x295 PNG (lossless backup)
  paper/graphical_abstract/gagraphic_300dpi.png    1980x885 PNG (high-res preview)

Numbers are read from results/tables/summary.json and paired_tests.json.
Needs matplotlib and Pillow.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "graphical_abstract"

W, H = 660, 295
MATA_COLOR = "#C0392B"
BASELINE_COLOR = "#6C7A89"
CLIP_COLOR = "#1F4E79"
DINO_COLOR = "#2E7D5B"
DARK = "#16283C"
GREY = "#5A6B7B"
PANEL_EDGE = "#CBD7E6"
PANEL_FILL = "#F6F9FC"
BAND_FILL = "#173D5C"


def _load_numbers() -> dict:
    summary = json.loads((ROOT / "results" / "tables" / "summary.json").read_text())
    paired = json.loads((ROOT / "results" / "tables" / "paired_tests.json").read_text())
    sm = summary["summary"]
    shots = [1, 2, 4, 8]

    def series(ds: str, method: str, metric: str = "image_auroc") -> list[float]:
        return [sm[ds][str(k)][method][metric]["mean"] for k in shots]

    rows = paired["paired"]
    n_cmp = len(rows)
    n_sig = sum(
        1
        for r in rows
        if r["mean_diff"] > 0 and r["seed_wins"] == r["n_pairs"] and r["p_holm"] < 0.05
    )
    max_p = max(r["p_holm"] for r in rows)
    return {
        "shots": shots,
        "mvtec_mata": series("mvtec-ad", "ours"),
        "mvtec_pc": series("mvtec-ad", "patchcore"),
        "visa_mata": series("visa", "ours"),
        "visa_pc": series("visa", "patchcore"),
        "n_cmp": n_cmp,
        "n_sig": n_sig,
        "max_p": max_p,
    }


def _synthetic_images():
    import numpy as np

    rng = np.random.default_rng(7)
    n = 96
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1)

    def base(phase: float) -> np.ndarray:
        img = (
            0.64
            + 0.07 * np.sin(2 * np.pi * (6.0 * xx + 0.25 * np.sin(5.0 * yy) + phase))
            + 0.06 * np.cos(2 * np.pi * (yy * 7.0 + 0.1))
            + rng.normal(0.0, 0.012, (n, n))
        )
        return np.clip(img, 0.05, 0.98)

    test = base(0.0)
    cx, cy, rx, ry = 0.62, 0.38, 0.16, 0.12
    blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) * 2.0)
    test = np.clip(test - 0.55 * blob + 0.14 * np.roll(blob, 4, axis=0), 0.02, 1.0)

    normals = [base(0.33), base(0.61)]
    amap = np.clip(0.08 + 0.92 * blob + rng.normal(0.0, 0.02, (n, n)), 0.0, 1.0)
    return test, normals, amap


def _box(ax, x0, y0, x1, y1, face, edge, lw=0.8, radius=5, z=1):
    from matplotlib.patches import FancyBboxPatch

    patch = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def _thumb(ax, arr, x0, y0, x1, y1, cmap="gray", z=3, vmin=0.0, vmax=1.0):
    from matplotlib.patches import Rectangle

    ax.imshow(
        arr,
        extent=(x0, x1, y0, y1),
        origin="upper",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
        aspect="auto",
        zorder=z,
    )
    ax.add_patch(
        Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.7,
                  edgecolor="#2C3E50", zorder=z + 1)
    )


def _arrow(ax, p0, p1, color="#34495E", lw=1.0):
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=7,
        ),
        zorder=4,
    )


def build() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nums = _load_numbers()
    test, normals, amap = _synthetic_images()

    fig = plt.figure(figsize=(6.6, 2.95), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---------------------------------------------------------------- header
    ax.text(
        12, 288,
        "MATA: Multi-scale Adaptive Text-Aligned Anomaly Detection",
        fontsize=8.6, fontweight="bold", color=DARK, va="top", ha="left",
    )
    ax.text(
        648, 287,
        "training-free  ·  zero-/few-shot",
        fontsize=6.3, color=GREY, va="top", ha="right",
    )

    # ---------------------------------------------------------------- panels
    _box(ax, 10, 72, 442, 260, PANEL_FILL, PANEL_EDGE, lw=0.8, radius=6, z=0)
    _box(ax, 450, 72, 650, 260, "#FFFFFF", PANEL_EDGE, lw=0.8, radius=6, z=0)
    _box(ax, 10, 10, 650, 63, BAND_FILL, BAND_FILL, lw=0.0, radius=6, z=0)

    # ------------------------------------------------------------ left block
    # test image + normal shots
    _thumb(ax, test, 16, 182, 68, 234, cmap="gray")
    ax.text(42, 175, "Test image", fontsize=6.4, fontweight="bold", color=DARK,
            ha="center", va="top")
    _thumb(ax, normals[0], 16, 124, 40, 148, cmap="gray")
    _thumb(ax, normals[1], 44, 124, 68, 148, cmap="gray")
    ax.text(16, 115, "k = 1–8 normal images", fontsize=6.0, color=DARK,
            ha="left", va="top")

    # CLIP branch
    _box(ax, 92, 184, 252, 242, "#FFFFFF", CLIP_COLOR, lw=0.9, radius=5, z=1)
    ax.text(99, 236, "CLIP ViT-B/16 (frozen)", fontsize=6.8, fontweight="bold",
            color=CLIP_COLOR, ha="left", va="top")
    ax.text(99, 219, "text-aligned global score g", fontsize=6.1, color=DARK,
            ha="left", va="top")
    ax.text(99, 205, "dense map C: multi-scale windows", fontsize=6.1, color=DARK,
            ha="left", va="top")
    ax.text(99, 192, "zero-shot capable (k = 0)", fontsize=5.7, color=GREY,
            ha="left", va="top")

    # DINOv2 branch
    _box(ax, 92, 114, 252, 176, "#FFFFFF", DINO_COLOR, lw=0.9, radius=5, z=1)
    ax.text(99, 170, "DINOv2 ViT-S/14 (frozen)", fontsize=6.8, fontweight="bold",
            color=DINO_COLOR, ha="left", va="top")
    ax.text(99, 153, "patch memory of k normal images", fontsize=6.1, color=DARK,
            ha="left", va="top")
    ax.text(99, 139, "map D: 1 − max cosine similarity", fontsize=6.1, color=DARK,
            ha="left", va="top")
    ax.text(99, 126, "few-shot only (k ≥ 1)", fontsize=5.7, color=GREY,
            ha="left", va="top")

    # fusion box
    _box(ax, 266, 84, 432, 242, "#FFFFFF", "#34495E", lw=0.9, radius=5, z=1)
    ax.text(273, 236, "Training-free fusion", fontsize=6.9, fontweight="bold",
            color=DARK, ha="left", va="top")
    ax.text(273, 219, r"$M = 0.15\,\mathrm{mm}(C) + 0.85\,\mathrm{mm}(D)$",
            fontsize=6.2, color=DARK, ha="left", va="top")
    ax.text(273, 204, r"$S = 0.50\,\sigma(g) + 0.50\,\sigma(\mathrm{peak}\ R)$",
            fontsize=6.2, color=DARK, ha="left", va="top")
    ax.text(273, 190, "M, C, D: batch min–max normalized", fontsize=5.5,
            color=GREY, ha="left", va="top")
    ax.text(273, 178, "R: raw fused map; σ: fixed sigmoid", fontsize=5.5,
            color=GREY, ha="left", va="top")
    ax.text(273, 166, "no test-batch statistics for S", fontsize=5.5,
            color=GREY, ha="left", va="top")
    ax.plot([273, 425], [156, 156], color=PANEL_EDGE, lw=0.7, zorder=2)
    _thumb(ax, amap, 272, 96, 318, 148, cmap="inferno", vmin=0.0, vmax=1.0)
    ax.text(325, 146, "Output", fontsize=6.6, fontweight="bold", color=DARK,
            ha="left", va="top")
    ax.text(325, 131, "localization map", fontsize=6.0, color=DARK, ha="left", va="top")
    ax.text(325, 117, "+ image score S", fontsize=6.0, color=DARK, ha="left", va="top")

    # arrows
    _arrow(ax, (68, 208), (92, 216))
    _arrow(ax, (68, 195), (92, 158))
    _arrow(ax, (68, 136), (92, 134))
    _arrow(ax, (252, 214), (266, 200))
    _arrow(ax, (252, 145), (266, 150))

    # ----------------------------------------------------------- right block
    ax.text(458, 252, "Image AUROC vs. shots k", fontsize=7.0,
            fontweight="bold", color=DARK, ha="left", va="top")
    ax.text(644, 252, "3 seeds", fontsize=5.8, color=GREY, ha="right", va="top")

    chart = fig.add_axes([470 / W, 134 / H, 172 / W, 98 / H])
    chart.set_facecolor("none")
    xs = list(range(4))
    styles = {
        "mvtec_mata": (MATA_COLOR, "-", "o"),
        "mvtec_pc": (BASELINE_COLOR, "-", "s"),
        "visa_mata": (MATA_COLOR, "--", "o"),
        "visa_pc": (BASELINE_COLOR, "--", "s"),
    }
    for key in ("mvtec_pc", "visa_pc", "mvtec_mata", "visa_mata"):
        color, ls, marker = styles[key]
        chart.plot(
            xs, nums[key], color=color, linestyle=ls, marker=marker,
            markersize=2.4, linewidth=1.25, markeredgewidth=0.0,
            zorder=3 if "mata" in key else 2,
        )
    chart.set_ylim(0.785, 0.985)
    chart.set_xlim(-0.3, 3.3)
    chart.set_xticks(xs)
    chart.set_xticklabels([str(k) for k in nums["shots"]])
    chart.set_yticks([0.80, 0.85, 0.90, 0.95])
    chart.tick_params(axis="both", labelsize=5.7, length=1.8, width=0.6, pad=1.2,
                      colors=DARK)
    chart.set_xlabel("normal shots k", fontsize=5.9, labelpad=1.0, color=DARK)
    chart.grid(axis="y", linestyle=":", linewidth=0.5, color="#A9B6C4", alpha=0.8)
    for spine in ("top", "right"):
        chart.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        chart.spines[spine].set_linewidth(0.6)
        chart.spines[spine].set_color("#7F8C9B")

    # manual legend below the chart: row = dataset, columns = method
    def legend_entry(x: float, y: float, color: str, ls: str, text: str) -> None:
        ax.plot([x, x + 12], [y, y], color=color, linestyle=ls, linewidth=1.3,
                solid_capstyle="butt", zorder=6)
        ax.text(x + 15, y, text, fontsize=5.8, color=DARK, ha="left", va="center")

    legend_entry(458, 99, MATA_COLOR, "-", "MATA")
    legend_entry(505, 99, BASELINE_COLOR, "-", "PatchCore")
    ax.text(586, 99, "MVTec AD", fontsize=5.8, color=GREY, ha="left", va="center")
    legend_entry(458, 87, MATA_COLOR, "--", "MATA")
    legend_entry(505, 87, BASELINE_COLOR, "--", "PatchCore")
    ax.text(586, 87, "VisA", fontsize=5.8, color=GREY, ha="left", va="center")

    # ----------------------------------------------------------- bottom band
    ax.text(
        20, 48,
        "Training-free:  k = 0 uses only the CLIP text branch;  k = 1–8 adds a DINOv2 patch memory from normal images.",
        fontsize=6.4, color="white", ha="left", va="center",
    )
    ax.text(
        20, 27,
        f"vs. PatchCore on MVTec AD and VisA: higher on all 4 metrics at k = 1–8 — "
        f"{nums['n_sig']}/{nums['n_cmp']} paired tests, Holm p ≤ {nums['max_p']:.2f}.",
        fontsize=6.4, color="white", ha="left", va="center",
    )

    # ---------------------------------------------------------------- save
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hi_path = OUT_DIR / "gagraphic_300dpi.png"
    fig.savefig(hi_path, dpi=300, facecolor="white")
    plt.close(fig)

    from PIL import Image

    hi = Image.open(hi_path).convert("RGB")
    hi.save(hi_path, optimize=True)
    small = hi.resize((W, H), Image.Resampling.LANCZOS)
    small.save(OUT_DIR / "gagraphic.png", optimize=True)

    jpg_path = OUT_DIR / "gagraphic.jpg"
    best = None
    best_q = 0
    for quality in range(96, 49, -1):
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=quality, optimize=True,
                   subsampling=0, progressive=False)
        if len(buf.getvalue()) <= 45 * 1000:
            best = buf.getvalue()
            best_q = quality
            break
    if best is None:
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=50, optimize=True)
        best = buf.getvalue()
        best_q = 50
    jpg_path.write_bytes(best)

    print(f"wrote {hi_path.relative_to(ROOT)} ({hi.size[0]}x{hi.size[1]}, {hi_path.stat().st_size} B)")
    print(f"wrote {(OUT_DIR / 'gagraphic.png').relative_to(ROOT)} ({small.size[0]}x{small.size[1]}, "
          f"{(OUT_DIR / 'gagraphic.png').stat().st_size} B)")
    print(f"wrote {jpg_path.relative_to(ROOT)} ({small.size[0]}x{small.size[1]}, {len(best)} B, quality {best_q})")
    return 0


if __name__ == "__main__":
    sys.exit(build())
