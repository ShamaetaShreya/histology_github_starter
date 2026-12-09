#!/usr/bin/env python3
"""
Visual comparison: original vs bicubic vs UltraSharp vs Real-ESRGAN vs SwinIR.

Run it in the same folder as sr_fidelity_3models.py, on the same VM -- it
imports that script's paths, builders and loaders, so nothing is configured
twice and the images shown are the images that were measured.

    python sr_visual_compare.py

Writes three figures to sr_visual_compare/ :

    fig1_full.png    the whole 384x384 patch, five ways
    fig2_roi.png     the central 32x32 that carries the label, magnified
    fig3_added.png   what each model ADDED relative to bicubic, amplified

fig3 is the one that shows the argument.  Bicubic is the no-AI control, so
|model - bicubic| is exactly the content the network invented.  Where SwinIR
adds a thin outline around existing structure (a sharpening layer), the two
GAN models add texture inside the tissue (new structure).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sr_fidelity_3models as M   # paths, builders, load01/resize/upscale

# ---------------------------------------------------------------------------
N_SHOW   = 4          # patches to display (half malignant, half benign)
AMPLIFY  = 4.0        # gain on the difference maps in fig3
OUT      = "sr_visual_compare"
DPI      = 200
ROI      = M.ROI_FRAC  # (32/96, 64/96)


def pick(ids, labels, n):
    """Half malignant, half benign where labels exist, else the first n."""
    if labels is None or all(l is None for l in labels):
        return ids[:n]
    df = pd.DataFrame({"id": ids, "label": labels})
    out = []
    for lab in (1, 0):
        g = df[df.label == lab]
        out += g["id"].tolist()[: n // 2]
    return (out + ids)[:n]


def panel(ax, img, title=None, ylabel=None):
    ax.imshow(np.clip(img, 0, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if M.torch.cuda.is_available() else "cpu"
    print("device", device)

    ids, labels = M.read_selection(M.SELECTION)
    show = pick(ids, labels, N_SHOW)
    lab_of = dict(zip(ids, labels))
    print("showing:", show)

    # same arms as the measurement run
    nets, use_saved = {}, M.USE_SAVED_ULTRASHARP
    for name, path in M.WEIGHTS.items():
        if name == "4x-UltraSharp" and use_saved:
            continue
        if not os.path.exists(path):
            print("  SKIPPED (not found):", name)
            continue
        nets[name] = M.BUILDERS[name](path).to(device).eval().float()

    arms = ["original", "bicubic", "4x-UltraSharp", "Real-ESRGAN x4", "SwinIR-M x4"]
    data = {}
    for pid in show:
        o = M.load01(M.find_image(M.ORIG_DIR, pid))
        if o.shape[0] != M.SRC_SIZE:
            o = M.resize(o, M.SRC_SIZE)
        d = {"original": np.kron(o, np.ones((4, 4, 1))).astype(np.float32),  # nearest x4
             "bicubic": np.clip(M.resize(o, M.SR_SIZE, "bicubic"), 0, 1).astype(np.float32)}
        if use_saved:
            s = M.load01(M.find_image(M.SR_DIR, pid))
            d["4x-UltraSharp"] = s if s.shape[0] == M.SR_SIZE else M.resize(s, M.SR_SIZE)
        for name, net in nets.items():
            d[name] = M.upscale(net, o, device)
        data[pid] = d

    present = [a for a in arms if a in data[show[0]]]
    lo, hi = int(ROI[0] * M.SR_SIZE), int(ROI[1] * M.SR_SIZE)

    # --- fig 1: the whole patch ------------------------------------------
    f, axes = plt.subplots(len(show), len(present),
                           figsize=(2.3 * len(present), 2.4 * len(show)))
    axes = np.atleast_2d(axes)
    for r, pid in enumerate(show):
        for c, a in enumerate(present):
            panel(axes[r, c], data[pid][a], a if r == 0 else None,
                  ("malignant" if lab_of.get(pid) == 1 else "benign") if c == 0 else None)
    f.suptitle("4x upscaling, whole 96x96 patch (original shown at nearest-neighbour x4)",
               fontsize=11)
    f.tight_layout()
    f.savefig(os.path.join(OUT, "fig1_full.png"), dpi=DPI, bbox_inches="tight")
    plt.close(f)

    # --- fig 2: the ROI that carries the label ---------------------------
    f, axes = plt.subplots(len(show), len(present),
                           figsize=(2.3 * len(present), 2.4 * len(show)))
    axes = np.atleast_2d(axes)
    for r, pid in enumerate(show):
        for c, a in enumerate(present):
            panel(axes[r, c], data[pid][a][lo:hi, lo:hi], a if r == 0 else None,
                  ("malignant" if lab_of.get(pid) == 1 else "benign") if c == 0 else None)
    f.suptitle("Central 32x32 region that defines the label, magnified", fontsize=11)
    f.tight_layout()
    f.savefig(os.path.join(OUT, "fig2_roi.png"), dpi=DPI, bbox_inches="tight")
    plt.close(f)

    # --- fig 3: what each model ADDED relative to bicubic ----------------
    sr_arms = [a for a in present if a not in ("original", "bicubic")]
    f, axes = plt.subplots(len(show), len(sr_arms) + 1,
                           figsize=(2.3 * (len(sr_arms) + 1), 2.4 * len(show)))
    axes = np.atleast_2d(axes)
    for r, pid in enumerate(show):
        panel(axes[r, 0], data[pid]["bicubic"][lo:hi, lo:hi],
              "bicubic (reference)" if r == 0 else None,
              ("malignant" if lab_of.get(pid) == 1 else "benign") if True else None)
        for c, a in enumerate(sr_arms, start=1):
            diff = np.abs(data[pid][a] - data[pid]["bicubic"])[lo:hi, lo:hi]
            panel(axes[r, c], np.clip(diff * AMPLIFY, 0, 1),
                  ("|%s - bicubic|" % a.split()[0]) if r == 0 else None)
    f.suptitle("Content each model invented, relative to the no-AI control (x%g gain)"
               % AMPLIFY, fontsize=11)
    f.tight_layout()
    f.savefig(os.path.join(OUT, "fig3_added.png"), dpi=DPI, bbox_inches="tight")
    plt.close(f)

    print("\nwritten:")
    for n in ("fig1_full.png", "fig2_roi.png", "fig3_added.png"):
        print("  %s/%s" % (OUT, n))


if __name__ == "__main__":
    main()
