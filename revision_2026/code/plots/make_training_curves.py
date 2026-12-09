import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
import os
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "training_curves", "logs") + os.sep
RUNS = [
    ("curves_resnet50_native",    "ResNet50",    "native",                  "training_log_resnet50_original.csv"),
    ("curves_resnet50_4x",        "ResNet50",    r"4$\times$ UltraSharp",   "training_log_resnet50_4x.csv"),
    ("curves_vgg16_native",       "VGG16",       "native",                  "training_log_vgg16_original.csv"),
    ("curves_vgg16_4x",           "VGG16",       r"4$\times$ UltraSharp",   "training_log_vgg16_4x.csv"),
    ("curves_inceptionv3_native", "InceptionV3", "native",                  "training_log_inceptionv3_original.csv"),
    ("curves_inceptionv3_4x",     "InceptionV3", r"4$\times$ UltraSharp",   "training_log_inceptionv3_4x.csv"),
]
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
for fn, arch, arm, src in RUNS:
    d = pd.read_csv(A + src); assert len(d) == 20, (fn, len(d))
    ep = d["epoch"] + 1
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.25))
    for ax, (tr, va, ylab, loc) in zip(axes, [("accuracy", "val_accuracy", "Accuracy", "upper left"),
                                             ("loss", "val_loss", "Binary cross-entropy", "upper right")]):
        ax.plot(ep, d[tr], "-o", color=BLUE, ms=4, lw=1.6, label="Training")
        ax.plot(ep, d[va], "-s", color=ORANGE, ms=4, lw=1.6, label="Validation (35,204)")
        ax.axvline(8.5, color="grey", ls="--", lw=1)
        ax.text(8.75, 0.985, r"fine-tuning $\rightarrow$", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=8.5, color="grey")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2.5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.set_xlim(0.2, 20.8)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.38 * (hi - lo))
        if tr == "accuracy":
            ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= 0.9999])
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylab)
        anchor = (0.01, 0.905) if loc == "upper left" else (0.99, 0.905)
        ax.legend(loc=loc, bbox_to_anchor=anchor, fontsize=8.5)
    fig.suptitle(f"{arch} – " + ("Before enhancement" if arm == "native" else "After 4× UltraSharp"), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(fn + ".png", dpi=300); fig.savefig(fn + ".pdf"); plt.close(fig)
    b = d.val_loss.idxmin()
    print(f"{fn:28s} final val_acc {d.val_accuracy.iloc[-1]:.4f}  best val_loss {d.val_loss.min():.4f} @ epoch {b+1}")
