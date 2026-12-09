"""Brier score with paired, class-stratified bootstrap 95% CIs (2,000 resamples, seed 2026).

Reads results/classification/<model>/<model>_per_patch.csv (y_true, prob_native, prob_4x)
and writes results/classification/ALL_brier_bootstrap.csv. Same resampling scheme as
McNemar_Bootstrap_AllModels.py: the same patch indices for both conditions, tumor-positive
and tumor-negative patches resampled separately.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "classification")
N_BOOT, SEED = 2000, 2026

rows = []
for key, name in [("resnet50", "ResNet50"), ("vgg16", "VGG16"), ("inceptionv3", "InceptionV3")]:
    d = pd.read_csv(os.path.join(ROOT, key, f"{key}_per_patch.csv"))
    y = d["y_true"].values
    a = (d["prob_native"].values - y) ** 2
    b = (d["prob_4x"].values - y) ** 2
    rng = np.random.default_rng(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    A, B, D = [], [], []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        A.append(a[i].mean()); B.append(b[i].mean()); D.append(b[i].mean() - a[i].mean())
    q = lambda v: np.percentile(v, [2.5, 97.5])
    rows.append(dict(model=name,
                     brier_native=a.mean(), brier_native_lo=q(A)[0], brier_native_hi=q(A)[1],
                     brier_4x=b.mean(), brier_4x_lo=q(B)[0], brier_4x_hi=q(B)[1],
                     diff=b.mean() - a.mean(), diff_lo=q(D)[0], diff_hi=q(D)[1]))

out = pd.DataFrame(rows).round(4)
out.to_csv(os.path.join(ROOT, "ALL_brier_bootstrap.csv"), index=False)
print(out.to_string(index=False))
