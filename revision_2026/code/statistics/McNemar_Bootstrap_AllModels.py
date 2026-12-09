#%% md
# McNemar test and paired bootstrap: native vs 4× UltraSharp, for InceptionV3, ResNet50 and VGG16

Same method as the InceptionV3 analysis, applied to every model whose results exist.

* **Pairing check:** both runs must contain the same 44,005 test patches. If `predictions_<run>.csv` files exist, patches are matched **by image id**; otherwise the `.npy` files are used and the labels must agree row by row.
* **McNemar's test:** *b* = wrong with native but correct with 4×, *c* = correct with native but wrong with 4×; χ² with continuity correction (df = 1) and the exact binomial p-value.
* **Paired, class-stratified bootstrap (2,000 resamples, seed 2026; AUC seed 7):** the same patch indices for both models; malignant and benign patches resampled separately so the class ratio is fixed. 95% percentile CIs for each model and for the difference (4× − native).
* A difference is called significant when McNemar's p < 0.05 **and** the 95% CI of the difference excludes 0.

Run on the VM:  `python McNemar_Bootstrap_AllModels.py`  (all models found)  or  `python McNemar_Bootstrap_AllModels.py resnet50`

#%%
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/path/to/project"
OUT_ROOT = f"{BASE}/stats_native_vs_4x"
N_BOOT, THRESHOLD = 2000, 0.5

# model: (native results folder, native run name, 4x results folder, 4x run name)
RUNS = {
    "InceptionV3": (f"{BASE}/results_inceptionv3_299_native_csvsplit", "inceptionv3_299_native_csvsplit",
                    f"{BASE}/results_inceptionv3_299_fulloutput_csvsplit", "inceptionv3_299_fulloutput_csvsplit"),
    "ResNet50":    (f"{BASE}/results_resnet50_native_2stage", "resnet50_native_2stage",
                    f"{BASE}/results_resnet50_sr4x_2stage", "resnet50_sr4x_2stage"),
    "VGG16":       (f"{BASE}/results_vgg16_native_2stage", "vgg16_native_2stage",
                    f"{BASE}/results_vgg16_sr4x_2stage", "vgg16_sr4x_2stage"),
}
ONLY = [a.lower() for a in sys.argv[1:] if not a.startswith("-")]
os.makedirs(OUT_ROOT, exist_ok=True)


def load_run(folder, run):
    """Returns ids (or None), y_true, y_prob."""
    csv = os.path.join(folder, f"predictions_{run}.csv")
    if os.path.exists(csv):
        d = pd.read_csv(csv, dtype={"id": str})
        return d["id"].values, d["y_true"].values.astype(int), d["y_prob"].values.astype(float)
    yt = np.load(os.path.join(folder, f"y_true_{run}.npy")).ravel().astype(int)
    yp = np.load(os.path.join(folder, f"y_prob_{run}.npy")).ravel().astype(float)
    return None, yt, yp


def pair(native, sr):
    (id_n, y_n, p_n), (id_s, y_s, p_s) = native, sr
    if id_n is not None and id_s is not None:
        a = pd.DataFrame({"id": id_n, "y": y_n, "p_native": p_n})
        b = pd.DataFrame({"id": id_s, "y_sr": y_s, "p_sr": p_s})
        m = a.merge(b, on="id", how="inner")
        assert len(m) == len(a) == len(b), f"id mismatch: native {len(a)}, 4x {len(b)}, matched {len(m)}"
        assert np.array_equal(m.y.values, m.y_sr.values), "labels differ for the same id"
        return m.y.values, m.p_native.values, m.p_sr.values, "matched by image id"
    assert len(y_n) == len(y_s), "different number of test patches"
    assert np.array_equal(y_n, y_s), "labels differ row by row: predictions are not paired"
    return y_n, p_n, p_s, "matched by row order (labels identical)"


#%%
def metrics(y, p):
    tp = np.sum((y == 1) & (p == 1)); tn = np.sum((y == 0) & (p == 0))
    fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    prec_pos = tp / (tp + fp) if tp + fp else 0.0; prec_neg = tn / (tn + fn) if tn + fn else 0.0
    f1_pos = 2 * prec_pos * sens / (prec_pos + sens) if prec_pos + sens else 0.0
    f1_neg = 2 * prec_neg * spec / (prec_neg + spec) if prec_neg + spec else 0.0
    return {"accuracy": (tp + tn) / len(y), "sensitivity": sens, "specificity": spec,
            "precision": prec_pos, "f1_macro": (f1_pos + f1_neg) / 2,
            "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp)}


def auc(y, score):
    r = stats.rankdata(score); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


fmt_p = lambda p: "< 0.001" if p < 1e-3 else f"{p:.4f}"
ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
KEYS = [("accuracy", "Accuracy"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
        ("precision", "Precision"), ("f1_macro", "Macro F1"), ("AUC", "AUC")]


def analyse(name, y, prob_n, prob_s, how):
    out = os.path.join(OUT_ROOT, name.lower()); os.makedirs(out, exist_ok=True)
    pred_n, pred_s = (prob_n >= THRESHOLD).astype(int), (prob_s >= THRESHOLD).astype(int)
    print(f"\n==================== {name} ====================")
    print(f"Test patches: {len(y):,} (malignant {y.sum():,}, benign {(1 - y).sum():,}); {how}")
    m_n, m_s = metrics(y, pred_n), metrics(y, pred_s)
    print(f"{'':14s}{'native':>10s}{'4x':>10s}")
    for k, lab in KEYS[:-1]:
        print(f"{lab:14s}{m_n[k]:10.4f}{m_s[k]:10.4f}")
    print(f"{'AUC':14s}{auc(y, prob_n):10.4f}{auc(y, prob_s):10.4f}")
    print(f"{'BCE loss':14s}{bce(y, prob_n):10.4f}{bce(y, prob_s):10.4f}")
    print(f"Confusion native: TN={m_n['TN']:,} FP={m_n['FP']:,} FN={m_n['FN']:,} TP={m_n['TP']:,}")
    print(f"Confusion 4x    : TN={m_s['TN']:,} FP={m_s['FP']:,} FN={m_s['FN']:,} TP={m_s['TP']:,}")

    # ---- McNemar ----
    cn, cs = pred_n == y, pred_s == y
    both_c, both_w = int(np.sum(cn & cs)), int(np.sum(~cn & ~cs))
    b, c = int(np.sum(~cn & cs)), int(np.sum(cn & ~cs))
    chi2_cc = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    chi2_unc = (b - c) ** 2 / (b + c) if b + c else 0.0
    p_chi2 = stats.chi2.sf(chi2_cc, df=1)
    p_exact = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    print("\nMcNemar                  4x correct   4x wrong")
    print(f"native correct         {both_c:10,d} {c:10,d}")
    print(f"native wrong           {b:10,d} {both_w:10,d}")
    print(f"b (native wrong -> 4x correct) = {b:,} | c (native correct -> 4x wrong) = {c:,} | b - c = {b - c:+,}")
    print(f"chi2 (continuity-corrected) = {chi2_cc:.2f} (uncorrected {chi2_unc:.2f}); "
          f"p = {fmt_p(p_chi2)}; exact binomial p = {fmt_p(p_exact)}")

    # ---- paired, class-stratified bootstrap ----
    rng = np.random.default_rng(2026)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boot = {k: {"n": [], "s": [], "d": []} for k, _ in KEYS}
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a, s = metrics(y[idx], pred_n[idx]), metrics(y[idx], pred_s[idx])
        for k, _ in KEYS[:-1]:
            boot[k]["n"].append(a[k]); boot[k]["s"].append(s[k]); boot[k]["d"].append(s[k] - a[k])
    rng_auc = np.random.default_rng(7)
    for _ in range(N_BOOT):
        idx = np.concatenate([rng_auc.choice(pos, len(pos)), rng_auc.choice(neg, len(neg))])
        a_n, a_s = auc(y[idx], prob_n[idx]), auc(y[idx], prob_s[idx])
        boot["AUC"]["n"].append(a_n); boot["AUC"]["s"].append(a_s); boot["AUC"]["d"].append(a_s - a_n)
    point = {k: (m_n[k], m_s[k]) for k, _ in KEYS[:-1]}
    point["AUC"] = (auc(y, prob_n), auc(y, prob_s))

    rows = []
    for k, lab in KEYS:
        (nl, nh), (sl, sh), (dl, dh) = ci(boot[k]["n"]), ci(boot[k]["s"]), ci(boot[k]["d"])
        rows.append({"Model": name, "Metric": lab,
                     "Native": round(point[k][0], 4), "Native 95% CI": f"[{nl:.4f}, {nh:.4f}]",
                     "4x UltraSharp": round(point[k][1], 4), "4x 95% CI": f"[{sl:.4f}, {sh:.4f}]",
                     "Difference (4x - native)": round(point[k][1] - point[k][0], 4),
                     "Difference 95% CI": f"[{dl:+.4f}, {dh:+.4f}]",
                     "CI excludes 0": "yes" if (dh < 0 or dl > 0) else "no"})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n" + table.drop(columns="Model").to_string(index=False))

    mc = pd.DataFrame([[name, len(y), both_c, both_w, b, c, b - c, round(chi2_cc, 2), round(chi2_unc, 2),
                        fmt_p(p_chi2), fmt_p(p_exact), "yes" if p_chi2 < 0.05 else "no"]],
                      columns=["Model", "n", "correct_both", "wrong_both", "b_native_wrong_4x_correct",
                               "c_native_correct_4x_wrong", "b_minus_c", "chi2_cc", "chi2_uncorrected",
                               "p_chi2", "p_exact", "significant_0.05"])
    table.to_csv(f"{out}/{name.lower()}_bootstrap.csv", index=False)
    mc.to_csv(f"{out}/{name.lower()}_mcnemar.csv", index=False)
    summary = (f"{name}, test n = {len(y):,}. 4x UltraSharp vs native: accuracy {m_s['accuracy']:.2%} vs {m_n['accuracy']:.2%} "
               f"(difference {m_s['accuracy'] - m_n['accuracy']:+.4f}, 95% CI {rows[0]['Difference 95% CI']}); "
               f"sensitivity {m_s['sensitivity']:.2%} vs {m_n['sensitivity']:.2%} (95% CI {rows[1]['Difference 95% CI']}); "
               f"specificity {m_s['specificity']:.2%} vs {m_n['specificity']:.2%} (95% CI {rows[2]['Difference 95% CI']}); "
               f"McNemar chi2 = {chi2_cc:.2f}, b = {b}, c = {c}, p {'< 0.001' if p_chi2 < 1e-3 else '= ' + fmt_p(p_chi2)}.")
    open(f"{out}/summary.txt", "w").write(summary + "\n")
    print("\n" + summary)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        d = [r["Difference (4x - native)"] for r in rows]
        lo = [float(r["Difference 95% CI"].strip("[]").split(",")[0]) for r in rows]
        hi = [float(r["Difference 95% CI"].strip("[]").split(",")[1]) for r in rows]
        ax.errorbar(d, range(len(rows)), xerr=[np.subtract(d, lo), np.subtract(hi, d)], fmt="o", capsize=4)
        ax.axvline(0, color="grey", lw=0.8, ls="--")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab for _, lab in KEYS]); ax.invert_yaxis()
        ax.set_xlabel("Difference, 4× UltraSharp − native (95% paired bootstrap CI)")
        ax.set_title(f"{name}: effect of 4× UltraSharp on the independent test set", fontsize=10)
        fig.tight_layout(); fig.savefig(f"{out}/{name.lower()}_differences.png", dpi=300); plt.close(fig)
    except Exception as e:
        print("plot not saved:", e)
    print(f"Saved in {out}")
    return table, mc


#%%
all_boot, all_mc = [], []
for name, (dn, rn, ds, rs) in RUNS.items():
    if ONLY and name.lower() not in ONLY:
        continue
    try:
        native, sr = load_run(dn, rn), load_run(ds, rs)
    except FileNotFoundError as e:
        print(f"\n[{name}] skipped - results not found ({e.filename})")
        continue
    y, p_n, p_s, how = pair(native, sr)
    t, m = analyse(name, y, p_n, p_s, how)
    all_boot.append(t); all_mc.append(m)

if all_boot:
    pd.concat(all_boot).to_csv(f"{OUT_ROOT}/ALL_bootstrap.csv", index=False)
    pd.concat(all_mc).to_csv(f"{OUT_ROOT}/ALL_mcnemar.csv", index=False)
    print(f"\nCombined tables: {OUT_ROOT}/ALL_bootstrap.csv, {OUT_ROOT}/ALL_mcnemar.csv")
