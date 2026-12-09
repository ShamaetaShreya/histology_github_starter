# =============================================================================
# Quantitative XAI evaluation: native (before) vs 4x UltraSharp (after) for ResNet50, VGG16 and InceptionV3
# Grad-CAM, LIME and SHAP on the SAME 200 hold-out patches (split_test_80.csv) for every architecture.
#
#   python XAI_Evaluation_AllModels.py                     # all three architectures, one after another
#   python XAI_Evaluation_AllModels.py resnet50            # one architecture
#   python XAI_Evaluation_AllModels.py --stats-only        # re-run only the statistics and tables
#
# Each architecture writes its own folder (xai_eval_resnet50, xai_eval_vgg16_v2, xai_eval_inceptionv3_v2)
# with per_patch_metrics.csv, per_patch_curves.csv, stats_native_vs_4x.csv, stats_between_methods.csv,
# table_paper_style_<arch>.csv, summary.txt and config.json.
#
# Check against the released results: running --stats-only on the released per-patch files reproduces
# stats_native_vs_4x.csv, stats_between_methods.csv and table_paper_style_*.csv exactly for all three
# architectures, and the saved config.json of each run matches the settings below.
#
# What it measures for every patch, every model, every method:
#   1. Faithfulness (does the map point at pixels the model really uses?)
#        - Deletion AUC   : remove the most important pixels first; a faithful map makes the
#                           class probability drop fast  -> LOWER is better
#        - Insertion AUC  : add the most important pixels to a blurred image first; a faithful
#                           map makes the probability rise fast -> HIGHER is better
#        - A RANDOM map is run through the same test as a floor: a useful method must beat it.
#   2. Localisation on malignant patches (PCam label = tumour in the central 32x32 px)
#        - ROI energy     : share of the map's positive mass inside the central region
#                           (a random map gives ~0.11) -> HIGHER is better
#        - Pointing game  : is the map's maximum inside the central region? (hit rate)
#        - ROI / outside ratio of mean activation
#   3. Stability: map on the image vs map on the horizontally flipped image (flipped back),
#      Pearson r -> HIGHER is better (the models were trained with random flips)
#   4. Descriptive map statistics in the style of Tables 5/6 (on the max-normalised map):
#      mean activation, SD, % strong activations (>= 0.5), mean activation in ROI, entropy
#
# Statistics (written to CSV + summary.txt):
#   - native vs 4x for each method and metric: paired Wilcoxon signed-rank test,
#     matched-pairs rank-biserial effect size, paired bootstrap 95% CI of the mean
#     difference (2,000 resamples), Holm correction; exact McNemar for the pointing game
#   - between methods within each model: Friedman test + pairwise Wilcoxon (Holm)
#
# Run (resumable: if it stops, run it again and it continues where it left off):
#   conda activate tf213
#   pip install lime==0.2.0.1 shap==0.44.1 scikit-image scipy matplotlib
#   python InceptionV3_XAI_Evaluation.py
#
# Approximate time on one NVIDIA L4 with 200 patches: 1 to 1.5 hours (LIME is the slow part).
# =============================================================================

import os, sys, time, json, warnings
import numpy as np
import pandas as pd

# ------------------------------- CONFIG --------------------------------------
BASE = "/path/to/project"
DATA = f"{BASE}/data/pcam_raw"

# name : (model .h5, test image folder, train image folder (SHAP background), saved y_prob for the sanity check)
def _runs(native_run, sr_run):
    return {"native": (f"{BASE}/results_{native_run}/{native_run}_best.h5", f"{DATA}/train", f"{DATA}/train",
                       f"{BASE}/results_{native_run}/y_prob_{native_run}.npy"),
            "sr4x":   (f"{BASE}/results_{sr_run}/{sr_run}_best.h5", f"{DATA}/test_full_output",
                       f"{DATA}/train_full_output", f"{BASE}/results_{sr_run}/y_prob_{sr_run}.npy")}


ARCHS = {
    # key: (display name, backbone name inside the saved model, input size, preprocess_input, runs, output folder)
    "resnet50":    ("ResNet50", "resnet50", (224, 224), "resnet50",
                    _runs("resnet50_native_2stage", "resnet50_sr4x_2stage"), "xai_eval_resnet50"),
    "vgg16":       ("VGG16", "vgg16", (224, 224), "vgg16",
                    _runs("vgg16_native_2stage", "vgg16_sr4x_2stage"), "xai_eval_vgg16_v2"),
    "inceptionv3": ("InceptionV3", "inception", (299, 299), "inception_v3",
                    _runs("inceptionv3_299_native_csvsplit", "inceptionv3_299_sr4x_csvsplit"), "xai_eval_inceptionv3_v2"),
}
TRAIN_CSV = f"{DATA}/split_train_80.csv"
TEST_CSV  = f"{DATA}/split_test_80.csv"
SEED            = 2026
N_PER_CLASS     = 100          # 100 malignant + 100 benign hold-out patches (same ids for both models)
TARGET          = "true"       # explain the ground-truth class, so both models are explained for the same target

# Grad-CAM: output of the backbone's last convolutional stage, gradients of the class logit, ReLU, bilinear upsampling
# LIME
LIME_NUM_SAMPLES = 1000
LIME_SEGMENTER   = dict(algo_type="quickshift", kernel_size=4, max_dist=200, ratio=0.2)  # LIME defaults
LIME_BATCH       = 64
# SHAP (GradientExplainer = expected gradients), background = training patches of the same domain
SHAP_BACKGROUND  = 50
SHAP_NSAMPLES    = 200
SHAP_BACKEND     = "auto"      # "auto": use the shap library, fall back to the identical built-in expected-gradients code if shap fails

COMPUTE_STABILITY = True       # flip test (doubles LIME/SHAP time)
DEL_INS_STEPS     = 20         # 0%, 5%, ..., 100% of pixels
INSERTION_BLUR_SIGMA_299 = 10.0  # Gaussian blur at 299x299 for the insertion start image (scaled to the input size)
SAVE_MAPS         = True       # save every map (float16 .npz) so the numbers can be re-checked later
N_BOOT            = 2000
METHODS           = ["gradcam", "lime", "shap"]
# Mean Feature Contribution Score: drop in the true-class probability after the top 20% of
# attributed pixels are replaced by the mean image color = first 20% of the deletion curve.
CONTRIB_FRACTION  = 0.2
CONTRIB_STEP      = int(round(CONTRIB_FRACTION * DEL_INS_STEPS))   # = 4 with 5% steps

# -----------------------------------------------------------------------------


def configure(key):
    """Set the per-architecture globals used by the functions below."""
    global ARCH_KEY, ARCH_NAME, BACKBONE_KEY, IMG_SIZE, PREPROCESS, MODELS, OUT_DIR, ROI, INSERTION_BLUR_SIGMA
    global MET_FILE, CURVE_FILE, MAP_DIR
    ARCH_KEY = key
    ARCH_NAME, BACKBONE_KEY, IMG_SIZE, PREPROCESS, MODELS, out = ARCHS[key]
    OUT_DIR = f"{BASE}/{out}"
    # central 32x32 of the 96x96 patch, mapped to the model input (299: rows 100..198; 224: rows 75..148)
    ROI = slice(int(round(32 / 96 * IMG_SIZE[0])), int(round(64 / 96 * IMG_SIZE[0])))
    INSERTION_BLUR_SIGMA = INSERTION_BLUR_SIGMA_299 * IMG_SIZE[0] / 299
    MET_FILE = os.path.join(OUT_DIR, "per_patch_metrics.csv")
    CURVE_FILE = os.path.join(OUT_DIR, "per_patch_curves.csv")
    MAP_DIR = os.path.join(OUT_DIR, "maps")


STEPS      = np.linspace(0, 1, DEL_INS_STEPS + 1)


def log(*a):
    print(*a, flush=True)


# =============================================================================
# Pure-numpy metric functions
# =============================================================================
def norm01(m):
    m = np.maximum(np.asarray(m, dtype=np.float64), 0)
    mx = m.max()
    return m / mx if mx > 0 else m


def entropy(m, eps=1e-12):
    p = norm01(m).ravel()
    s = p.sum()
    if s <= 0:
        return np.nan
    p = p / s
    return float(-np.sum(p * np.log(p + eps)))


def pearson(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def map_metrics(amap):
    """amap: 2-D positive (class-oriented) attribution map on the 299x299 grid."""
    m = norm01(amap)
    pos = np.maximum(amap, 0)
    roi_mask = np.zeros_like(m, dtype=bool); roi_mask[ROI, ROI] = True
    tot = pos.sum()
    r, c = np.unravel_index(np.argmax(m), m.shape)
    out_mean = m[~roi_mask].mean()
    return {
        "mean_activation":     float(m.mean()),
        "sd_activation":       float(m.std()),
        "pct_strong":          float((m >= 0.5).mean() * 100),
        "mean_activation_roi": float(m[roi_mask].mean()),
        "entropy":             entropy(amap),
        "roi_energy":          float(pos[roi_mask].sum() / tot) if tot > 0 else np.nan,
        "pointing_hit":        float(roi_mask[r, c]) if tot > 0 else np.nan,
        "roi_out_ratio":       float(m[roi_mask].mean() / out_mean) if out_mean > 0 else np.nan,
        "degenerate_map":      int(tot <= 0),
    }


def pixel_order(amap, rng):
    """Most important pixel first; ties (e.g. LIME superpixels) broken at random."""
    flat = np.asarray(amap, float).ravel()
    return np.lexsort((rng.random(flat.size), -flat))


def del_ins_batch(x, amap, mean_color, blurred, rng):
    """Build the deletion and insertion image sequences for one map (2*(STEPS) images)."""
    n = x.shape[0] * x.shape[1]
    order = pixel_order(amap, rng)
    x_flat = x.reshape(-1, 3)
    dels, ins = [], []
    for f in STEPS:
        k = int(round(f * n))
        d = x_flat.copy(); d[order[:k]] = mean_color
        i = blurred.reshape(-1, 3).copy(); i[order[:k]] = x_flat[order[:k]]
        dels.append(d.reshape(x.shape)); ins.append(i.reshape(x.shape))
    return np.stack(dels + ins).astype(np.float32)


_trapz = getattr(np, "trapezoid", None) or np.trapz    # numpy 1.x and 2.x


def auc01(curve):
    return float(_trapz(curve, STEPS))


# =============================================================================
# Statistics
# =============================================================================
HIGHER_BETTER = {"feature_contribution": True, "deletion_auc": False, "deletion_auc_norm": False, "insertion_auc": True, "roi_energy": True,
                 "pointing_hit": True, "roi_out_ratio": True, "stability_pearson": True}
DESCRIPTIVE = ["mean_activation", "sd_activation", "pct_strong", "mean_activation_roi", "entropy"]
MALIGNANT_ONLY = {"roi_energy", "pointing_hit", "roi_out_ratio", "mean_activation_roi"}


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan)
    ok = ~np.isnan(p); idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]; m = len(order); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); out[i] = running
    return out


def rank_biserial(d):
    from scipy.stats import rankdata
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot_ci_mean(d, rng):
    d = np.asarray(d, float)
    bs = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(a, b, zero_method="wilcox").pvalue)


def native_vs_sr(df):
    from scipy.stats import binomtest
    rng = np.random.default_rng(SEED)
    rows = []
    metrics = list(HIGHER_BETTER) + DESCRIPTIVE
    for method in METHODS + ["random"]:
        for met in metrics:
            sub = df[df.method == method]
            if met in MALIGNANT_ONLY:
                sub = sub[sub.label == 1]
            w = sub.pivot_table(index="id", columns="model", values=met)
            if not {"native", "sr4x"} <= set(w.columns):
                continue
            w = w.dropna()
            if len(w) < 5:
                continue
            a, b = w["native"].values, w["sr4x"].values
            d = b - a
            lo, hi = boot_ci_mean(d, rng)
            if met == "pointing_hit":
                bb = int(np.sum((a == 0) & (b == 1))); cc = int(np.sum((a == 1) & (b == 0)))
                p = binomtest(min(bb, cc), bb + cc, 0.5).pvalue if bb + cc > 0 else 1.0
                test = f"exact McNemar (b={bb}, c={cc})"; eff = np.nan
            else:
                p = wilcoxon_p(b, a); test = "Wilcoxon signed-rank"; eff = rank_biserial(d)
            better = ""
            if met in HIGHER_BETTER:
                better = "4x" if (np.mean(d) > 0) == HIGHER_BETTER[met] else "native"
            rows.append({"method": method, "metric": met, "n_pairs": len(w),
                         "subset": "malignant" if met in MALIGNANT_ONLY else "all",
                         "native_mean": a.mean(), "native_sd": a.std(ddof=1),
                         "sr4x_mean": b.mean(), "sr4x_sd": b.std(ddof=1),
                         "mean_diff_4x_minus_native": d.mean(), "diff_CI95_low": lo, "diff_CI95_high": hi,
                         "test": test, "p": p, "effect_rank_biserial": eff,
                         "direction": "higher is better" if HIGHER_BETTER.get(met) else
                                      ("lower is better" if met in HIGHER_BETTER else "descriptive"),
                         "favours": better})
    out = pd.DataFrame(rows)
    # Holm correction within two families: the faithfulness/localization/stability metrics,
    # and the descriptive map statistics.
    out["p_holm"] = np.nan
    for fam in [out["direction"] == "descriptive", out["direction"] != "descriptive"]:
        out.loc[fam, "p_holm"] = holm(out.loc[fam, "p"].values)
    out["significant_holm_0.05"] = np.where(out["p_holm"] < 0.05, "yes", "no")
    return out


def between_methods(df):
    from scipy.stats import friedmanchisquare
    rows = []
    for model in ["native", "sr4x"]:
        for met in ["deletion_auc", "insertion_auc", "roi_energy", "pointing_hit", "stability_pearson"]:
            sub = df[(df.model == model)]
            if met in MALIGNANT_ONLY:
                sub = sub[sub.label == 1]
            w = sub.pivot_table(index="id", columns="method", values=met).dropna(axis=1, how="all").dropna()
            meths = [m for m in METHODS + ["random"] if m in w.columns]
            if len(meths) < 2 or len(w) < 5:
                continue
            fr_p = friedmanchisquare(*[w[m].values for m in meths]).pvalue if len(meths) >= 3 else np.nan
            pair_rows = []
            for i in range(len(meths)):
                for j in range(i + 1, len(meths)):
                    a, b = w[meths[i]].values, w[meths[j]].values
                    pair_rows.append({"model": model, "metric": met, "n": len(w), "friedman_p": fr_p,
                                      "method_A": meths[i], "method_B": meths[j],
                                      "mean_A": a.mean(), "mean_B": b.mean(),
                                      "p": wilcoxon_p(a, b), "effect_rank_biserial_B_minus_A": rank_biserial(b - a)})
            pr = pd.DataFrame(pair_rows); pr["p_holm"] = holm(pr["p"].values)
            rows.append(pr)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# =============================================================================
# TensorFlow part
# =============================================================================
def tf_setup():
    global tf, tfio, keras, layers
    import tensorflow as tf
    import tensorflow_io as tfio
    from tensorflow import keras
    from tensorflow.keras import layers
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    tf.keras.utils.set_random_seed(SEED)


def load_image(path):
    """Identical to the training pipeline: decode TIFF, float32 0-255, first 3 channels, bilinear resize to 299."""
    raw = tf.io.read_file(path)
    img = tfio.experimental.image.decode_tiff(raw)
    img = tf.cast(img, tf.float32)
    if img.shape[-1] == 1:
        img = tf.image.grayscale_to_rgb(img)
    native_hw = tuple(img.shape[:2])
    img = img[..., :3]
    img = tf.image.resize(img, IMG_SIZE)
    return img.numpy().astype(np.float32), native_hw


def build_models(h5):
    model = tf.keras.models.load_model(h5, compile=False)
    base = None
    for l in model.layers:
        if isinstance(l, tf.keras.Model) and BACKBONE_KEY in l.name.lower():
            base = l
    if base is None:
        raise RuntimeError(f"Could not find the {ARCH_NAME} backbone inside the saved model; layers: "
                           + ", ".join(l.name for l in model.layers))
    dense = model.get_layer("prediction")
    inp = keras.Input(shape=IMG_SIZE + (3,))
    z = getattr(keras.applications, PREPROCESS).preprocess_input(inp)   # same preprocessing as in training
    conv = base(z, training=False)                           # last convolutional stage of the backbone
    pooled = layers.GlobalAveragePooling2D()(conv)
    logit_layer = layers.Dense(1, name="logit")
    logit = logit_layer(pooled)
    logit_layer.set_weights(dense.get_weights())
    cam_model = keras.Model(inp, [conv, logit])
    logit_model = keras.Model(inp, logit)
    return model, cam_model, logit_model


def make_prob_fn(model):
    def prob(batch):  # batch: (n,299,299,3) float 0-255 -> P(malignant)
        out = []
        for s in range(0, len(batch), LIME_BATCH):
            out.append(model(tf.convert_to_tensor(batch[s:s + LIME_BATCH]), training=False).numpy().ravel())
        return np.concatenate(out)
    return prob


def gradcam(cam_model, x, target):
    xt = tf.convert_to_tensor(x[None])
    with tf.GradientTape() as tape:
        conv, logit = cam_model(xt, training=False)
        score = logit[:, 0] if target == 1 else -logit[:, 0]
    g = tape.gradient(score, conv)
    w = tf.reduce_mean(g, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))
    cam = tf.image.resize(cam[..., None], IMG_SIZE, method="bilinear")[0, ..., 0]
    return cam.numpy().astype(np.float64)


def lime_map(explainer, segmenter, prob_fn, x, target, seed):
    def clf(imgs01):
        p = prob_fn(np.asarray(imgs01, np.float32) * 255.0)
        return np.stack([1 - p, p], axis=1)
    exp = explainer.explain_instance(x / 255.0, clf, labels=(0, 1), top_labels=None, hide_color=None,
                                     num_samples=LIME_NUM_SAMPLES, batch_size=LIME_BATCH,
                                     segmentation_fn=segmenter, random_seed=seed)
    weights = dict(exp.local_exp[target])
    seg = exp.segments
    lut = np.zeros(seg.max() + 1)
    for k, v in weights.items():
        lut[k] = v
    return np.maximum(lut[seg], 0).astype(np.float64)


class ShapRunner:
    """SHAP GradientExplainer (expected gradients) on the class logit."""
    def __init__(self, logit_model, background):
        self.logit_model, self.bg = logit_model, background.astype(np.float32)
        self.backend = SHAP_BACKEND
        self.explainer = None
        if self.backend in ("auto", "shap"):
            try:
                import shap
                self.explainer = shap.GradientExplainer(logit_model, self.bg)
                self.backend = "shap"
                log(f"  SHAP: shap {shap.__version__} GradientExplainer")
            except Exception as e:
                if SHAP_BACKEND == "shap":
                    raise
                log(f"  SHAP: shap library failed ({e!r}); using built-in expected gradients")
                self.backend = "builtin"

    def _builtin(self, x, seed):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(self.bg), SHAP_NSAMPLES)
        alpha = rng.random(SHAP_NSAMPLES).astype(np.float32)
        phis = np.zeros_like(x, dtype=np.float64)
        for s in range(0, SHAP_NSAMPLES, 25):
            ref = self.bg[idx[s:s + 25]]; a = alpha[s:s + 25, None, None, None]
            xs = tf.convert_to_tensor(ref + a * (x[None] - ref))
            with tf.GradientTape() as tape:
                tape.watch(xs)
                out = tf.reduce_sum(self.logit_model(xs, training=False))
            g = tape.gradient(out, xs).numpy()
            phis += (g * (x[None] - ref)).sum(0)
        return phis / SHAP_NSAMPLES

    def __call__(self, x, target, seed):
        if self.backend == "shap":
            try:
                sv = self.explainer.shap_values(x[None], nsamples=SHAP_NSAMPLES, rseed=seed)
                sv = np.asarray(sv[0] if isinstance(sv, list) else sv, dtype=np.float64)
                sv = sv.reshape(IMG_SIZE + (3,))
            except Exception as e:
                if SHAP_BACKEND == "shap":
                    raise
                log(f"  SHAP: shap_values failed ({e!r}); switching to built-in expected gradients")
                self.backend = "builtin"
                sv = self._builtin(x, seed)
        else:
            sv = self._builtin(x, seed)
        sign = 1.0 if target == 1 else -1.0
        return np.maximum(sign * sv.sum(-1), 0)


def sample_patches():
    test_df = pd.read_csv(TEST_CSV)
    test_df["row"] = np.arange(len(test_df))          # row index == position in the saved y_prob .npy
    rng = np.random.default_rng(SEED)
    parts = []
    for lab in [1, 0]:
        idx = np.where(test_df["label"].values == lab)[0]
        parts.append(test_df.iloc[rng.choice(idx, N_PER_CLASS, replace=False)])
    s = pd.concat(parts).reset_index(drop=True)
    tr = pd.read_csv(TRAIN_CSV)
    bg_ids = tr["id"].values[np.random.default_rng(SEED + 1).choice(len(tr), SHAP_BACKGROUND, replace=False)]
    return s[["id", "label", "row"]], bg_ids


def done_keys():
    if not os.path.exists(MET_FILE):
        return set()
    d = pd.read_csv(MET_FILE, usecols=["model", "id"])
    return set(zip(d.model, d.id))


def append_rows(rows, path):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def run_model(name, sample, bg_ids):
    h5, test_dir, train_dir, yprob_path = MODELS[name]
    log(f"\n=== {name}: {h5}")
    model, cam_model, logit_model = build_models(h5)
    prob_fn = make_prob_fn(model)
    from scipy.ndimage import gaussian_filter
    from lime import lime_image
    from lime.wrappers.scikit_image import SegmentationAlgorithm

    # sanity check 1: logit model == saved model
    x0, hw0 = load_image(os.path.join(test_dir, f"{sample.id.iloc[0]}.tif"))
    p_m = prob_fn(x0[None])[0]; p_l = 1 / (1 + np.exp(-logit_model(x0[None]).numpy().ravel()[0]))
    assert abs(p_m - p_l) < 1e-4, f"logit model mismatch {p_m} vs {p_l}"
    log(f"  input size on disk: {hw0} -> resized to {IMG_SIZE}; logit model check OK")

    saved_prob = np.load(yprob_path).ravel() if os.path.exists(yprob_path) else None
    bg = np.stack([load_image(os.path.join(train_dir, f"{i}.tif"))[0] for i in bg_ids])
    shap_run = ShapRunner(logit_model, bg)
    lime_exp = lime_image.LimeImageExplainer(random_state=SEED)
    segmenter = SegmentationAlgorithm(**LIME_SEGMENTER, random_seed=SEED)

    done = done_keys()
    max_dev = 0.0
    for k, r in sample.iterrows():
        if (name, r.id) in done:
            continue
        t0 = time.time()
        x, _ = load_image(os.path.join(test_dir, f"{r.id}.tif"))
        label = int(r.label)
        target = label if TARGET == "true" else None
        p1 = float(prob_fn(x[None])[0])
        if target is None:
            target = int(p1 >= 0.5)
        if saved_prob is not None:
            max_dev = max(max_dev, abs(p1 - saved_prob[int(r.row)]))
        seed = SEED + int(k)
        rng = np.random.default_rng(seed)

        maps = {"gradcam": gradcam(cam_model, x, target),
                "lime": lime_map(lime_exp, segmenter, prob_fn, x, target, seed),
                "shap": shap_run(x, target, seed)}
        maps["random"] = rng.random(IMG_SIZE)

        stab = {}
        if COMPUTE_STABILITY:
            xf = x[:, ::-1].copy()
            flip = {"gradcam": gradcam(cam_model, xf, target),
                    "lime": lime_map(lime_exp, segmenter, prob_fn, xf, target, seed + 100000),
                    "shap": shap_run(xf, target, seed + 100000)}
            stab = {m: pearson(maps[m], flip[m][:, ::-1]) for m in METHODS}

        # deletion / insertion for all four maps in one batch
        mean_color = x.reshape(-1, 3).mean(0)
        blurred = np.stack([gaussian_filter(x[..., c], INSERTION_BLUR_SIGMA) for c in range(3)], -1)
        order_m = METHODS + ["random"]
        batch = np.concatenate([del_ins_batch(x, maps[m], mean_color, blurred, rng) for m in order_m])
        probs = prob_fn(batch)
        probs = probs if target == 1 else 1 - probs
        L = len(STEPS)
        p_t = p1 if target == 1 else 1 - p1

        met_rows, curve_rows = [], []
        for j, m in enumerate(order_m):
            dc = probs[j * 2 * L: j * 2 * L + L]; ic = probs[j * 2 * L + L: (j + 1) * 2 * L]
            row = {"model": name, "id": r.id, "label": label, "target": target, "p_malignant": p1,
                   "p_target": p_t, "correct": int((p1 >= 0.5) == label), "method": m,
                   "deletion_auc": auc01(dc), "insertion_auc": auc01(ic),
                   "deletion_auc_norm": auc01(dc / p_t) if p_t > 0 else np.nan,
                   "feature_contribution": float(dc[0] - dc[CONTRIB_STEP])}
            if m != "random":
                row.update(map_metrics(maps[m]))
                row["stability_pearson"] = stab.get(m, np.nan)
            met_rows.append(row)
            curve_rows.append({"model": name, "id": r.id, "method": m,
                               **{f"del_{i}": v for i, v in enumerate(dc)},
                               **{f"ins_{i}": v for i, v in enumerate(ic)}})
        if SAVE_MAPS:
            os.makedirs(MAP_DIR, exist_ok=True)
            np.savez_compressed(os.path.join(MAP_DIR, f"{name}_{r.id}.npz"),
                                **{m: maps[m].astype(np.float16) for m in METHODS})
        append_rows(met_rows, MET_FILE); append_rows(curve_rows, CURVE_FILE)
        log(f"  [{name}] {k + 1}/{len(sample)} id={r.id} label={label} p={p1:.3f} "
            f"del(gc/lime/shap/rand)={[round(x_['deletion_auc'], 3) for x_ in met_rows]} {time.time() - t0:.1f}s")
    if saved_prob is not None:
        log(f"  max |p - saved y_prob| over processed patches = {max_dev:.2e} (should be < 1e-3)")
    tf.keras.backend.clear_session()


def make_plots(df, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"gradcam": "tab:red", "lime": "tab:green", "shap": "tab:blue", "random": "grey"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
    for c, model in enumerate(["native", "sr4x"]):
        for r_, kind in enumerate(["del", "ins"]):
            ax = axes[r_, c]
            for m in METHODS + ["random"]:
                sub = curves[(curves.model == model) & (curves.method == m)]
                if len(sub) == 0:
                    continue
                mean = sub[[f"{kind}_{i}" for i in range(len(STEPS))]].mean().values
                ax.plot(STEPS * 100, mean, label=m, color=colors[m], ls="--" if m == "random" else "-")
            ax.set_title(f"{'Deletion' if kind == 'del' else 'Insertion'}: {'native' if model == 'native' else '4x UltraSharp'}",
                         fontsize=10)
            ax.set_xlabel("% pixels removed" if kind == "del" else "% pixels inserted")
            ax.set_ylabel("P(target class)")
            ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "deletion_insertion_curves.png"), dpi=300); plt.close(fig)

    show = [("deletion_auc", "Deletion AUC (lower better)", False), ("insertion_auc", "Insertion AUC (higher better)", False),
            ("roi_energy", "ROI energy, malignant (higher better)", True),
            ("stability_pearson", "Flip stability r (higher better)", False)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (met, title, mal) in zip(axes, show):
        data, labels = [], []
        for m in METHODS:
            for model in ["native", "sr4x"]:
                sub = df[(df.method == m) & (df.model == model)]
                if mal:
                    sub = sub[sub.label == 1]
                data.append(sub[met].dropna().values); labels.append(f"{m}\n{'nat' if model == 'native' else '4x'}")
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(title, fontsize=9); ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "xai_metrics_boxplots.png"), dpi=300); plt.close(fig)


def write_summary(df, st, bm):
    lines = [f"{ARCH_NAME} XAI evaluation: {df.id.nunique()} hold-out patches "
             f"({(df.drop_duplicates('id').label == 1).sum()} malignant), same patches for native and 4x UltraSharp.",
             f"Explanations target: {TARGET} class. ROI = central 32x32 px of the 96x96 patch (random-map ROI energy ~ "
             f"{(ROI.stop - ROI.start) ** 2 / (IMG_SIZE[0] * IMG_SIZE[1]):.3f}).", ""]
    key = ["deletion_auc", "insertion_auc", "roi_energy", "pointing_hit", "stability_pearson"]
    for m in METHODS + ["random"]:
        lines.append(f"--- {m}")
        for _, r in st[(st.method == m) & (st.metric.isin(key))].iterrows():
            lines.append(f"  {r.metric:18s} native {r.native_mean:.3f}±{r.native_sd:.3f} | 4x {r.sr4x_mean:.3f}±{r.sr4x_sd:.3f} | "
                         f"diff {r.mean_diff_4x_minus_native:+.3f} [{r.diff_CI95_low:+.3f}, {r.diff_CI95_high:+.3f}] | "
                         f"p={r.p:.3g}, Holm p={r.p_holm:.3g} ({r['significant_holm_0.05']}) favours {r.favours or '-'}")
    if len(bm):
        lines += ["", "Between methods (pairwise Wilcoxon, Holm within model x metric):"]
        for _, r in bm[bm.metric.isin(["deletion_auc", "roi_energy"])].iterrows():
            lines.append(f"  {r.model:6s} {r.metric:13s} {r.method_A} {r.mean_A:.3f} vs {r.method_B} {r.mean_B:.3f}: "
                         f"Holm p={r.p_holm:.3g}  (Friedman p={r.friedman_p:.3g})")
    txt = "\n".join(lines)
    open(os.path.join(OUT_DIR, "summary.txt"), "w").write(txt + "\n")
    log("\n" + txt)


PAPER_ROWS = [("mean_activation", "Mean Activation", False), ("sd_activation", "Standard Deviation Activation", False),
              ("pct_strong", "Percentage of Strong Activations", True), ("mean_activation_roi", "Mean Activation in ROI", False),
              ("feature_contribution", "Mean Feature Contribution Score", False),
              ("deletion_auc", "Deletion AUC (lower = more faithful)", False),
              ("insertion_auc", "Insertion AUC (higher = more faithful)", False),
              ("roi_energy", "ROI energy fraction (malignant)", False),
              ("pointing_hit", "Pointing-game hit rate (malignant)", False),
              ("stability_pearson", "Flip stability (Pearson r)", False)]
NAMES = {"gradcam": "Grad-CAM", "lime": "LIME", "shap": "SHAP"}


def paper_table(df, st):
    """Before/After table in the layout of the paper (mean ± SD and Holm-corrected p per method)."""
    fmt_p = lambda p: "< 0.001" if p < 1e-3 else f"{p:.3f}"
    full, means = [], []
    for met, label, pct in PAPER_ROWS:
        rf, rm = {"Metrics": label}, {"Metrics": label}
        for m in METHODS:
            for model, col in [("native", "Before"), ("sr4x", "After")]:
                sub = df[(df.method == m) & (df.model == model)]
                if met in MALIGNANT_ONLY:
                    sub = sub[sub.label == 1]
                v = sub[met].dropna()
                f = (lambda x: f"{x:.2f}%") if pct else (lambda x: f"{x:.4f}")
                rf[f"{NAMES[m]} {col}"] = f"{f(v.mean())} ± {f(v.std())}"
                rm[f"{NAMES[m]} {col}"] = f(v.mean())
            p = st[(st.method == m) & (st.metric == met)].p_holm.iloc[0]
            rf[f"{NAMES[m]} p (Holm)"] = rm[f"{NAMES[m]} p (Holm)"] = fmt_p(p)
        full.append(rf); means.append(rm)
    full, means = pd.DataFrame(full), pd.DataFrame(means)
    full.to_csv(os.path.join(OUT_DIR, f"table_paper_style_{ARCH_NAME}.csv"), index=False)
    means.to_csv(os.path.join(OUT_DIR, f"table_paper_style_{ARCH_NAME}_means_only.csv"), index=False)


def analyse():
    df = pd.read_csv(MET_FILE).drop_duplicates(["model", "id", "method"], keep="last")
    curves = pd.read_csv(CURVE_FILE).drop_duplicates(["model", "id", "method"], keep="last")
    st = native_vs_sr(df); st.to_csv(os.path.join(OUT_DIR, "stats_native_vs_4x.csv"), index=False)
    bm = between_methods(df); bm.to_csv(os.path.join(OUT_DIR, "stats_between_methods.csv"), index=False)
    # Table 5/6-style table (mean ± SD per model, per method)
    tab = []
    for m in METHODS:
        for met in DESCRIPTIVE + list(HIGHER_BETTER):
            row = {"method": m, "metric": met}
            for model in ["native", "sr4x"]:
                sub = df[(df.method == m) & (df.model == model)]
                if met in MALIGNANT_ONLY:
                    sub = sub[sub.label == 1]
                v = sub[met].dropna()
                row[model] = f"{v.mean():.4f} ± {v.std():.4f}" if len(v) else ""
            tab.append(row)
    pd.DataFrame(tab).to_csv(os.path.join(OUT_DIR, "table_mean_sd.csv"), index=False)
    paper_table(df, st)
    make_plots(df, curves)
    write_summary(df, st, bm)
    log(f"\nSaved in {OUT_DIR}: per_patch_metrics.csv, per_patch_curves.csv, stats_native_vs_4x.csv, "
        f"stats_between_methods.csv, table_mean_sd.csv, summary.txt, deletion_insertion_curves.png, xai_metrics_boxplots.png"
        + (", maps/*.npz" if SAVE_MAPS else ""))


def run_arch(key, stats_only):
    configure(key)
    os.makedirs(OUT_DIR, exist_ok=True)
    log(f"\n===== {ARCH_NAME} -> {OUT_DIR} =====")
    if stats_only:
        analyse(); return
    sample, bg_ids = sample_patches()
    sample.to_csv(os.path.join(OUT_DIR, "sample_patches.csv"), index=False)
    pd.DataFrame({"id": bg_ids}).to_csv(os.path.join(OUT_DIR, "shap_background_ids.csv"), index=False)
    json.dump({k: (str(v) if isinstance(v, slice) else v) for k, v in globals().items()
               if k.isupper() and isinstance(v, (int, float, str, dict, list, tuple, slice))},
              open(os.path.join(OUT_DIR, "config.json"), "w"), indent=2, default=str)
    log(f"Patches: {len(sample)} ({(sample.label == 1).sum()} malignant / {(sample.label == 0).sum()} benign); ROI rows/cols {ROI.start}..{ROI.stop - 1}")
    for name in MODELS:
        run_model(name, sample, bg_ids)
    analyse()


def main():
    args = sys.argv[1:]
    stats_only = "--stats-only" in args
    keys = [a for a in args if a in ARCHS] or list(ARCHS)
    if not stats_only:
        tf_setup()
    for key in keys:
        run_arch(key, stats_only)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
