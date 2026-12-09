#!/usr/bin/env python3
"""
Upscaling fidelity: 4x-UltraSharp vs Real-ESRGAN vs SwinIR, on the same 200 patches.

Runs on the SAME machine / GPU that generated your UltraSharp images.  No
training.  ~15 minutes for 200 patches x 3 models.

    pip install basicsr timm scikit-image opencv-python-headless
    sed -i 's/functional_tensor/functional/' \
        $(python -c "import basicsr,os;print(os.path.dirname(basicsr.__file__))")/data/degradations.py
    git clone https://github.com/JingyunLiang/SwinIR.git
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
    wget https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth
    python sr_fidelity_3models.py

WHAT IT MEASURES  (identical definitions to pixel_loss_v3.py, so the numbers are
directly comparable to the table already in the manuscript)

  For every patch, for every arm:
      96x96 original  --arm-->  384x384  --bilinear-->  NET  --bilinear-->  96x96
  then PSNR / MAE / SSIM / CIEDE2000 of that round-trip against the true 96x96.

  Arms:
      bicubic          96 --cv2 bicubic--> 384       (no AI, the control)
      4x-UltraSharp    96 --RRDBNet-->     384
      Real-ESRGAN x4   96 --RRDBNet-->     384
      SwinIR-M x4      96 --SwinIR-->      384

  Scopes:
      all   whole patch
      roi   the central 32x32 that carries the label
      per   everything outside it   (mask-averaged, never zeroed)

  Plus, at 384 directly:  each SR model against bicubic 384  (how much the AI changed)

  Plus paired Wilcoxon, UltraSharp vs each competitor, same patches, so the
  claim "UltraSharp loses no more fidelity than the heavier models" is testable.

GUARDS  (STRICT = True refuses to produce a table that LOOKS complete but is not)
  * stops if TensorFlow is absent -- cv2 bilinear is not tf.image.resize, and
    silently swapping them would break comparability with the published numbers
  * stops if any competitor's weights are missing, instead of quietly
    dropping that arm from the comparison
  * stops on duplicate patch ids, which would corrupt the paired tests
  * checks the SAVED UltraSharp images are plausible before trusting them:
    broken-era output scored 2-7 dB against the original, corrected ~23 dB
  * bicubic is clipped to [0,1]; INTER_CUBIC overshoots at edges and
    rgb2lab / CIEDE2000 are undefined outside that range
"""

import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity as ssim_fn

# ---------------------------------------------------------------------------
# PATHS -- edit these
# ---------------------------------------------------------------------------
BASE = "/path/to/project"          # same machine that ran ultrasharp3.py

WEIGHTS = {
    "4x-UltraSharp":  f"{BASE}/weights/4x-UltraSharp.pth",      # only if not using saved
    "Real-ESRGAN x4": f"{BASE}/weights/RealESRGAN_x4plus.pth",
    "SwinIR-M x4":    f"{BASE}/weights/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
}
SWINIR_REPO = f"{BASE}/SwinIR"                     # the cloned repo, for network_swinir.py

# NOTE on the folder names -- these are the same two pixel_loss_v3.py pairs, and
# the mismatch is only apparent.  The Kaggle dataset's own `test` folder was never
# used; all 220,025 images live in `train`, and the train/val/test split is defined
# by CSV.  So `train` holds every original, and `test_full_output` holds the
# UltraSharp versions of the CSV-defined TEST split.  Pairing is by id, and
# verify_saved() below proves the pairing rather than assuming it.
ORIG_DIR  = f"{BASE}/data/pcam_raw/train"                  # every original 96x96 .tif
SR_DIR    = f"{BASE}/data/pcam_raw/test_full_output"       # what ultrasharp3.py wrote
SELECTION = f"{BASE}/pixel_loss_v3_resnet50/selection.csv"          # the 200-row one
OUT       = "sr_fidelity_3models"

# STRICT stops the run rather than quietly producing a partial table.
# Set False only if you deliberately want a 2-arm comparison or have no TF.
STRICT = True

# How to get the UltraSharp arm:
#   True  -> read the 384x384 images from SR_DIR.  No network, no preprocessing to
#            match, and the arm is then EXACTLY the pipeline the manuscript used.
#            Real-ESRGAN and SwinIR are still generated here with reference
#            inference from their own repos.  This is the safe default.
#   False -> generate UltraSharp here too, and self-check it against SR_DIR.
#            Only worth it if you want all three arms under one inference path.
USE_SAVED_ULTRASHARP = True

NET_SIZE  = 224     # 224 for ResNet50/VGG16, 299 for InceptionV3
# --- filter sweep: can smoothing the SR output undo the damage? ------------
# Reviewer E5 asked for a Gaussian filter; the manuscript used an ideal (soft
# Butterworth) low-pass.  Both are run here, on the same patches, so the answer
# does not depend on which filter family you pick.
RUN_FILTERS   = True
GAUSS_SIGMAS  = [0.5, 0.8, 1.1, 1.5, 2.0, 3.0]   # pixels, applied at 384
LOWPASS_CUTS  = [128, 96, 64, 48, 40, 32]        # cycles/image, = spectral_fidelity.py
LOWPASS_SOFT  = 6.0                              # = spectral_fidelity.py
SRC_SIZE  = 96
SR_SIZE   = 384
ROI_FRAC  = (32 / 96, 64 / 96)
N_CHECK   = 20      # patches used for the UltraSharp-vs-saved self-check


# ---------------------------------------------------------------------------
# image I/O and resizing -- copied verbatim from pixel_loss_v3.py
# ---------------------------------------------------------------------------
try:
    import tensorflow as tf
    _TF = True
except Exception:
    _TF = False


def resize(img, size, method="bilinear"):
    """float32 HxWx3 in [0,1] -> size x size x 3.  tf.image.resize is bilinear
    with antialias=False by default, in BOTH directions -- same as training."""
    if _TF:
        return tf.image.resize(img, (size, size), method=method).numpy().astype(np.float32)
    flag = {"bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}[method]
    return cv2.resize(img, (size, size), interpolation=flag).astype(np.float32)


def load01(path):
    a = np.asarray(Image.open(path))
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    elif a.shape[-1] > 3:
        a = a[..., :3]
    scale = {np.dtype("uint8"): 255.0, np.dtype("uint16"): 65535.0}.get(a.dtype, 1.0)
    return a.astype(np.float32) / scale


def find_image(folder, pid):
    for e in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
        p = os.path.join(folder, pid + e)
        if os.path.exists(p):
            return p
    return None


def _psnr(mse):
    return 100.0 if mse <= 1e-12 else float(10 * np.log10(1.0 / mse))


def compare(a, b, scope="all"):
    """PSNR, mean absolute pixel difference (0-255), SSIM and CIEDE2000.
    Verbatim from pixel_loss_v3.py -- do not change, the manuscript uses it."""
    h = a.shape[0]
    lo, hi = int(round(ROI_FRAC[0] * h)), int(round(ROI_FRAC[1] * h))
    if scope == "roi":
        a, b = a[lo:hi, lo:hi], b[lo:hi, lo:hi]
        m = None
    elif scope == "per":
        m = np.ones(a.shape[:2], bool)
        m[lo:hi, lo:hi] = False
    else:
        m = None

    if m is None:
        d2 = ((a - b) ** 2).mean()
        mae = np.abs(a - b).mean()
        _, S = ssim_fn(a, b, channel_axis=-1, data_range=1.0, full=True)
        ssim = float(S.mean())
        de = float(deltaE_ciede2000(rgb2lab(a), rgb2lab(b)).mean())
    else:
        d2 = ((a - b) ** 2)[m].mean()
        mae = np.abs(a - b)[m].mean()
        _, S = ssim_fn(a, b, channel_axis=-1, data_range=1.0, full=True)
        ssim = float(S.mean(-1)[m].mean())
        de = float(deltaE_ciede2000(rgb2lab(a), rgb2lab(b))[m].mean())
    return dict(psnr=_psnr(float(d2)), mae=float(mae * 255.0), ssim=ssim, dE2000=de)


# ---------------------------------------------------------------------------
# filters -- lowpass_many is verbatim from spectral_fidelity.py
# ---------------------------------------------------------------------------
def radial(N):
    f = np.fft.fftfreq(N) * N
    return np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)


def lowpass_many(img, cuts, R, soft=LOWPASS_SOFT):
    """FFT once, then apply every mask -- cheaper than filtering one cut at a time."""
    Fc = [np.fft.fft2(img[..., c]) for c in range(3)]
    res = {}
    for cut in cuts:
        m = 1.0 / (1.0 + (R / cut) ** (2 * soft))
        res[cut] = np.clip(np.stack([np.real(np.fft.ifft2(Fc[c] * m))
                                     for c in range(3)], -1), 0, 1).astype(np.float32)
    return res


def sigma_to_cut(sigma, n=SR_SIZE):
    """Half-power cutoff of a Gaussian, in cycles/image, so the two filter
    families can be put on one axis.  |H(f)| = exp(-2 pi^2 sigma^2 f^2) = 1/2
    gives f = sqrt(ln2 / 2) / (pi sigma)  cycles/pixel."""
    return float(n * np.sqrt(np.log(2.0) / 2.0) / (np.pi * sigma))


def filtered_variants(sr384, R384):
    """{(family, setting, equivalent_cut): image}  including the unfiltered one."""
    out = {("none", 0.0, float("nan")): sr384}
    for s in GAUSS_SIGMAS:
        out[("gaussian", s, sigma_to_cut(s))] = np.clip(
            cv2.GaussianBlur(sr384, (0, 0), s), 0, 1).astype(np.float32)
    for cut, im in lowpass_many(sr384, LOWPASS_CUTS, R384).items():
        out[("lowpass", float(cut), float(cut))] = im
    return out


# ---------------------------------------------------------------------------
# the three networks -- same builders as sr_efficiency_benchmark.py
# ---------------------------------------------------------------------------
def quick(a, b, scope="all"):
    """PSNR and SSIM only -- same definitions as compare(), without CIEDE2000.
    The filter sweep is large and colour is not the question it asks."""
    if scope == "roi":
        h = a.shape[0]
        lo, hi = int(round(ROI_FRAC[0] * h)), int(round(ROI_FRAC[1] * h))
        a, b = a[lo:hi, lo:hi], b[lo:hi, lo:hi]
    _, S = ssim_fn(a, b, channel_axis=-1, data_range=1.0, full=True)
    return _psnr(float(((a - b) ** 2).mean())), float(S.mean())


def build_rrdb(path):
    """UltraSharp and Real-ESRGAN x4plus are the same RRDBNet: 23 blocks, 64 feat."""
    from basicsr.archs.rrdbnet_arch import RRDBNet
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                  num_grow_ch=32, scale=4)
    sd = torch.load(path, map_location="cpu")
    for k in ("params_ema", "params", "state_dict"):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    missing, unexpected = net.load_state_dict(sd, strict=False)
    print("    %d tensors loaded, %d missing, %d unexpected"
          % (len(sd), len(missing), len(unexpected)))
    if missing or unexpected:
        raise SystemExit("    STOP: state_dict mismatch -- wrong architecture for %s" % path)
    return net


def build_swinir(path):
    sys.path.insert(0, SWINIR_REPO)
    from models.network_swinir import SwinIR
    net = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.,
                 depths=[6] * 6, embed_dim=180, num_heads=[6] * 6, mlp_ratio=2,
                 upsampler="pixelshuffle", resi_connection="1conv")
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("params", sd) if isinstance(sd, dict) else sd
    net.load_state_dict(sd, strict=True)
    print("    loaded")
    return net


BUILDERS = {"4x-UltraSharp": build_rrdb,
            "Real-ESRGAN x4": build_rrdb,
            "SwinIR-M x4": build_swinir}


@torch.no_grad()
def upscale(net, img01, device):
    """HxWx3 float32 [0,1] RGB -> 4H x 4W x 3 float32 [0,1] RGB.
    Plain 0-1 RGB tensor, no mean subtraction: that is what basicsr's RRDBNet
    inference does, and SwinIR classical-SR carries a zero mean with img_range=1."""
    x = torch.from_numpy(img01.transpose(2, 0, 1))[None].to(device)
    y = net(x)[0].clamp_(0, 1).cpu().numpy().transpose(1, 2, 0)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
def read_selection(path):
    df = pd.read_csv(path, dtype={"id": str})
    if "id" not in df.columns:
        raise SystemExit("STOP: %s has no 'id' column (columns: %s)"
                         % (path, list(df.columns)))
    # pixel_loss_v3's selection.csv calls the label y_true; the XAI sample calls
    # it label.  Accept either, so both files work without editing.
    if "label" not in df.columns and "y_true" in df.columns:
        df = df.rename(columns={"y_true": "label"})
    ids = df["id"].astype(str).tolist()
    dup = pd.Series(ids)[pd.Series(ids).duplicated()].unique()
    if len(dup):
        msg = ("%d duplicate id(s) in %s (first: %s).  Duplicates misalign the "
               "paired Wilcoxon and double-count patches."
               % (len(dup), path, dup[0]))
        if STRICT:
            raise SystemExit("STOP: " + msg)
        print("  WARNING: " + msg + "  Dropping duplicates.")
        keep = ~pd.Series(ids).duplicated()
        df, ids = df[keep.values], pd.Series(ids)[keep].tolist()
    lab = df["label"].tolist() if "label" in df.columns else [None] * len(ids)
    print("  %d patch ids from %s" % (len(ids), path))
    if "label" in df.columns:
        print("  labels: %s" % df["label"].value_counts().to_dict())
    return ids, lab


def verify_saved(ids):
    """The saved images ARE the ground truth of what the models were trained on,
    so there is no second source to diff against.  What CAN be checked is that
    they are plausible, which is exactly what the broken era failed:

        broken era (random weights)   2-7 dB  against the true 96x96
        corrected UltraSharp         ~23 dB
        plain bicubic                ~43 dB   <- folder is not actually SR

    Runs on %d patches before the main loop, so a bad folder costs seconds.
    """
    sizes, small, orig = set(), [], []
    for pid in ids[:N_CHECK]:
        ps = find_image(SR_DIR, pid)
        if not ps:
            continue
        s = load01(ps)
        sizes.add(s.shape[0])
        o = load01(find_image(ORIG_DIR, pid))
        if o.shape[0] != SRC_SIZE:
            o = resize(o, SRC_SIZE)
        small.append(resize(s, SRC_SIZE))
        orig.append(o)
    if len(small) < 2:
        raise SystemExit("STOP: could not read enough saved UltraSharp images from %s"
                         % SR_DIR)
    n = len(small)
    if sizes != {SR_SIZE}:
        print("  NOTE: saved images are %s, not %d -- they will be resized."
              % (sorted(sizes), SR_SIZE))

    # (a) PAIRING.  Each saved image against its OWN original, and against a
    # neighbour's.  This is threshold-free: whatever the absolute dB, a correct
    # pairing must beat a deliberately wrong one on every single patch.  The
    # broken era failed exactly here -- a different random net per folder meant
    # id X in SR_DIR did not correspond to id X in ORIG_DIR.
    self_db = [_psnr(float(((small[i] - orig[i]) ** 2).mean())) for i in range(n)]
    cross_db = [_psnr(float(((small[i] - orig[(i + 1) % n]) ** 2).mean())) for i in range(n)]
    wrong = [i for i in range(n) if self_db[i] <= cross_db[i]]
    ms, mc = float(np.mean(self_db)), float(np.mean(cross_db))
    print("  pairing: own original %.2f dB  vs  a different original %.2f dB"
          "  (margin %+.2f dB)" % (ms, mc, ms - mc))
    if wrong:
        raise SystemExit(
            "STOP: %d of %d saved images match a DIFFERENT original at least as well "
            "as their own.\n"
            "  id X in %s does not correspond to id X in %s.\n"
            "  This is the broken-era failure mode.  Do not measure anything until "
            "the folders are re-paired." % (len(wrong), n, SR_DIR, ORIG_DIR))
    if ms - mc < 3.0:
        print("  WARNING: margin is only %+.2f dB.  Correct pairs should stand well "
              "clear of unrelated patches; inspect a few by eye." % (ms - mc))
    else:
        print("  OK -- every saved image matches its own original best.")

    # (b) PLAUSIBILITY.  Absolute level, as a second and weaker signal.
    print("  level  : %.2f dB against the true 96x96" % ms)
    if ms < 15:
        raise SystemExit(
            "STOP: %.2f dB is in the range the BROKEN-ERA images scored (2-7 dB) and "
            "far below corrected UltraSharp (~23 dB).\n"
            "  This folder looks like output from randomly-initialised weights.\n"
            "  Regenerate with ultrasharp3.py before measuring anything." % ms)
    if ms > 40:
        print("  WARNING: %.2f dB is close to plain bicubic (~43 dB).  Check that %s "
              "really holds SR output and not an interpolated copy." % (ms, SR_DIR))
    else:
        print("  OK -- consistent with corrected UltraSharp (~23 dB on this route).")
    return {"self_dB": ms, "cross_dB": mc, "margin_dB": ms - mc, "n": n}


def selfcheck(net, ids, device):
    """Fresh UltraSharp output vs the saved dataset.  >50 dB or the arm is void."""
    if not SR_DIR or not os.path.isdir(SR_DIR):
        print("  SR_DIR not set -- SKIPPED.  UltraSharp numbers are unverified "
              "against the images you actually trained on.")
        return None
    vals = []
    for pid in ids[:N_CHECK]:
        po, ps = find_image(ORIG_DIR, pid), find_image(SR_DIR, pid)
        if not po or not ps:
            continue
        saved = load01(ps)
        fresh = upscale(net, load01(po), device)
        if saved.shape != fresh.shape:
            print("  saved is %s, fresh is %s -- resizing saved to compare"
                  % (saved.shape, fresh.shape))
            saved = resize(saved, fresh.shape[0])
        vals.append(_psnr(float(((saved - fresh) ** 2).mean())))
    if not vals:
        print("  no overlapping files -- SKIPPED")
        return None
    m = float(np.mean(vals))
    print("  fresh vs saved UltraSharp: %.2f dB over %d patches" % (m, len(vals)))
    if m < 50:
        print("  *** FAIL: the inference here does NOT reproduce your saved images.")
        print("  *** Every 4x-UltraSharp row below describes a different pipeline.")
        print("  *** Fix the preprocessing to match 4xUltrasharp.ipynb before using them.")
    else:
        print("  OK -- this reproduces the images the models were trained and tested on.")
    return m


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch %s | device %s" % (torch.__version__, device))
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    if not _TF:
        msg = ("TensorFlow is not importable, so resize() would fall back to "
               "cv2.INTER_LINEAR.  That is NOT tf.image.resize bilinear, and the "
               "384->%d downsample is where the difference shows.  Numbers produced "
               "that way are not comparable to the published 24.23 dB / 0.8770."
               % NET_SIZE)
        if STRICT:
            raise SystemExit("STOP: " + msg + "\n  Install TF, or set STRICT = False "
                             "and report the resize backend in the paper.")
        print("  WARNING: " + msg + "\n")
    print("tensorflow resize:", _TF, "| net %d | sr %d\n" % (NET_SIZE, SR_SIZE))
    os.makedirs(OUT, exist_ok=True)

    ids, labels = read_selection(SELECTION)
    missing = [p for p in ids if not find_image(ORIG_DIR, p)]
    if missing:
        raise SystemExit("STOP: %d of %d ids not in %s (first: %s)"
                         % (len(missing), len(ids), ORIG_DIR, missing[0]))

    use_saved, saved_check = USE_SAVED_ULTRASHARP, None
    if use_saved:
        if not SR_DIR or not os.path.isdir(SR_DIR):
            raise SystemExit("STOP: USE_SAVED_ULTRASHARP is True but SR_DIR is not a "
                             "folder -> %r.  Point it at what ultrasharp3.py wrote, "
                             "or set USE_SAVED_ULTRASHARP = False." % (SR_DIR,))
        gone = [p for p in ids if not find_image(SR_DIR, p)]
        if gone:
            raise SystemExit("STOP: %d of %d selected ids have no saved UltraSharp "
                             "image in %s (first: %s).  Those patches were probably "
                             "in the other split -- use a selection.csv drawn from "
                             "the same folder." % (len(gone), len(ids), SR_DIR, gone[0]))
        print("UltraSharp arm = the saved images in %s (ultrasharp3.py output)" % SR_DIR)
        saved_check = verify_saved(ids)
        print()

    nets = {}
    for name, path in WEIGHTS.items():
        if name == "4x-UltraSharp" and use_saved:
            continue
        print("--- %s" % name)
        if not os.path.exists(path):
            if STRICT:
                raise SystemExit(
                    "STOP: weights not found -> %s\n"
                    "  Dropping this arm would leave a table that looks complete but "
                    "silently compares fewer models.\n"
                    "  Fix the path, or set STRICT = False to run without it." % path)
            print("    SKIPPED: not found -> %s\n" % path)
            continue
        try:
            nets[name] = BUILDERS[name](path).to(device).eval().float()
        except SystemExit:
            raise
        except Exception as e:
            if STRICT:
                raise SystemExit("STOP: %s failed to load: %r\n"
                                 "  Set STRICT = False to skip it instead." % (name, e))
            print("    SKIPPED: %r\n" % (e,))
    if not nets and not use_saved:
        raise SystemExit("STOP: no SR weights loaded.")
    print()

    if "4x-UltraSharp" in nets:
        print("SELF-CHECK")
        check = selfcheck(nets["4x-UltraSharp"], ids, device)
        print()
    else:
        check = None

    # -----------------------------------------------------------------------
    rows, frows = [], []
    R384 = radial(SR_SIZE)
    for i, (pid, lab) in enumerate(zip(ids, labels), 1):
        if i % 25 == 0 or i == 1:
            print("  patch %3d / %d" % (i, len(ids)))
        orig = load01(find_image(ORIG_DIR, pid))
        if orig.shape[0] != SRC_SIZE:
            orig = resize(orig, SRC_SIZE)

        # INTER_CUBIC overshoots at sharp edges; rgb2lab/CIEDE2000 are undefined
        # outside [0,1], and the SR arms are already clamped, so clip to match.
        big = {"bicubic": np.clip(resize(orig, SR_SIZE, "bicubic"), 0, 1).astype(np.float32)}
        if use_saved:
            s = load01(find_image(SR_DIR, pid))
            if s.shape[0] != SR_SIZE:
                s = resize(s, SR_SIZE)
            big["4x-UltraSharp"] = s
        for name, net in nets.items():
            big[name] = upscale(net, orig, device)

        for arm, sr384 in big.items():
            net224 = resize(sr384, NET_SIZE)          # what the CNN would see
            back96 = resize(net224, SRC_SIZE)         # round-trip back to truth
            r = {"id": pid, "label": lab, "arm": arm}
            for s in ("all", "roi", "per"):
                for k, v in compare(back96, orig, s).items():
                    r["%s_%s" % (k, s)] = v
            # how much the AI changed the 384 image, against the no-AI control
            if arm != "bicubic":
                for k, v in compare(sr384, big["bicubic"], "all").items():
                    r["vsbic384_%s" % k] = v
            rows.append(r)

            if not RUN_FILTERS:
                continue
            # Does smoothing the 384 output undo the damage?  Two routes:
            #   direct = filter -> 96            (matches section D of the paper)
            #   net    = filter -> NET -> 96     (what the classifier would see)
            for (fam, setting, eqcut), fim in filtered_variants(sr384, R384).items():
                for route, mid in (("direct", None), ("net", NET_SIZE)):
                    b96 = resize(fim, SRC_SIZE) if mid is None \
                        else resize(resize(fim, mid), SRC_SIZE)
                    pa, sa = quick(b96, orig, "all")
                    pr, sr_ = quick(b96, orig, "roi")
                    frows.append({"id": pid, "label": lab, "arm": arm, "route": route,
                                  "family": fam, "setting": setting, "eq_cut": eqcut,
                                  "psnr_all": pa, "ssim_all": sa,
                                  "psnr_roi": pr, "ssim_roi": sr_})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "per_patch.csv"), index=False)
    print("\n  written %s/per_patch.csv  (%d rows)\n" % (OUT, len(df)))

    # -----------------------------------------------------------------------
    arms = [a for a in ["bicubic", "4x-UltraSharp", "Real-ESRGAN x4", "SwinIR-M x4"]
            if a in set(df.arm)]
    print("=" * 92)
    print("ROUND-TRIP FIDELITY vs the true 96x96  (mean +/- sd over %d patches)" % len(ids))
    print("higher PSNR/SSIM is better, lower MAE/dE2000 is better\n")
    for scope in ("all", "roi", "per"):
        print("  scope = %s%s" % (scope, "   <- the 32x32 that carries the label"
                                  if scope == "roi" else ""))
        print("  %-16s %16s %16s %14s %12s" % ("arm", "PSNR dB", "SSIM", "MAE/255", "dE2000"))
        for a in arms:
            g = df[df.arm == a]
            print("  %-16s %8.2f +/-%5.2f %8.4f +/-%5.4f %7.2f +/-%4.2f %6.2f +/-%4.2f"
                  % (a,
                     g["psnr_%s" % scope].mean(), g["psnr_%s" % scope].std(),
                     g["ssim_%s" % scope].mean(), g["ssim_%s" % scope].std(),
                     g["mae_%s" % scope].mean(), g["mae_%s" % scope].std(),
                     g["dE2000_%s" % scope].mean(), g["dE2000_%s" % scope].std()))
        print()

    print("=" * 92)
    print("HOW FAR EACH MODEL MOVED THE 384x384 IMAGE AWAY FROM BICUBIC")
    print("  (low PSNR here = the AI changed a lot; it is not an error measure)")
    print("  %-16s %10s %10s" % ("arm", "PSNR dB", "SSIM"))
    for a in arms:
        if a == "bicubic":
            continue
        g = df[df.arm == a]
        print("  %-16s %10.2f %10.4f" % (a, g["vsbic384_psnr"].mean(), g["vsbic384_ssim"].mean()))

    # -----------------------------------------------------------------------
    fdf, best = None, {}
    if frows:
        fdf = pd.DataFrame(frows)
        fdf.to_csv(os.path.join(OUT, "filter_sweep.csv"), index=False)
        print("\n  written %s/filter_sweep.csv  (%d rows)" % (OUT, len(fdf)))

        print("\n" + "=" * 92)
        print("CAN SMOOTHING THE SR OUTPUT UNDO THE DAMAGE?")
        print("  Gaussian (reviewer E5) and soft Butterworth low-pass (soft=%.1f),"
              % LOWPASS_SOFT)
        print("  same %d patches, both applied to the 384x384 before downsampling." % len(ids))
        print("  A Gaussian of sigma s has its half-power point at %.1f/s cycles/image,"
              % sigma_to_cut(1.0))
        print("  so s=1.1 is about the 64-cycle cut -- the two families are comparable.")
        for route, what in (("direct", "filter -> 96"),
                            ("net", "filter -> %d -> 96" % NET_SIZE)):
            rsub = fdf[fdf.route == route]
            ctrl = rsub[(rsub.arm == "bicubic") & (rsub.family == "none")]["psnr_all"].mean()
            print("\n  route = %-8s (%s)   no-AI control = %.2f dB" % (route, what, ctrl))
            for a in arms:
                if a == "bicubic":
                    continue
                g = rsub[rsub.arm == a]
                un = g[g.family == "none"]["psnr_all"].mean()
                deficit = ctrl - un
                print("    %s   unfiltered %.2f dB   deficit %.2f dB" % (a, un, deficit))
                print("      %-20s %9s %9s %12s" % ("filter", "PSNR dB", "SSIM", "recovered"))
                agg = (g[g.family != "none"]
                       .groupby(["family", "setting", "eq_cut"], as_index=False)
                       [["psnr_all", "ssim_all"]].mean()
                       .sort_values("psnr_all", ascending=False))
                top = agg.iloc[0]
                for _, q in agg.sort_values(["family", "setting"]).iterrows():
                    lab_ = ("gaussian sigma=%.1f" % q.setting if q.family == "gaussian"
                            else "lowpass  <=%3d cyc" % int(q.setting))
                    gain = q.psnr_all - un
                    pct = ("%3.0f%%" % (100.0 * gain / deficit)) if deficit > 1e-6 else "  --"
                    print("      %-20s %9.2f %9.4f %+8.2f dB (%s)%s"
                          % (lab_, q.psnr_all, q.ssim_all, gain, pct,
                             "  <- best" if q.psnr_all == top.psnr_all else ""))
                bl = ("gaussian sigma=%.1f" % top.setting if top.family == "gaussian"
                      else "lowpass <=%d cyc" % int(top.setting))
                best["%s|%s" % (a, route)] = {
                    "unfiltered_psnr": float(un), "control_psnr": float(ctrl),
                    "deficit_dB": float(deficit), "best_filter": bl,
                    "best_psnr": float(top.psnr_all), "best_ssim": float(top.ssim_all),
                    "recovered_dB": float(top.psnr_all - un),
                    "recovered_pct": float(100.0 * (top.psnr_all - un) / deficit)
                    if deficit > 1e-6 else None}
                # the sentence the reviewer response needs
                gb = agg[agg.family == "gaussian"].iloc[0]
                lb = agg[agg.family == "lowpass"].iloc[0]
                print("      best Gaussian %+.2f dB  vs  best low-pass %+.2f dB  "
                      "-> difference %+.2f dB"
                      % (gb.psnr_all - un, lb.psnr_all - un, gb.psnr_all - lb.psnr_all))

    tests = {}
    try:
        from scipy.stats import wilcoxon
        print("\n" + "=" * 92)
        print("PAIRED WILCOXON, same %d patches, 4x-UltraSharp vs each competitor" % len(ids))
        print("  positive difference = UltraSharp is better on that metric\n")
        base = df[df.arm == "4x-UltraSharp"].set_index("id")
        for a in arms:
            if a in ("bicubic", "4x-UltraSharp") or "4x-UltraSharp" not in arms:
                continue
            other = df[df.arm == a].set_index("id")
            common = base.index.intersection(other.index)
            for metric in ("psnr_all", "ssim_all", "psnr_roi", "ssim_roi"):
                d = (base.loc[common, metric] - other.loc[common, metric]).to_numpy()
                try:
                    st, p = wilcoxon(d)
                except ValueError:
                    st, p = float("nan"), 1.0
                tests["%s|%s" % (a, metric)] = {"mean_diff": float(d.mean()),
                                                "p": float(p), "n": int(len(d))}
                print("  UltraSharp - %-16s %-10s  diff %+9.4f   p = %.3g"
                      % (a, metric, d.mean(), p))
    except ImportError:
        print("\n  scipy not available -- paired tests skipped")

    def summary(scope):
        return {a: {k: float(df[df.arm == a]["%s_%s" % (k, scope)].mean())
                    for k in ("psnr", "mae", "ssim", "dE2000")} for a in arms}

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"n_patches": len(ids), "selection": SELECTION,
                   "net_size": NET_SIZE, "sr_size": SR_SIZE,
                   "tf_resize": _TF, "device": device,
                   "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                   "strict": STRICT,
                   "ultrasharp_from_saved": use_saved,
                   "saved_vs_true96_dB": saved_check,
                   "ultrasharp_reproduces_saved_dB": check,
                   "roundtrip": {s: summary(s) for s in ("all", "roi", "per")},
                   "vs_bicubic_384": {a: {"psnr": float(df[df.arm == a]["vsbic384_psnr"].mean()),
                                          "ssim": float(df[df.arm == a]["vsbic384_ssim"].mean())}
                                      for a in arms if a != "bicubic"},
                   "wilcoxon": tests,
                   "filters": {"gauss_sigmas": GAUSS_SIGMAS, "lowpass_cuts": LOWPASS_CUTS,
                               "lowpass_soft": LOWPASS_SOFT,
                               "sigma1_eq_cut": sigma_to_cut(1.0),
                               "best": best} if frows else None}, f, indent=2)
    print("\n  written %s/summary.json" % OUT)


if __name__ == "__main__":
    main()
