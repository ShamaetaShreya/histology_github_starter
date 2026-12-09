#!/usr/bin/env python3
"""
Efficiency benchmark: 4x-UltraSharp vs SwinIR vs Real-ESRGAN.

Same VM and GPU as the fidelity run.  No training.  ~5 minutes.

    python sr_efficiency_benchmark.py 2>&1 | tee sr_efficiency_run.log

Needs nothing new installed if sr_fidelity_3models.py already ran there --
same torch, same basicsr, same SwinIR repo.  The one extra requirement is
4x-UltraSharp.pth, which the fidelity run did not need because it read saved
images instead.

Measures, for each model:
    parameters, weight-file size, peak GPU memory,
    ms per 96x96 patch on GPU and on CPU,
    projected hours to process the full dataset (inference only)

Plus a separate storage comparison: native 96x96 vs enhanced 384x384.

Measurement rules (a reviewer will check these):
  * float32, eval mode, no_grad, identical input, batch size 1
  * 10 warm-up passes discarded
  * torch.cuda.synchronize() around the timed region
  * all models in one session on one machine, back to back
"""

import json
import os
import time

import torch

# ---------------------------------------------------------------------------
# PATHS — edit these
# ---------------------------------------------------------------------------
BASE = "/path/to/project"        # same paths the fidelity run used

WEIGHTS = {
    "4x-UltraSharp":  f"{BASE}/weights/4x-UltraSharp.pth",
    "Real-ESRGAN x4": f"{BASE}/weights/RealESRGAN_x4plus.pth",
    "SwinIR-M x4":    f"{BASE}/weights/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
}
SWINIR_REPO = f"{BASE}/SwinIR"      # for models/network_swinir.py

# NOTE: the fidelity run read UltraSharp from saved images, so it never loaded
# 4x-UltraSharp.pth.  THIS script does need that file -- it is the only way to
# get UltraSharp's parameter count and runtime.  If the path is wrong, STRICT
# stops rather than printing a comparison with the baseline model missing.

PATCH       = 96
N_DATASET   = 220_025     # your full dataset, for the projection
N_GPU       = 100
N_CPU       = 10
WARMUP      = 10
STRICT      = True        # stop on a missing model instead of a partial table

# Storage: native 96x96 vs enhanced 384x384, sampled from the real folders.
NATIVE_DIR   = f"{BASE}/data/pcam_raw/train"
ENHANCED_DIR = f"{BASE}/data/pcam_raw/test_full_output"
N_STORAGE    = 200        # files to sample from each folder


# ---------------------------------------------------------------------------
def build_rrdb(path):
    """Both UltraSharp and Real-ESRGAN x4plus use the same RRDBNet: 23 blocks, 64 feat."""
    from basicsr.archs.rrdbnet_arch import RRDBNet
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                  num_grow_ch=32, scale=4)
    sd = torch.load(path, map_location="cpu")
    for k in ("params_ema", "params", "state_dict"):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    missing, unexpected = net.load_state_dict(sd, strict=False)
    print(f"    {len(sd)} tensors loaded, {len(missing)} missing, {len(unexpected)} unexpected")
    if missing or unexpected:
        msg = (f"state_dict mismatch for {path} "
               f"({len(missing)} missing, {len(unexpected)} unexpected).  The "
               "parameter count and timings below would describe the wrong network.")
        if STRICT:
            raise SystemExit("    STOP: " + msg)
        print("    WARNING: " + msg)
    return net


def build_swinir(path):
    import sys
    sys.path.insert(0, SWINIR_REPO)
    from models.network_swinir import SwinIR
    net = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.,
                 depths=[6]*6, embed_dim=180, num_heads=[6]*6, mlp_ratio=2,
                 upsampler="pixelshuffle", resi_connection="1conv")
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("params", sd) if isinstance(sd, dict) else sd
    net.load_state_dict(sd, strict=True)
    print("    loaded")
    return net


BUILDERS = {
    "4x-UltraSharp":  build_rrdb,
    "Real-ESRGAN x4": build_rrdb,
    "SwinIR-M x4":    build_swinir,
}


@torch.no_grad()
def bench(net, device, n):
    net = net.to(device).eval().float()
    x = torch.randn(1, 3, PATCH, PATCH, device=device)
    for _ in range(WARMUP):
        _ = net(x)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n):
        _ = net(x)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan")
    net.to("cpu")
    if device == "cuda":
        torch.cuda.empty_cache()
    return dt, mem


def storage_stats(folder, n):
    import glob
    import statistics
    files = sorted(glob.glob(os.path.join(folder, "*")))[:n]
    if not files:
        return None
    kb = [os.path.getsize(f) / 1024 for f in files]
    return {"n": len(kb), "mean_KB": statistics.mean(kb),
            "sd_KB": statistics.pstdev(kb) if len(kb) > 1 else 0.0}


# ---------------------------------------------------------------------------
def main():
    cuda = torch.cuda.is_available()
    print("torch", torch.__version__, "| cuda", cuda)
    if cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    print(f"input 1x3x{PATCH}x{PATCH}, float32, batch 1, "
          f"{N_GPU} timed passes after {WARMUP} warm-up\n")

    res = {}
    for name, path in WEIGHTS.items():
        print(f"--- {name}")
        if not os.path.exists(path):
            if STRICT:
                raise SystemExit(
                    f"STOP: weights not found -> {path}\n"
                    "  Every ratio in this table is computed against UltraSharp, so a\n"
                    "  missing model makes the comparison silently incomplete.\n"
                    "  Fix the path, or set STRICT = False to run without it.")
            print(f"    SKIPPED: not found -> {path}\n")
            continue
        try:
            net = BUILDERS[name](path)
        except SystemExit:
            raise
        except Exception as e:
            if STRICT:
                raise SystemExit(f"STOP: {name} failed to load: {e!r}\n"
                                 "  Set STRICT = False to skip it instead.")
            print(f"    SKIPPED: {e!r}\n")
            continue

        r = {"params_M": sum(p.numel() for p in net.parameters()) / 1e6,
             "weights_MB": os.path.getsize(path) / 1e6}
        if cuda:
            r["gpu_s"], r["gpu_mem_GB"] = bench(net, "cuda", N_GPU)
            r["gpu_hours_full"] = r["gpu_s"] * N_DATASET / 3600
        r["cpu_s"], _ = bench(net, "cpu", N_CPU)
        r["cpu_hours_full"] = r["cpu_s"] * N_DATASET / 3600
        res[name] = r
        del net

        print(f"    params {r['params_M']:6.2f} M   weights {r['weights_MB']:6.1f} MB")
        if cuda:
            print(f"    GPU {r['gpu_s']*1000:8.2f} ms/patch  {1/r['gpu_s']:7.1f} patch/s  "
                  f"peak {r['gpu_mem_GB']:.2f} GB  -> {r['gpu_hours_full']:.2f} h for {N_DATASET:,}")
        print(f"    CPU {r['cpu_s']*1000:8.2f} ms/patch  {1/r['cpu_s']:7.1f} patch/s  "
              f"-> {r['cpu_hours_full']:.2f} h for {N_DATASET:,}\n")

    if res:
        print("=" * 86)
        print(f"{'model':18s} {'params':>9s} {'GPU ms':>9s} {'GPU GB':>8s} "
              f"{'CPU ms':>10s} {'GPU h full':>11s} {'CPU h full':>11s}")
        for k, r in res.items():
            print(f"{k:18s} {r['params_M']:8.2f}M "
                  f"{r.get('gpu_s', float('nan'))*1000:9.2f} {r.get('gpu_mem_GB', float('nan')):8.2f} "
                  f"{r['cpu_s']*1000:10.2f} {r.get('gpu_hours_full', float('nan')):11.2f} "
                  f"{r['cpu_hours_full']:11.2f}")

        if "4x-UltraSharp" in res:
            base = res["4x-UltraSharp"]
            print("\nRATIOS vs 4x-UltraSharp (>1 means UltraSharp is cheaper)")
            for k, r in res.items():
                if k == "4x-UltraSharp":
                    continue
                g = r.get("gpu_s", float("nan")) / base.get("gpu_s", float("nan"))
                m = r.get("gpu_mem_GB", float("nan")) / base.get("gpu_mem_GB", float("nan"))
                c = r["cpu_s"] / base["cpu_s"]
                p = r["params_M"] / base["params_M"]
                print(f"  {k:18s} GPU time {g:5.2f}x   GPU mem {m:5.2f}x   "
                      f"CPU time {c:5.2f}x   params {p:5.2f}x")

    # storage: native vs enhanced, not model vs model
    store = {}
    if NATIVE_DIR and ENHANCED_DIR:
        print("\n" + "=" * 86)
        print(f"STORAGE  (sample of {N_STORAGE} files per folder)")
        a = storage_stats(NATIVE_DIR, N_STORAGE)
        b = storage_stats(ENHANCED_DIR, N_STORAGE)
        if a and b:
            store = {"native": a, "enhanced": b,
                     "ratio": b["mean_KB"] / a["mean_KB"],
                     "native_total_GB": a["mean_KB"] * N_DATASET / 1e6,
                     "enhanced_total_GB": b["mean_KB"] * N_DATASET / 1e6}
            print(f"  native   96x96   {a['mean_KB']:8.1f} +/- {a['sd_KB']:.1f} KB"
                  f"   -> {store['native_total_GB']:7.2f} GB for {N_DATASET:,}")
            print(f"  enhanced 384x384 {b['mean_KB']:8.1f} +/- {b['sd_KB']:.1f} KB"
                  f"   -> {store['enhanced_total_GB']:7.2f} GB for {N_DATASET:,}")
            print(f"  enhancement costs {store['ratio']:.1f}x the storage")

    with open("sr_efficiency_results.json", "w") as f:
        json.dump({"patch": PATCH, "n_dataset": N_DATASET, "n_gpu": N_GPU, "n_cpu": N_CPU,
                   "gpu": torch.cuda.get_device_name(0) if cuda else None,
                   "torch": torch.__version__, "models": res, "storage": store}, f, indent=2)
    print("\nwritten: sr_efficiency_results.json")


if __name__ == "__main__":
    main()
