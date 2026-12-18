"""Synthetic checks of wxray estimate accuracy. Usage: run_exp.py <outdir>"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.runner import analyze_equivalence_group, compute_group_footprint_estimates

out = Path(sys.argv[1])
rng = np.random.default_rng(7)


def to_bf16(x32: np.ndarray) -> np.ndarray:
    u = x32.astype(np.float32).view(np.uint32)
    return ((u + 0x8000) >> 16).astype(np.uint16)


def write_st(path: Path, tensors: dict):
    hdr, blobs, off = {}, [], 0
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def h0(vals, bins):
    c = np.bincount(vals.ravel(), minlength=bins).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def analyze(ckpt, probes, full=False, **kw):
    cat = load_checkpoint_catalog(ckpt)
    res = []
    for g in cat.groups:
        pr, _ = analyze_equivalence_group(cat, g, enabled_probes=probes, full=full, **kw)
        res.append((g, pr, compute_group_footprint_estimates(g, pr)))
    return res


# ---- A: layer-0 anomaly vs P7 corpus selection ---------------------------------
tA, true_bits, n_tot = {}, 0.0, 0
for li in range(12):
    if li == 0:
        w = rng.choice(np.array([-0.02, 0.0, 0.02, 0.04], dtype=np.float32), size=(1024, 1024))
    else:
        w = (rng.standard_normal((1024, 1024)) * 0.02).astype(np.float32)
    b = to_bf16(w)
    tA[f"model.layers.{li}.mlp.up_proj.weight"] = ("BF16", w.shape, b.tobytes())
    true_bits += h0(b, 65536) * b.size
    n_tot += b.size
write_st(out / "A" / "model.safetensors", tA)
print("== A: BF16 x12 layers, layer 0 degenerate (4 distinct values), layers 1-11 Gaussian")
print(f"   numpy truth (per-tensor 16-bit H0): {true_bits / n_tot:.2f} bpw -> {true_bits / n_tot / 16 * 100:.1f}% of raw")
for full in (False, True):
    for g, pr, fp in analyze(out / "A", {"P1", "P2", "P3", "P7"}, full=full,
                             p7_chunks=["16k"], p7_filters=["raw", "field_split"],
                             p7_codecs=["lz4", "huf0"], p7_dicts=["none"]):
        best = max(pr["p7_codec_all"], key=lambda r: r["ratio"])
        print(f"   full={full}: P7 evaluated {best['raw_bytes'] / 1e6:.2f} MB of {g.total_bytes / 1e6:.1f} MB; "
              f"fast-codec estimate = {fp['fast_codec_after_bytes'] / g.total_bytes * 100:.1f}% of raw "
              f"({fp['fast_codec_mechanism']}); simd estimate = {fp['simd_after_bytes'] / g.total_bytes * 100:.1f}%")

# ---- B: FP32 container holding BF16-representable values -------------------------
tB = {}
bits = 0.0
for li in range(4):
    w = (rng.standard_normal((1024, 1024)) * 0.02).astype(np.float32)
    b16 = to_bf16(w)
    u32 = b16.astype(np.uint32) << 16
    tB[f"model.layers.{li}.mlp.up_proj.weight"] = ("F32", w.shape, u32.tobytes())
    bits += h0(b16, 65536) * b16.size
write_st(out / "B" / "model.safetensors", tB)
print("== B: FP32 container, low 16 mantissa bits all zero (upcast BF16)")
print(f"   numpy truth: {bits / (4 * 1024 * 1024):.2f} bpw of 32 -> {bits / (4 * 1024 * 1024) / 32 * 100:.1f}% of raw")
for g, _pr, fp in analyze(out / "B", {"P1", "P2", "P3", "P7"}, full=True,
                         p7_chunks=["16k"], p7_filters=["raw", "field_split", "byte_shuffle"],
                         p7_codecs=["lz4", "huf0", "zstd3"], p7_dicts=["none"]):
    print(f"   simd estimate    = {fp['simd_after_bytes'] / g.total_bytes * 100:.1f}% of raw ({fp['simd_mechanism']})")
    print(f"   fast-codec       = {fp['fast_codec_after_bytes'] / g.total_bytes * 100:.1f}% of raw ({fp['fast_codec_mechanism']})")
    print(f"   'ceiling'        = {fp['ceiling_after_bytes'] / g.total_bytes * 100:.1f}% of raw")

# ---- B2: genuine FP32 (random low mantissa): 2-half huf0 split vs 4-plane truth ---
tB2 = {}
bits = 0.0
for li in range(4):
    w = (rng.standard_normal((1024, 1024)) * 0.02).astype(np.float32)
    tB2[f"model.layers.{li}.mlp.up_proj.weight"] = ("F32", w.shape, w.tobytes())
    u = w.view(np.uint32)
    bits += (h0(((u >> 23) & 0xFF).astype(np.int64), 256) + 24.0) * u.size
write_st(out / "B2" / "model.safetensors", tB2)
print("== B2: genuine FP32 Gaussian")
print(f"   exponent-H0 + 24 raw bits: {bits / (4 * 1024 * 1024):.2f} bpw -> {bits / (4 * 1024 * 1024) / 32 * 100:.1f}% of raw")
for _g, pr, _fp in analyze(out / "B2", {"P1", "P2", "P3", "P7"}, full=True,
                         p7_chunks=["16k"], p7_filters=["raw", "field_split", "byte_shuffle"],
                         p7_codecs=["lz4", "huf0", "zstd3"], p7_dicts=["none"]):
    for r in sorted(pr["p7_codec_all"], key=lambda r: -r["ratio"])[:3]:
        print(f"   {r['filter']}+{r['codec']}: {100 / r['ratio']:.1f}% of raw")

# ---- D: embedding with frequency-ordered rows: P8 prefix sample vs whole tensor ---
V, D = 60000, 512
row_scale = 0.01 + 0.2 * np.exp(-np.arange(V) / 300.0)  # first few hundred rows are large-norm
emb = (rng.standard_normal((V, D)) * row_scale[:, None]).astype(np.float32)
emb = to_bf16(emb).astype(np.uint32) << 16
embf = emb.view(np.float32)
write_st(out / "D" / "model.safetensors", {"model.embed_tokens.weight": ("BF16", (V, D), (emb >> 16).astype(np.uint16).tobytes())})


def gsq_like_rtn(x, bits):
    g = x.reshape(-1, 64)
    amax = np.abs(g).max(1, keepdims=True)
    qmax = 2 ** (bits - 1) - 0.5
    step = amax / qmax
    q = np.clip(np.round(g / step - 0.5) + 0.5, -qmax, qmax) * step
    return 10 * np.log10((g ** 2).sum() / ((g - q) ** 2).sum())


z = embf / np.sqrt((embf.astype(np.float64) ** 2).mean())
print("== D: embedding [60000, 512], row norm decays with token id")
print(f"   whole tensor : kurtosis={float((z.astype(np.float64) ** 4).mean()):.2f}  4b-RTN SQNR={gsq_like_rtn(embf, 4):.2f} dB")
for _g, pr, _fp in analyze(out / "D", {"P8"}, full=True):
    p8 = pr["p8_quant_advisor"]
    print(f"   wxray P8     : kurtosis={p8['kurtosis_raw_mean']:.2f}  4b-RTN SQNR={p8['sqnr4_rtn_db']:.2f} dB "
          f"(evaluated {p8['evaluated_elements']:,} of {V * D:,} elements) -> {p8['recommended_method']}")

# ---- C: fixed-rate Lloyd-Max vs entropy-coded uniform quantizer ------------------
print("== C: fixed-rate scalar grid vs entropy-coded uniform grid (iid, unit variance)")


def lloyd(x, K, iters=60):
    c = np.quantile(x, (np.arange(K) + 0.5) / K)
    for _ in range(iters):
        idx = np.searchsorted((c[1:] + c[:-1]) / 2, x)
        c = np.array([x[idx == k].mean() if (idx == k).any() else c[k] for k in range(K)])
    idx = np.searchsorted((c[1:] + c[:-1]) / 2, x)
    return 10 * np.log10((x ** 2).mean() / ((x - c[idx]) ** 2).mean())


def ecsq_at_rate(x, target_bits):
    lo, hi = 0.01, 4.0
    for _ in range(40):
        step = (lo + hi) / 2
        q = np.round(x / step).astype(np.int64)
        H = h0(q - q.min(), int(q.max() - q.min() + 1))
        lo, hi = (step, hi) if H > target_bits else (lo, step)
    q = np.round(x / step)
    return 10 * np.log10((x ** 2).mean() / ((x - q * step) ** 2).mean()), H


for label, x in (("Gaussian", rng.standard_normal(2_000_000)),
                 ("Laplace (kurt 6)", rng.laplace(size=2_000_000) / np.sqrt(2))):
    for b in (2, 3, 4):
        lm = lloyd(x, 2 ** b)
        ec, H = ecsq_at_rate(x, float(b))
        # rate at which ECSQ matches the Lloyd-Max SQNR
        lo, hi = 0.5, float(b)
        for _ in range(25):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ecsq_at_rate(x, mid)[0] < lm else (lo, mid)
        print(f"   {label:17s} {b}b: Lloyd-Max {lm:5.2f} dB | entropy-coded uniform @ {H:.2f}b {ec:5.2f} dB "
              f"(+{ec - lm:.2f} dB) | same SQNR as Lloyd-Max at {hi:.2f} bits (-{b - hi:.2f} bpw)")
