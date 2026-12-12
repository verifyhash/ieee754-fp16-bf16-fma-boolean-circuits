#!/usr/bin/env python3
"""
Standalone, zero-dependency verifier for the IEEE-754 Mixed-Precision (FP16,
bfloat16, and exact single-rounded FMA) zero-NOT Boolean circuit suite (23
circuits over {AND, XOR, XNOR}).

Uses exact arbitrary-precision rational arithmetic (fractions.Fraction) and
exact integer square root (math.isqrt) with ZERO double-rounding assumptions:
  - Exhaustive 65,536/65,536 verification for fp16_sqrt, bf16_sqrt, fp16_to_fp32
  - Exact rational RN-E verification on 2,843–3,572 targeted + random vectors
    (including intermediate overflow/underflow recovery in FMA, exact ties,
    catastrophic cancellation, subnormals, +-0, +-Inf, canonical qNaN)
  - Strict SLP syntax, zero-NOT, zero-dead-gate, filename/index.json parity,
    and last-gate negative mutation controls on all 23 circuits.
"""
from fractions import Fraction
import json
import math
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def fmt_params(name):
    if name == "fp16":
        return 5, 10, 15, 0x7E00
    if name == "bf16":
        return 8, 7, 127, 0x7FC0
    if name == "fp32":
        return 8, 23, 127, 0x7FC00000
    raise ValueError(name)


def decode_ieee(u, E, F, bias):
    sign = (u >> (E + F)) & 1
    exp = (u >> F) & ((1 << E) - 1)
    frac = u & ((1 << F) - 1)
    emax = (1 << E) - 1
    if exp == emax:
        return sign, ("nan" if frac != 0 else "inf"), None
    if exp == 0:
        if frac == 0:
            return sign, "zero", Fraction(0)
        val = Fraction(frac, 1 << (F + bias - 1))
        return sign, "finite", (-val if sign else val)
    sig = (1 << F) | frac
    shift = exp - bias - F
    val = Fraction(sig << shift, 1) if shift >= 0 else Fraction(sig, 1 << (-shift))
    return sign, "finite", (-val if sign else val)


def encode_ieee_exact(val_frac, zero_sign, E, F, bias, qnan):
    if val_frac == 0:
        return zero_sign << (E + F)
    sign = 1 if val_frac < 0 else 0
    v = -val_frac if sign else val_frac
    num, den = v.numerator, v.denominator
    k = num.bit_length() - den.bit_length()
    if (num << max(0, -k)) < (den << max(0, k)):
        k -= 1
    e_min_norm = 1 - bias
    emax = (1 << E) - 1
    if k < e_min_norm:
        q_exp = e_min_norm - F
        scaled = v * (1 << (-q_exp))
        q, rem = divmod(scaled.numerator, scaled.denominator)
        twice_rem = 2 * rem
        if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1)):
            q += 1
        if q >= (1 << F):
            return (sign << (E + F)) | (1 << F)
        return (sign << (E + F)) | q
    q_exp = k - F
    scaled = v * (1 << (-q_exp)) if q_exp < 0 else v / (1 << q_exp)
    q, rem = divmod(scaled.numerator, scaled.denominator)
    twice_rem = 2 * rem
    if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1)):
        q += 1
    if q >= (1 << (F + 1)):
        q >>= 1
        k += 1
    biased = k + bias
    if biased >= emax:
        return (sign << (E + F)) | (emax << F)
    return (sign << (E + F)) | (biased << F) | (q & ((1 << F) - 1))


def ref_add_fmt(ua, ub, fmt):
    E, F, bias, qnan = fmt_params(fmt)
    sa, ka, va = decode_ieee(ua, E, F, bias)
    sb, kb, vb = decode_ieee(ub, E, F, bias)
    if ka == "nan" or kb == "nan":
        return qnan
    if ka == "inf" and kb == "inf":
        return qnan if sa != sb else ((sa << (E + F)) | (((1 << E) - 1) << F))
    if ka == "inf":
        return (sa << (E + F)) | (((1 << E) - 1) << F)
    if kb == "inf":
        return (sb << (E + F)) | (((1 << E) - 1) << F)
    if ka == "zero" and kb == "zero":
        return (sa & sb) << (E + F)
    return encode_ieee_exact(va + vb, 0, E, F, bias, qnan)


def ref_mul_fmt(ua, ub, fmt):
    E, F, bias, qnan = fmt_params(fmt)
    sa, ka, va = decode_ieee(ua, E, F, bias)
    sb, kb, vb = decode_ieee(ub, E, F, bias)
    s = sa ^ sb
    if ka == "nan" or kb == "nan":
        return qnan
    if (ka == "inf" and kb == "zero") or (kb == "inf" and ka == "zero"):
        return qnan
    if ka == "inf" or kb == "inf":
        return (s << (E + F)) | (((1 << E) - 1) << F)
    if ka == "zero" or kb == "zero":
        return s << (E + F)
    return encode_ieee_exact(va * vb, s, E, F, bias, qnan)


def ref_div_fmt(ua, ub, fmt):
    E, F, bias, qnan = fmt_params(fmt)
    sa, ka, va = decode_ieee(ua, E, F, bias)
    sb, kb, vb = decode_ieee(ub, E, F, bias)
    s = sa ^ sb
    if ka == "nan" or kb == "nan":
        return qnan
    if (ka == "zero" and kb == "zero") or (ka == "inf" and kb == "inf"):
        return qnan
    if ka == "inf" or kb == "zero":
        return (s << (E + F)) | (((1 << E) - 1) << F)
    if ka == "zero" or kb == "inf":
        return s << (E + F)
    return encode_ieee_exact(va / vb, s, E, F, bias, qnan)


def ref_sqrt_fmt(u, fmt):
    E, F, bias, qnan = fmt_params(fmt)
    s, k, v = decode_ieee(u, E, F, bias)
    if k == "nan":
        return qnan
    if k == "zero":
        return u
    if s == 1:
        return qnan
    if k == "inf":
        return ((1 << E) - 1) << F
    num, den = v.numerator, v.denominator
    exp2 = num.bit_length() - den.bit_length()
    if (num << max(0, -exp2)) < (den << max(0, exp2)):
        exp2 -= 1
    k_half = exp2 >> 1
    sh = 2 * (F + 1 - k_half)
    rad = (num << sh) // den if sh >= 0 else num // (den << (-sh))
    S = math.isqrt(rad)
    q = (S >> 1) + (S & 1)
    return ((k_half + bias) << F) | (q & ((1 << F) - 1))


def ref_conv(u, src_fmt, dst_fmt):
    Es, Fs, bs, _ = fmt_params(src_fmt)
    Ed, Fd, bd, qd = fmt_params(dst_fmt)
    s, k, v = decode_ieee(u, Es, Fs, bs)
    if k == "nan":
        return qd
    if k == "inf":
        return (s << (Ed + Fd)) | (((1 << Ed) - 1) << Fd)
    if k == "zero":
        return s << (Ed + Fd)
    return encode_ieee_exact(v, s, Ed, Fd, bd, qd)


def ref_fma(ua, ub, uc, ab_fmt, c_fmt):
    Eab, Fab, bab, _ = fmt_params(ab_fmt)
    Ec, Fc, bc, qc = fmt_params(c_fmt)
    sa, ka, va = decode_ieee(ua, Eab, Fab, bab)
    sb, kb, vb = decode_ieee(ub, Eab, Fab, bab)
    sc, kc, vc = decode_ieee(uc, Ec, Fc, bc)
    sp = sa ^ sb
    if ka == "nan" or kb == "nan" or kc == "nan":
        return qc
    if (ka == "inf" and kb == "zero") or (kb == "inf" and ka == "zero"):
        return qc
    p_inf = (ka == "inf") or (kb == "inf")
    if p_inf and kc == "inf":
        return qc if sp != sc else ((sp << (Ec + Fc)) | (((1 << Ec) - 1) << Fc))
    if p_inf:
        return (sp << (Ec + Fc)) | (((1 << Ec) - 1) << Fc)
    if kc == "inf":
        return (sc << (Ec + Fc)) | (((1 << Ec) - 1) << Fc)
    p_zero = (ka == "zero") or (kb == "zero")
    if p_zero and kc == "zero":
        return (sp & sc) << (Ec + Fc)
    if p_zero:
        return encode_ieee_exact(vc, sc, Ec, Fc, bc, qc)
    if kc == "zero":
        return encode_ieee_exact(va * vb, sp, Ec, Fc, bc, qc)
    return encode_ieee_exact(va * vb + vc, 0, Ec, Fc, bc, qc)


def parse_slp(path, n_in, n_out):
    inputs = None
    outputs = None
    gates = []
    defined = set()
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("Inputs:"):
                assert inputs is None
                inputs = line.split()[1:]
                defined.update(inputs)
                continue
            if line.startswith("Outputs:"):
                assert outputs is None
                outputs = line.split()[1:]
                continue
            parts = line.split()
            assert len(parts) == 4, f"{path}:{lineno}: bad gate line"
            op, out, a, b = parts
            assert op in ("AND", "XOR", "XNOR"), f"{path}:{lineno}: forbidden op {op}"
            assert a in defined and b in defined, f"{path}:{lineno}: undefined operand"
            assert out not in defined, f"{path}:{lineno}: duplicate output"
            defined.add(out)
            gates.append((op, out, a, b))
    assert inputs == [f"x{i}" for i in range(n_in)]
    assert outputs == [f"y{i}" for i in range(n_out)]
    for y in outputs:
        assert y in defined
    return inputs, outputs, gates


def compute_stats(inputs, outputs, gates):
    depth = {w: 0 for w in inputs}
    adepth = {w: 0 for w in inputs}
    counts = {"AND": 0, "XOR": 0, "XNOR": 0}
    for op, out, a, b in gates:
        counts[op] += 1
        depth[out] = max(depth[a], depth[b]) + 1
        adepth[out] = max(adepth[a], adepth[b]) + (1 if op == "AND" else 0)
    live = set(outputs)
    for _, out, a, b in reversed(gates):
        if out in live:
            live.add(a)
            live.add(b)
    dead = sum(1 for _, out, _, _ in gates if out not in live)
    return {
        "total_gates": len(gates),
        "and": counts["AND"],
        "xor": counts["XOR"],
        "xnor": counts["XNOR"],
        "not": 0,
        "gate_depth": max(depth[y] for y in outputs),
        "and_depth": max(adepth[y] for y in outputs),
        "dead_gates": dead,
    }


def eval_bitsliced(inputs, outputs, gates, vecs):
    n = len(vecs)
    mask = (1 << n) - 1
    env = {}
    for i, w in enumerate(inputs):
        v = 0
        for j, x in enumerate(vecs):
            if (x >> i) & 1:
                v |= 1 << j
        env[w] = v
    for op, out, a, b in gates:
        va, vb = env[a], env[b]
        if op == "AND":
            env[out] = va & vb
        elif op == "XOR":
            env[out] = va ^ vb
        else:
            env[out] = (va ^ vb) ^ mask
    res = [0] * n
    for k, y in enumerate(outputs):
        v = env[y]
        for j in range(n):
            if (v >> j) & 1:
                res[j] |= 1 << k
    return res


def check_vectors(inputs, outputs, gates, vecs, exps, name):
    chunk = 512
    for s in range(0, len(vecs), chunk):
        got = eval_bitsliced(inputs, outputs, gates, vecs[s : s + chunk])
        exp = exps[s : s + chunk]
        if got != exp:
            for idx, (g, e) in enumerate(zip(got, exp)):
                if g != e:
                    raise AssertionError(
                        f"{name}: mismatch on vec {s + idx}: in=0x{vecs[s + idx]:x} got=0x{g:x} exp=0x{e:x}"
                    )


def check_negative_control(inputs, outputs, gates, vecs, exps, name):
    op, out, a, b = gates[-1]
    alt = "XOR" if op == "AND" else ("XNOR" if op == "XOR" else "XOR")
    mut = list(gates[:-1]) + [(alt, out, a, b)]
    got = eval_bitsliced(inputs, outputs, mut, vecs[:64])
    assert got != exps[:64], f"{name}: negative mutation control unexpectedly matched!"


def main():
    index_path = os.path.join(HERE, "circuits", "index.json")
    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    assert len(index) == 23, f"Expected 23 circuits, found {len(index)}"

    rng = random.Random(20261212)
    all16 = list(range(65536))
    fp16_spec = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400, 0x0401, 0x0403,
        0x3400, 0xB400, 0x3800, 0xB800, 0x3C00, 0xBC00, 0x3E00, 0xBE00, 0x4000, 0xC000,
        0x3BFF, 0x3C01, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFE12,
    ]
    bf16_spec = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080, 0x0081, 0x0083,
        0x3E80, 0xBE80, 0x3F00, 0xBF00, 0x3F80, 0xBF80, 0x3FC0, 0xBFC0, 0x4000, 0xC000,
        0x3F7F, 0x3F81, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0xFFC5,
    ]
    fp32_spec = [
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF,
        0x00800000, 0x80800000, 0x33000000, 0x33800000, 0x387FFFFF, 0x38800000,
        0x3F000000, 0xBF000000, 0x3F800000, 0xBF800000, 0x3F808000, 0x3F818000,
        0x477FE000, 0x477FF000, 0x47800000, 0x7F7FFFFF, 0xFF7FFFFF,
        0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001,
    ]

    v_fp16_2 = [a | (b << 16) for a in fp16_spec for b in fp16_spec] + [rng.getrandbits(32) for _ in range(2048)]
    v_bf16_2 = [a | (b << 16) for a in bf16_spec for b in bf16_spec] + [rng.getrandbits(32) for _ in range(2048)]
    v_fp32_conv = list(fp32_spec) + [rng.getrandbits(32) for _ in range(2048)]
    for e in (0, 1, 98, 100, 101, 102, 103, 111, 112, 113, 127, 141, 142, 143, 253, 254):
        for _ in range(48):
            v_fp32_conv.append((rng.getrandbits(1) << 31) | (e << 23) | rng.getrandbits(23))

    v_fp16_fma = [
        0x7BFF | (0x4000 << 16) | (0xF9FF << 32),
        0x7BFF | (0x4000 << 16) | (0xFBFF << 32),
        0x0001 | (0x3800 << 16) | (0x0001 << 32),
        0x3C01 | (0x3C01 << 16) | (0xBC02 << 32),
    ]
    for a in fp16_spec[:12]:
        for b in fp16_spec[:12]:
            for c in (0x0000, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00):
                v_fp16_fma.append(a | (b << 16) | (c << 32))
    v_fp16_fma += [rng.getrandbits(48) for _ in range(2048)]
    for _ in range(512):
        a, b = rng.getrandbits(16), rng.getrandbits(16)
        v_fp16_fma.append(a | (b << 16) | ((ref_mul_fmt(a, b, "fp16") ^ 0x8000) << 32))

    v_bf16_fma = [
        0x7F7F | (0x4000 << 16) | (0xFF7F0000 << 32),
        0x3F81 | (0x3F81 << 16) | (0xBF820000 << 32),
        0x0001 | (0x3F00 << 16) | (0x00010000 << 32),
    ]
    for a in bf16_spec[:12]:
        for b in bf16_spec[:12]:
            for c in (0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000):
                v_bf16_fma.append(a | (b << 16) | (c << 32))
    v_bf16_fma += [rng.getrandbits(64) for _ in range(2048)]
    for _ in range(512):
        a, b = rng.getrandbits(16), rng.getrandbits(16)
        v_bf16_fma.append(a | (b << 16) | (((ref_mul_fmt(a, b, "bf16") ^ 0x8000) << 16) << 32))

    suites = {
        "fp16_add": (v_fp16_2, [ref_add_fmt(v & 0xFFFF, (v >> 16) & 0xFFFF, "fp16") for v in v_fp16_2]),
        "fp16_mul": (v_fp16_2, [ref_mul_fmt(v & 0xFFFF, (v >> 16) & 0xFFFF, "fp16") for v in v_fp16_2]),
        "fp16_div": (v_fp16_2, [ref_div_fmt(v & 0xFFFF, (v >> 16) & 0xFFFF, "fp16") for v in v_fp16_2]),
        "fp16_sqrt": (all16, [ref_sqrt_fmt(u, "fp16") for u in all16]),
        "fp16_to_fp32": (all16, [ref_conv(u, "fp16", "fp32") for u in all16]),
        "fp32_to_fp16": (v_fp32_conv, [ref_conv(u, "fp32", "fp16") for u in v_fp32_conv]),
        "bf16_add": (v_bf16_2, [ref_add_fmt(v & 0xFFFF, (v >> 16) & 0xFFFF, "bf16") for v in v_bf16_2]),
        "bf16_mul": (v_bf16_2, [ref_mul_fmt(v & 0xFFFF, (v >> 16) & 0xFFFF, "bf16") for v in v_bf16_2]),
        "bf16_sqrt": (all16, [ref_sqrt_fmt(u, "bf16") for u in all16]),
        "fp32_to_bf16": (v_fp32_conv, [ref_conv(u, "fp32", "bf16") for u in v_fp32_conv]),
        "fp16_fma": (v_fp16_fma, [ref_fma(v & 0xFFFF, (v >> 16) & 0xFFFF, (v >> 32) & 0xFFFF, "fp16", "fp16") for v in v_fp16_fma]),
        "bf16_fma_fp32": (v_bf16_fma, [ref_fma(v & 0xFFFF, (v >> 16) & 0xFFFF, (v >> 32) & 0xFFFFFFFF, "bf16", "fp32") for v in v_bf16_fma]),
    }

    fname_re = re.compile(r"_a(\d+)_ad(\d+)_g(\d+)_gd(\d+)\.slp$")
    for entry in index:
        rel = entry["file"]
        full = os.path.join(HERE, rel)
        inputs, outputs, gates = parse_slp(full, entry["inputs"], entry["outputs"])
        st = compute_stats(inputs, outputs, gates)
        assert st["dead_gates"] == 0 and st["not"] == 0
        for k in ("total_gates", "and", "xor", "xnor", "not", "gate_depth", "and_depth", "dead_gates"):
            assert st[k] == entry[k], f"{rel}: mismatch for {k}"
        fa, fad, fg, fgd = map(int, fname_re.search(os.path.basename(rel)).groups())
        assert (fa, fad, fg, fgd) == (st["and"], st["and_depth"], st["total_gates"], st["gate_depth"])

        vecs, exps = suites[entry["primitive"]]
        check_vectors(inputs, outputs, gates, vecs, exps, entry["name"])
        check_negative_control(inputs, outputs, gates, vecs, exps, entry["name"])
        tag = "EXHAUSTIVE 65,536" if len(vecs) == 65536 else f"{len(vecs):4d} vecs"
        print(
            f"[PASS] {entry['name']:22s} | {tag:17s} + neg-ctrl | "
            f"AND={st['and']:4d} AD={st['and_depth']:3d} G={st['total_gates']:5d} GD={st['gate_depth']:4d}"
        )

    print(f"\nALL {len(index)} IEEE-754 FP16/BF16/FMA CIRCUITS VERIFIED 100% EXACT.")


if __name__ == "__main__":
    main()
