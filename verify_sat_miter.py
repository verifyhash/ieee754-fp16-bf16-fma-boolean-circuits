#!/usr/bin/env python3
"""
Standalone DIMACS CNF Tseitin SAT miter prover for the FMA circuits in this release.
Requires any standard SAT solver on PATH (e.g., kissat, cadical, minisat).

Proves exact mathematical equivalence (UNSAT, exit code 20):
  1. fp16_fma_min_and      === fp16_fma_min_ad       (all 2^48 inputs)
  2. bf16_fma_fp32_min_and === bf16_fma_fp32_min_ad  (all 2^64 inputs)
  3. fp16_fma(a, b, -0.0)  === fp16_mul(a, b)        (all 2^32 inputs)
  4. fp16_fma(a, 1.0, c)   === fp16_add(a, c)        (all 2^32 inputs)
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CDIR = os.path.join(HERE, "circuits")


def find_slp(prefix):
    m = sorted(glob.glob(os.path.join(CDIR, prefix + "_a*.slp")))
    assert len(m) == 1, f"Expected 1 match for {prefix}, got {m}"
    return m[0]


def parse_slp(path):
    ins, outs, gates = [], [], []
    for raw in open(path, encoding="utf-8"):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("Inputs:"):
            ins = s.split()[1:]
        elif s.startswith("Outputs:"):
            outs = s.split()[1:]
        else:
            op, out, a, b = s.split()
            gates.append((op, out, a, b))
    return ins, outs, gates


class CNF:
    def __init__(self):
        self.nvars = 0
        self.clauses = []

    def new_var(self):
        self.nvars += 1
        return self.nvars

    def add(self, *lits):
        self.clauses.append(lits)

    def tseitin_gate(self, op, o, a, b):
        if op == "AND":
            self.add(-o, a); self.add(-o, b); self.add(-a, -b, o)
        elif op == "XOR":
            self.add(-a, -b, -o); self.add(a, b, -o); self.add(a, -b, o); self.add(-a, b, o)
        elif op == "XNOR":
            self.add(a, b, o); self.add(-a, -b, o); self.add(a, -b, -o); self.add(-a, b, -o)
        else:
            raise ValueError(op)

    def encode(self, ins, outs, gates, in_vars):
        vmap = dict(zip(ins, in_vars))
        for op, out, a, b in gates:
            vo = self.new_var()
            vmap[out] = vo
            self.tseitin_gate(op, vo, vmap[a], vmap[b])
        return [vmap[y] for y in outs]

    def add_neq(self, o1, o2):
        diffs = []
        for u, v in zip(o1, o2):
            d = self.new_var()
            self.tseitin_gate("XOR", d, u, v)
            diffs.append(d)
        self.add(*diffs)

    def solve(self, solver, label):
        t0 = time.time()
        with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as f:
            p = f.name
            f.write(f"p cnf {self.nvars} {len(self.clauses)}\n")
            for cl in self.clauses:
                f.write(" ".join(str(x) for x in cl) + " 0\n")
        try:
            cp = subprocess.run([solver, "-q", p], capture_output=True, text=True, timeout=300)
            assert cp.returncode == 20, f"{label}: solver returned {cp.returncode} (expected 20=UNSAT)"
            print(f"[UNSAT PROVEN] {label} | vars={self.nvars:,} clauses={len(self.clauses):,} ({time.time()-t0:.2f}s)")
        finally:
            os.unlink(p)


def main():
    solver = sys.argv[1] if len(sys.argv) > 1 else (shutil.which("kissat") or shutil.which("cadical"))
    if not solver:
        print("No SAT solver (kissat/cadical) found on PATH; pass path as argv[1].")
        sys.exit(0)
    fp16_fma_a = parse_slp(find_slp("fp16_fma_min_and"))
    fp16_fma_d = parse_slp(find_slp("fp16_fma_min_ad"))
    bf16_fma_a = parse_slp(find_slp("bf16_fma_fp32_min_and"))
    bf16_fma_d = parse_slp(find_slp("bf16_fma_fp32_min_ad"))
    fp16_mul_a = parse_slp(find_slp("fp16_mul_min_and"))
    fp16_add_a = parse_slp(find_slp("fp16_add_min_and"))

    for label, c1, c2, nbits in [
        ("fp16_fma_min_and === fp16_fma_min_ad (all 2^48)", fp16_fma_a, fp16_fma_d, 48),
        ("bf16_fma_fp32_min_and === bf16_fma_fp32_min_ad (all 2^64)", bf16_fma_a, bf16_fma_d, 64),
    ]:
        c = CNF()
        xs = [c.new_var() for _ in range(nbits)]
        c.add_neq(c.encode(*c1, xs), c.encode(*c2, xs))
        c.solve(solver, label)

    c = CNF()
    v0, v1 = c.new_var(), c.new_var(); c.add(-v0); c.add(v1)
    ab = [c.new_var() for _ in range(32)]
    neg0 = [v1 if ((0x8000 >> i) & 1) else v0 for i in range(16)]
    c.add_neq(c.encode(*fp16_fma_a, ab + neg0), c.encode(*fp16_mul_a, ab))
    c.solve(solver, "fp16_fma(a, b, -0.0) === fp16_mul(a, b) (all 2^32)")

    c = CNF()
    v0, v1 = c.new_var(), c.new_var(); c.add(-v0); c.add(v1)
    va = [c.new_var() for _ in range(16)]; vc = [c.new_var() for _ in range(16)]
    one16 = [v1 if ((0x3C00 >> i) & 1) else v0 for i in range(16)]
    c.add_neq(c.encode(*fp16_fma_a, va + one16 + vc), c.encode(*fp16_add_a, va + vc))
    c.solve(solver, "fp16_fma(a, 1.0, c) === fp16_add(a, c) (all 2^32)")
    print("ALL SAT MITERS PROVEN UNSAT.")


if __name__ == "__main__":
    main()
