# IEEE-754 Binary16 (FP16), bfloat16 (BF16), and Exact Single-Rounded FMA Zero-NOT Boolean Circuits (23 Circuits — 19 Exhaustively Proven + 4 Kissat SAT Miters)

Twenty-three verified, zero-NOT, zero-dead-gate straight-line Boolean circuits over `{AND, XOR, XNOR}` targeting **privacy-preserving machine learning (PPML), FHE, and MPC mixed-precision AI inference**:

- **IEEE-754 binary16 (`FP16`, `1s + 5e + 10f`, bias `15`):** `fp16_add`, `fp16_mul`, `fp16_div`, `fp16_sqrt`, `fp16_to_fp32`, `fp32_to_fp16`.
- **Brain Floating-Point (`bfloat16 / BF16`, `1s + 8e + 7f`, bias `127`):** `bf16_add`, `bf16_mul`, `bf16_sqrt`, `fp32_to_bf16` *(lossless `bf16_to_fp32` is zero-gate 16-bit zero-padding of LSBs)*.
- **Exact Single-Rounded IEEE-754 Fused Multiply-Add (`FMA: a * b + c`):** `fp16_fma` (`48 -> 16`, `FP16 * FP16 + FP16 -> FP16`) and Tensor-Core `bf16_fma_fp32` (`64 -> 32`, `BF16 * BF16 + FP32 -> FP32`).

> **Exact IEEE-754-2019 semantics:** Every circuit implements full IEEE-754 `roundTiesToEven` (`RN-E`), full subnormal inputs and outputs (no flush-to-zero), exact signed-zero rules (`(-0)+(-0)=-0`, `(+0)+(-0)=+0`, `x+(-x)=+0`, `sqrt(-0)=-0`), `+-Inf`, canonical quiet NaN (`0x7E00` for `FP16`, `0x7FC0` for `BF16`, `0x7FC00000` for `FP32`), and true single-rounded `fusedMultiplyAdd` with unbounded intermediate product exponents (preventing spurious intermediate overflow/underflow before the final single rounding).

## Formal Verification Coverage (60.1 Billion Exhaustive Evaluations + 4 Self-Contained UNSAT SAT Miters)

- **19 of 23 circuits are 100% exhaustively proven over every possible input bit-pattern:**
  - All 5 16-bit-input circuits (`fp16_sqrt` `min_and`/`min_ad`, `bf16_sqrt` `min_and`/`min_ad`, and `fp16_to_fp32`): **`65,536 / 65,536`** ($2^{16}$) exact.
  - All 14 32-bit-input circuits (`fp16_add`, `fp16_mul`, `fp16_div`, `fp32_to_fp16`, `bf16_add`, `bf16_mul`, `fp32_to_bf16` — both `min_and` & `min_ad`): **`4,294,967,296 / 4,294,967,296`** ($2^{32}$) exact each (**`60,129,542,144` total evaluations, `0` errors** via `verify_exhaustive_2p32.c`).
- **All 4 FMA circuits formally verified via 4 self-contained Kissat 4.0.4 Tseitin SAT miters in `verify_sat_miter.py` (all `UNSAT`, exit code `20`):**
  1. `fp16_fma_min_and === fp16_fma_min_ad` across **all $2^{48}$ inputs** (`7,375` vars, `26,253` clauses, `8.88s` `UNSAT`).
  2. `bf16_fma_fp32_min_and === bf16_fma_fp32_min_ad` across **all $2^{64}$ inputs** (`8,666` vars, `30,790` clauses, `17.35s` `UNSAT`).
  3. `fp16_fma(a, b, -0.0) === fp16_mul(a, b)` across **all $2^{32}$ inputs** (`0.66s` `UNSAT`, formally linking `fp16_fma` to the $2^{32}$-proven `fp16_mul`).
  4. `fp16_fma(a, 1.0, c) === fp16_add(a, c)` across **all $2^{32}$ inputs** (`7.88s` `UNSAT`, formally linking `fp16_fma` to the $2^{32}$-proven `fp16_add`).
  - Plus exact arbitrary-precision `fractions.Fraction` testing across 3,571–3,572 targeted cancellation, intermediate overflow/underflow recovery, subnormal, tie-to-even, and special-value triples.

## Complete Circuit Table (with Reference FP32 Baseline Comparison)

All circuit counts are computed directly from `circuits/index.json` (`0` NOT gates and `0` dead gates in every circuit). Since neither Bristol Fashion nor `encryptogroup/ABY` publishes standalone `FP16`/`BF16`/`FMA` circuits, the reference column compares directly against measured `encryptogroup/ABY` status-free `FP32` circuits (`fp_nostatus_*_32.aby`, Demmler et al., ACM CCS 2015: `add 1,857 NL`, `mul 3,016 NL`, `div 5,395 NL`, `sqrt 2,455 NL`) to quantify the exact **3x–13.5x non-linear gate reduction** of native mixed-precision circuits over `FP32` emulation:

| Circuit | I/O Bits | `#AND` | `AD` | Total Gates | `GD` | Reference Baseline (`ABY FP32` NL) | Formal / Exhaustive Verification |
| --- | :---: | ---: | ---: | ---: | ---: | --- | --- |
| `fp16_add_min_and` | `32 -> 16` | **`402`** | **`70`** | `1,038` | `175` | ABY FP32 add: 1,857 NL (`4.62x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp16_add_min_ad` | `32 -> 16` | **`509`** | **`52`** | `1,129` | `94` | ABY FP32 add: 1,857 NL (`3.65x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp16_mul_min_and` | `32 -> 16` | **`650`** | **`79`** | `1,637` | `192` | ABY FP32 mul: 3,016 NL (`4.64x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp16_mul_min_ad` | `32 -> 16` | **`786`** | **`52`** | `1,776` | `95` | ABY FP32 mul: 3,016 NL (`3.84x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp16_div_min_and` | `32 -> 16` | **`697`** | **`196`** | `2,189` | `525` | ABY FP32 div: 5,395 NL (`7.74x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp16_div_min_ad` | `32 -> 16` | **`1,093`** | **`99`** | `2,594` | `195` | ABY FP32 div: 5,395 NL (`4.94x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp16_sqrt_min_and` | `16 -> 16` | **`272`** | **`95`** | `838` | `276` | ABY FP32 sqrt: 2,455 NL (`9.03x` smaller) | EXHAUSTIVE 2^16 (65,536/65,536) |
| `fp16_sqrt_min_ad` | `16 -> 16` | **`414`** | **`63`** | `983` | `130` | ABY FP32 sqrt: 2,455 NL (`5.93x` smaller) | EXHAUSTIVE 2^16 (65,536/65,536) |
| `fp16_to_fp32` | `16 -> 32` | **`106`** | **`10`** | `258` | `26` | First public zero-NOT SLP | EXHAUSTIVE 2^16 (65,536/65,536) |
| `fp32_to_fp16_min_and` | `32 -> 16` | **`228`** | **`49`** | `496` | `109` | First public zero-NOT SLP | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp32_to_fp16_min_ad` | `32 -> 16` | **`286`** | **`34`** | `550` | `51` | First public zero-NOT SLP | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `bf16_add_min_and` | `32 -> 16` | **`397`** | **`74`** | `1,009` | `186` | ABY FP32 add: 1,857 NL (`4.68x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `bf16_add_min_ad` | `32 -> 16` | **`513`** | **`54`** | `1,113` | `98` | ABY FP32 add: 1,857 NL (`3.62x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `bf16_mul_min_and` | `32 -> 16` | **`485`** | **`75`** | `1,204` | `177` | ABY FP32 mul: 3,016 NL (`6.22x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `bf16_mul_min_ad` | `32 -> 16` | **`626`** | **`50`** | `1,338` | `85` | ABY FP32 mul: 3,016 NL (`4.82x` smaller) | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `bf16_sqrt_min_and` | `16 -> 16` | **`181`** | **`58`** | `546` | `165` | ABY FP32 sqrt: 2,455 NL (`13.56x` smaller) | EXHAUSTIVE 2^16 (65,536/65,536) |
| `bf16_sqrt_min_ad` | `16 -> 16` | **`264`** | **`46`** | `624` | `92` | ABY FP32 sqrt: 2,455 NL (`9.30x` smaller) | EXHAUSTIVE 2^16 (65,536/65,536) |
| `fp32_to_bf16_min_and` | `32 -> 16` | **`72`** | **`21`** | `148` | `54` | First public zero-NOT SLP | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp32_to_bf16_min_ad` | `32 -> 16` | **`94`** | **`9`** | `156` | `13` | First public zero-NOT SLP | EXHAUSTIVE 2^32 (4,294,967,296/4,294,967,296) |
| `fp16_fma_min_and` | `48 -> 16` | **`1,370`** | **`144`** | `3,494` | `356` | Unfused ABY FP32 mul+add: 4,873 NL (`3.56x` smaller) | SAT miter UNSAT (2^48 eq + 2^32 mul/add) + 3,572 Fraction vecs |
| `fp16_fma_min_ad` | `48 -> 16` | **`1,686`** | **`95`** | `3,817` | `176` | Unfused ABY FP32 mul+add: 4,873 NL (`2.89x` smaller) | SAT miter UNSAT (2^48 eq + 2^32 mul/add) + 3,572 Fraction vecs |
| `bf16_fma_fp32_min_and` | `64 -> 32` | **`1,586`** | **`167`** | `4,051` | `422` | Unfused ABY FP32 mul+add: 4,873 NL (`3.07x` smaller) | SAT miter UNSAT (2^64 eq) + 3,571 Fraction vecs |
| `bf16_fma_fp32_min_ad` | `64 -> 32` | **`2,033`** | **`97`** | `4,519` | `175` | Unfused ABY FP32 mul+add: 4,873 NL (`2.40x` smaller) | SAT miter UNSAT (2^64 eq) + 3,571 Fraction vecs |

> **I/O convention:** LSB-first little-endian bit layout (`fraction` in low bits, biased `exponent` next, `sign` in MSB). Binary circuits concatenate `a || b`; ternary FMA circuits concatenate `a || b || c` (`x0..x15 = a`, `x16..x31 = b`, `x32..x47` or `x32..x63 = c`).

## Constructions and Attribution

> **Scope and attribution note:** While prior published Boolean circuit suites target `FP32` and `FP64` (Smart et al. Bristol Fashion `FP64`; Demmler et al. ABY `FP32`/`FP64`), and prior interactive 2PC PPML systems support `FP32` (`SecFloat`, Rathee et al., IEEE S&P 2022) and `bfloat16` training (`BEACON`, Rathee et al., USENIX Security 2023 / ePrint 2023/467), standalone zero-NOT `{AND, XOR, XNOR}` Boolean circuit netlists for `FP16`, `BF16`, mixed-precision conversions, and exact single-rounded `FP16`/`BF16->FP32` FMA have not previously been published as a unified exhaustively/SAT-verified benchmark archive. These circuits instantiate established floating-point and binary arithmetic methods—IEEE-754-2019 `roundTiesToEven` and `fusedMultiplyAdd`, Google/Intel `bfloat16`, divide-and-conquer `CLZ`, parallel masked-OR sticky right-shifting, prefix-AND single-level late-carry incrementers, Wallace carry-save trees (1964), Sklansky parallel-prefix adders (1960), pre-aligned restoring division, and growing-width triangular digit-by-digit binary square root with parity non-tie rounding—as concrete, machine-verified zero-NOT netlists.

## Verification

1. **Fast standalone Python exact rational verifier (`<2s`, zero dependencies, exhaustive $2^{16}$ + `Fraction` + negative mutation controls):**
```bash
python3 verify_fp16_bf16_fma.py
sha256sum -c SHA256SUMS
```
2. **Reproduce all 14 exhaustive $2^{32}$ proofs (`60,129,542,144` evaluations, ~3 min on 24 cores):**
```bash
gcc -O3 -march=native -fopenmp verify_exhaustive_2p32.c -o verify_exhaustive_2p32 -lm
./verify_exhaustive_2p32 fp16_add circuits/fp16_add_min_and_a402_ad70_g1038_gd175.slp
```
3. **Reproduce formal Tseitin SAT miters (requires `kissat` or `cadical`):**
```bash
python3 verify_sat_miter.py
```

## References

- IEEE, *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019 (including `binary16` and `fusedMultiplyAdd`).
- Intel Corporation, *BFLOAT16 – Hardware Numerics Definition*, White Paper, Nov. 2018; Google Cloud TPU `bfloat16` specification.
- D. Demmler, G. Dessouky, F. Koushanfar, A.-R. Sadeghi, T. Schneider, and S. Zeitouni, *Automated Synthesis of Optimized Circuits for Secure Computation*, ACM CCS 2015; ABY repository: [https://github.com/encryptogroup/ABY/tree/public/bin/circ](https://github.com/encryptogroup/ABY/tree/public/bin/circ).
- D. Rathee, A. Bhattacharya, R. Sharma, D. Gupta, N. Chandran, and A. Rastogi, *SecFloat: Accurate Floating-Point meets Secure 2-Party Computation*, IEEE S&P 2022.
- D. Rathee, D. Gupta, N. Chandran, and A. Rastogi, *Secure Floating-Point Training* (*BEACON*), USENIX Security 2023 (IACR ePrint 2023/467).
- P. Pullonen and S. Siim, *Combining Secret Sharing and Garbled Circuits for Efficient Private IEEE 754 Floating-Point Computations*, FC 2015 (IACR ePrint 2014/990).
- L. Bergerat, A. Boudi, Q. Bourgerie, I. Chillotti, D. Ligier, J.-B. Orfila, and S. Tap, *TFHE Gets Real: Homomorphic Floating-Point Arithmetic*, IACR TCHES 2025 (IACR ePrint 2025/257).
- C. S. Wallace (1964); J. Sklansky (1960); M. D. Ercegovac and T. Lang, *Digital Arithmetic* (2004).

## License

MIT License — see [LICENSE](LICENSE).
