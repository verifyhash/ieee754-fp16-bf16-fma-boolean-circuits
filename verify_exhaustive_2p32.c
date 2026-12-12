/* Standalone OpenMP 64-bit bitsliced exhaustive 2^32 verifier for 32-bit FP16/BF16 circuits.
 * Build: gcc -O3 -march=native -fopenmp verify_exhaustive_2p32.c -o verify_exhaustive_2p32 -lm
 * Usage: ./verify_exhaustive_2p32 <op> <circuits/file.slp>
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

typedef struct { uint8_t op; int32_t a, b, out; } Gate;

static inline uint16_t dbl_to_fp16_rne(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    uint16_t sign = (uint16_t)((u >> 63) << 15);
    int exp = (int)((u >> 52) & 0x7FF) - 1023;
    uint64_t frac = u & ((1ULL << 52) - 1);
    if (((u >> 52) & 0x7FF) == 0x7FF) {
        return frac ? 0x7E00 : (uint16_t)(sign | 0x7C00);
    }
    if (exp == -1023 && frac == 0) return sign;
    uint64_t sig = (1ULL << 52) | frac; // normalized double
    if (exp > 15) return (uint16_t)(sign | 0x7C00);
    if (exp >= -14) {
        // Normal fp16: shift right by 42 bits (52 - 10 = 42)
        uint64_t q = sig >> 42;
        uint64_t rem = sig & ((1ULL << 42) - 1);
        uint64_t half = 1ULL << 41;
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q >= (1ULL << 11)) { q >>= 1; exp++; }
        if (exp > 15) return (uint16_t)(sign | 0x7C00);
        return (uint16_t)(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)(q & 0x3FF));
    }
    // Subnormal fp16: quantum is 2^-24, sig is in [2^52, 2^53) * 2^(exp - 52)
    // Right shift amount = (-14 - exp) + 42 = 28 - exp
    int sh = 28 - exp;
    if (sh > 54) return sign;
    uint64_t q = (sh >= 64) ? 0 : (sig >> sh);
    uint64_t mask = (sh >= 64) ? ~0ULL : ((1ULL << sh) - 1);
    uint64_t rem = sig & mask;
    uint64_t half = 1ULL << (sh - 1);
    if (rem > half || (rem == half && (q & 1))) q++;
    if (q >= (1ULL << 10)) return (uint16_t)(sign | (1U << 10)); // smallest normal
    return (uint16_t)(sign | (uint16_t)q);
}

static inline uint16_t dbl_to_bf16_rne(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    uint16_t sign = (uint16_t)((u >> 63) << 15);
    int exp = (int)((u >> 52) & 0x7FF) - 1023;
    uint64_t frac = u & ((1ULL << 52) - 1);
    if (((u >> 52) & 0x7FF) == 0x7FF) {
        return frac ? 0x7FC0 : (uint16_t)(sign | 0x7F80);
    }
    if (exp == -1023 && frac == 0) return sign;
    uint64_t sig = (1ULL << 52) | frac;
    if (exp > 127) return (uint16_t)(sign | 0x7F80);
    if (exp >= -126) {
        // Normal bf16: shift right by 45 bits (52 - 7 = 45)
        uint64_t q = sig >> 45;
        uint64_t rem = sig & ((1ULL << 45) - 1);
        uint64_t half = 1ULL << 44;
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q >= (1ULL << 8)) { q >>= 1; exp++; }
        if (exp > 127) return (uint16_t)(sign | 0x7F80);
        return (uint16_t)(sign | ((uint16_t)(exp + 127) << 7) | (uint16_t)(q & 0x7F));
    }
    // Subnormal bf16: quantum is 2^-133 -> sh = (-126 - exp) + 45 = -81 - exp
    int sh = -81 - exp;
    if (sh > 54) return sign;
    uint64_t q = sig >> sh;
    uint64_t rem = sig & ((1ULL << sh) - 1);
    uint64_t half = 1ULL << (sh - 1);
    if (rem > half || (rem == half && (q & 1))) q++;
    if (q >= (1ULL << 7)) return (uint16_t)(sign | (1U << 7));
    return (uint16_t)(sign | (uint16_t)q);
}

static inline uint16_t u32_to_fp16_rne(uint32_t u) {
    uint16_t sign = (uint16_t)((u >> 31) << 15);
    uint32_t exp32 = (u >> 23) & 0xFF;
    uint32_t frac32 = u & 0x7FFFFF;
    if (exp32 == 0xFF) return frac32 ? 0x7E00 : (uint16_t)(sign | 0x7C00);
    if (exp32 == 0) return sign; // fp32 zero or subnormal (< 2^-126 << 2^-25) -> +-0
    int exp = (int)exp32 - 127;
    uint32_t sig = (1U << 23) | frac32;
    if (exp > 15) return (uint16_t)(sign | 0x7C00);
    if (exp >= -14) {
        uint32_t q = sig >> 13;
        uint32_t rem = sig & ((1U << 13) - 1);
        uint32_t half = 1U << 12;
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q >= (1U << 11)) { q >>= 1; exp++; }
        if (exp > 15) return (uint16_t)(sign | 0x7C00);
        return (uint16_t)(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)(q & 0x3FF));
    }
    int sh = -1 - exp; // (-14 - exp) + 13
    if (sh > 25) return sign;
    uint32_t q = sig >> sh;
    uint32_t rem = sig & ((1U << sh) - 1);
    uint32_t half = 1U << (sh - 1);
    if (rem > half || (rem == half && (q & 1))) q++;
    if (q >= (1U << 10)) return (uint16_t)(sign | (1U << 10));
    return (uint16_t)(sign | (uint16_t)q);
}

static inline uint16_t u32_to_bf16_rne(uint32_t u) {
    uint32_t exp32 = (u >> 23) & 0xFF;
    uint32_t frac32 = u & 0x7FFFFF;
    if (exp32 == 0xFF) return frac32 ? 0x7FC0 : (uint16_t)(u >> 16);
    if (exp32 == 0 && frac32 == 0) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1U;
    uint32_t round_bias = 0x7FFFU + lsb;
    return (uint16_t)((u + round_bias) >> 16);
}

static double fp16_tbl[65536];
static double bf16_tbl[65536];
static uint8_t fp16_kind[65536]; // 0=fin, 1=zero, 2=inf, 3=nan
static uint8_t bf16_kind[65536];

static void init_tables(void) {
    for (uint32_t u = 0; u < 65536; u++) {
        int s = (u >> 15) & 1;
        int e = (u >> 10) & 31;
        int f = u & 1023;
        if (e == 31) {
            fp16_kind[u] = f ? 3 : 2;
            fp16_tbl[u] = f ? NAN : (s ? -INFINITY : INFINITY);
        } else if (e == 0) {
            fp16_kind[u] = (f == 0) ? 1 : 0;
            double v = ldexp((double)f, -24);
            fp16_tbl[u] = s ? -v : v;
        } else {
            fp16_kind[u] = 0;
            double v = ldexp((double)(1024 + f), e - 25);
            fp16_tbl[u] = s ? -v : v;
        }
        int bs = (u >> 15) & 1;
        int be = (u >> 7) & 255;
        int bf = u & 127;
        if (be == 255) {
            bf16_kind[u] = bf ? 3 : 2;
            bf16_tbl[u] = bf ? NAN : (bs ? -INFINITY : INFINITY);
        } else if (be == 0) {
            bf16_kind[u] = (bf == 0) ? 1 : 0;
            double v = ldexp((double)bf, -133);
            bf16_tbl[u] = bs ? -v : v;
        } else {
            bf16_kind[u] = 0;
            double v = ldexp((double)(128 + bf), be - 134);
            bf16_tbl[u] = bs ? -v : v;
        }
    }
}

static inline uint16_t ref_fp16_add(uint16_t a, uint16_t b) {
    uint8_t ka = fp16_kind[a], kb = fp16_kind[b];
    if (ka == 3 || kb == 3) return 0x7E00;
    if (ka == 2 && kb == 2) return ((a ^ b) & 0x8000) ? 0x7E00 : a;
    if (ka == 2) return a;
    if (kb == 2) return b;
    if (ka == 1 && kb == 1) return (a & b) & 0x8000;
    double r = fp16_tbl[a] + fp16_tbl[b];
    if (r == 0.0) return 0x0000;
    return dbl_to_fp16_rne(r);
}

static inline uint16_t ref_fp16_mul(uint16_t a, uint16_t b) {
    uint8_t ka = fp16_kind[a], kb = fp16_kind[b];
    uint16_t s = (a ^ b) & 0x8000;
    if (ka == 3 || kb == 3) return 0x7E00;
    if ((ka == 2 && kb == 1) || (kb == 2 && ka == 1)) return 0x7E00;
    if (ka == 2 || kb == 2) return (uint16_t)(s | 0x7C00);
    if (ka == 1 || kb == 1) return s;
    return dbl_to_fp16_rne(fp16_tbl[a] * fp16_tbl[b]);
}

static inline uint16_t ref_fp16_div(uint16_t a, uint16_t b) {
    uint8_t ka = fp16_kind[a], kb = fp16_kind[b];
    uint16_t s = (a ^ b) & 0x8000;
    if (ka == 3 || kb == 3) return 0x7E00;
    if ((ka == 1 && kb == 1) || (ka == 2 && kb == 2)) return 0x7E00;
    if (ka == 2 || kb == 1) return (uint16_t)(s | 0x7C00);
    if (ka == 1 || kb == 2) return s;
    return dbl_to_fp16_rne(fp16_tbl[a] / fp16_tbl[b]);
}

static inline uint16_t ref_bf16_add(uint16_t a, uint16_t b) {
    uint8_t ka = bf16_kind[a], kb = bf16_kind[b];
    if (ka == 3 || kb == 3) return 0x7FC0;
    if (ka == 2 && kb == 2) return ((a ^ b) & 0x8000) ? 0x7FC0 : a;
    if (ka == 2) return a;
    if (kb == 2) return b;
    if (ka == 1 && kb == 1) return (a & b) & 0x8000;
    double r = bf16_tbl[a] + bf16_tbl[b];
    if (r == 0.0) return 0x0000;
    return dbl_to_bf16_rne(r);
}

static inline uint16_t ref_bf16_mul(uint16_t a, uint16_t b) {
    uint8_t ka = bf16_kind[a], kb = bf16_kind[b];
    uint16_t s = (a ^ b) & 0x8000;
    if (ka == 3 || kb == 3) return 0x7FC0;
    if ((ka == 2 && kb == 1) || (kb == 2 && ka == 1)) return 0x7FC0;
    if (ka == 2 || kb == 2) return (uint16_t)(s | 0x7F80);
    if (ka == 1 || kb == 1) return s;
    return dbl_to_bf16_rne(bf16_tbl[a] * bf16_tbl[b]);
}

static int parse_slp(const char *path, Gate **out_gates, int *n_gates, int *n_wires, int out_w[16]) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    // Wire names are x0..x31, t0..tK, y0..y15. Map via linear table of strings or direct parse!
    int cap = 4096, ng = 0;
    Gate *gs = (Gate *)malloc((size_t)cap * sizeof(Gate));
    // Hash/simple map for wire names: x0..31 -> 0..31, y0..15 -> 32..47, tK -> 48+K!
    char line[256];
    int max_w = 48;
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') continue;
        if (strncmp(p, "Inputs:", 7) == 0 || strncmp(p, "Outputs:", 8) == 0) continue;
        char op[16], o[32], a[32], b[32];
        if (sscanf(p, "%15s %31s %31s %31s", op, o, a, b) != 4) continue;
        uint8_t opc = (op[0] == 'A') ? 0 : (op[1] == 'O' ? 1 : 2); // 0=AND, 1=XOR, 2=XNOR
        int id[3];
        char *names[3] = {o, a, b};
        for (int k = 0; k < 3; k++) {
            char c = names[k][0];
            int idx = atoi(names[k] + 1);
            if (c == 'x') id[k] = idx;
            else if (c == 'y') id[k] = 32 + idx;
            else id[k] = 48 + idx;
            if (id[k] + 1 > max_w) max_w = id[k] + 1;
        }
        if (ng >= cap) { cap *= 2; gs = (Gate *)realloc(gs, (size_t)cap * sizeof(Gate)); }
        gs[ng++] = (Gate){opc, id[1], id[2], id[0]};
    }
    fclose(f);
    for (int i = 0; i < 16; i++) out_w[i] = 32 + i;
    *out_gates = gs;
    *n_gates = ng;
    *n_wires = max_w;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <op> <slp_path>\n", argv[0]); return 2; }
    init_tables();
    const char *opname = argv[1];
    const char *path = argv[2];
    int op_id = -1;
    if (strcmp(opname, "fp16_add") == 0) op_id = 0;
    else if (strcmp(opname, "fp16_mul") == 0) op_id = 1;
    else if (strcmp(opname, "fp16_div") == 0) op_id = 2;
    else if (strcmp(opname, "bf16_add") == 0) op_id = 3;
    else if (strcmp(opname, "bf16_mul") == 0) op_id = 4;
    else if (strcmp(opname, "fp32_to_fp16") == 0) op_id = 5;
    else if (strcmp(opname, "fp32_to_bf16") == 0) op_id = 6;
    else { fprintf(stderr, "Unknown op %s\n", opname); return 2; }

    Gate *gates = NULL;
    int ng = 0, nw = 0, out_w[16];
    if (parse_slp(path, &gates, &ng, &nw, out_w) != 0) {
        fprintf(stderr, "Failed to parse %s\n", path);
        return 2;
    }

    // Precompute low-6-bit bitplane patterns for j = 0..63!
    uint64_t pat6[6];
    for (int bit = 0; bit < 6; bit++) {
        uint64_t m = 0;
        for (int j = 0; j < 64; j++) if ((j >> bit) & 1) m |= (1ULL << j);
        pat6[bit] = m;
    }

    volatile int fail = 0;
    uint64_t fail_in = 0;
    uint16_t fail_got = 0, fail_exp = 0;

    double t0 = omp_get_wtime();

    #pragma omp parallel
    {
        uint64_t *w = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        #pragma omp for schedule(static)
        for (uint64_t hi = 0; hi < (1ULL << 26); hi++) {
            if (fail) continue;
            uint32_t base = (uint32_t)(hi << 6);
            for (int b = 0; b < 6; b++) w[b] = pat6[b];
            for (int b = 6; b < 32; b++) w[b] = ((base >> b) & 1U) ? ~0ULL : 0ULL;

            for (int g = 0; g < ng; g++) {
                uint64_t va = w[gates[g].a], vb = w[gates[g].b];
                uint8_t op = gates[g].op;
                w[gates[g].out] = (op == 0) ? (va & vb) : ((op == 1) ? (va ^ vb) : ~(va ^ vb));
            }

            // Compute expected 16-bit outputs for the 64 inputs base..base+63 and pack into 16 bitplanes!
            uint64_t exp_p[16] = {0};
            for (uint32_t j = 0; j < 64; j++) {
                uint32_t x = base + j;
                uint16_t e;
                uint16_t a = (uint16_t)(x & 0xFFFFU), b = (uint16_t)(x >> 16);
                if (op_id == 0) e = ref_fp16_add(a, b);
                else if (op_id == 1) e = ref_fp16_mul(a, b);
                else if (op_id == 2) e = ref_fp16_div(a, b);
                else if (op_id == 3) e = ref_bf16_add(a, b);
                else if (op_id == 4) e = ref_bf16_mul(a, b);
                else if (op_id == 5) e = u32_to_fp16_rne(x);
                else e = u32_to_bf16_rne(x);
                uint64_t jm = 1ULL << j;
                for (int k = 0; k < 16; k++) if ((e >> k) & 1) exp_p[k] |= jm;
            }
            uint64_t diff = 0;
            for (int k = 0; k < 16; k++) diff |= (w[out_w[k]] ^ exp_p[k]);
            if (diff) {
                int j = __builtin_ctzll(diff);
                uint16_t gval = 0, eval = 0;
                for (int k = 0; k < 16; k++) {
                    if ((w[out_w[k]] >> j) & 1) gval |= (uint16_t)(1U << k);
                    if ((exp_p[k] >> j) & 1) eval |= (uint16_t)(1U << k);
                }
                #pragma omp critical
                {
                    if (!fail) {
                        fail = 1;
                        fail_in = (uint64_t)(base + (uint32_t)j);
                        fail_got = gval;
                        fail_exp = eval;
                    }
                }
            }
        }
        free(w);
    }

    double dt = omp_get_wtime() - t0;
    free(gates);
    if (fail) {
        printf("[FAIL] %s | in=0x%08llx got=0x%04x exp=0x%04x (%.2fs)\n",
               path, (unsigned long long)fail_in, fail_got, fail_exp, dt);
        return 1;
    }
    printf("[EXHAUSTIVE 2^32 PASS] 4,294,967,296/4,294,967,296 exact (%.2fs) | %s\n", dt, path);
    return 0;
}
