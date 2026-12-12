#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/init.h"

/* splitmix64: 64-bit state, same sequence on every machine for the same seed. */
static uint64_t next_u64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
/* Uniform double in [0, 1) from the top 53 bits. */
static double next_01(uint64_t *s) {
    return (double)(next_u64(s) >> 11) * 0x1.0p-53;
}

static double dist2(const double *a, const double *b, int d) {
    double s = 0.0;
    for (int j = 0; j < d; j++) { double t = a[j] - b[j]; s += t * t; }
    return s;
}

static int init_random(const Dataset *ds, int k, uint64_t *s, double *mu) {
    int64_t *pick = malloc((size_t)k * sizeof *pick);
    if (!pick) return -1;
    for (int c = 0; c < k; c++) {
        int64_t i; int dup;
        do {                                      /* redraw if the index was already taken */
            i = (int64_t)(next_u64(s) % (uint64_t)ds->n);
            dup = 0;
            for (int q = 0; q < c; q++) if (pick[q] == i) dup = 1;
        } while (dup);
        pick[c] = i;
        memcpy(mu + (size_t)c * ds->d, ds->x + (size_t)i * ds->d, (size_t)ds->d * sizeof(double));
    }
    free(pick);
    return 0;
}

static int init_kmeanspp(const Dataset *ds, int k, uint64_t *s, double *mu) {
    const int64_t n = ds->n; const int d = ds->d;
    double *D = malloc((size_t)n * sizeof *D);   /* D[i] = squared distance to the nearest chosen centroid */
    if (!D) return -1;
    int64_t i0 = (int64_t)(next_u64(s) % (uint64_t)n);
    memcpy(mu, ds->x + (size_t)i0 * d, (size_t)d * sizeof(double));
    for (int64_t i = 0; i < n; i++) D[i] = dist2(ds->x + (size_t)i * d, mu, d);

    for (int c = 1; c < k; c++) {
        double total = 0.0;
        for (int64_t i = 0; i < n; i++) total += D[i];
        int64_t pick = -1;
        if (total > 0.0) {
            double r = next_01(s) * total, cum = 0.0;
            for (int64_t i = 0; i < n; i++) {
                cum += D[i];
                if (cum > r) { pick = i; break; }
            }
            if (pick < 0)                              /* rounding: take the last point with D > 0 */
                for (int64_t i = n - 1; i >= 0 && pick < 0; i--) if (D[i] > 0.0) pick = i;
        } else {
            pick = (int64_t)(next_u64(s) % (uint64_t)n); /* all points sit on centroids: pick uniformly */
        }
        double *mc = mu + (size_t)c * d;
        memcpy(mc, ds->x + (size_t)pick * d, (size_t)d * sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            double t = dist2(ds->x + (size_t)i * d, mc, d);
            if (t < D[i]) D[i] = t;
        }
    }
    free(D);
    return 0;
}

static int init_from_file(const char *path, int k, int d, double *mu) {
    if (!path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int32_t kf, df;
    size_t cnt = (size_t)k * (size_t)d;
    int ok = fread(&kf, sizeof kf, 1, f) == 1 && fread(&df, sizeof df, 1, f) == 1
          && kf == k && df == d
          && fread(mu, sizeof(double), cnt, f) == cnt;
    fclose(f);
    return ok ? 0 : -1;
}

int init_centroids(const Dataset *ds, int k, InitMethod m, uint64_t seed,
                   const char *init_file, double *centroids) {
    if (!ds || !centroids || k < 1) return -1;
    if (m == INIT_FILE) return init_from_file(init_file, k, ds->d, centroids);
    if (ds->n < k) return -1;                     /* not enough points for k distinct picks */
    uint64_t s = seed;
    if (m == INIT_RANDOM)   return init_random(ds, k, &s, centroids);
    if (m == INIT_KMEANSPP) return init_kmeanspp(ds, k, &s, centroids);
    return -1;
}
