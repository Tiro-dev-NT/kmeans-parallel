#ifndef DOT_COMMON_H
#define DOT_COMMON_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#else
#include <time.h>
#endif

typedef enum {
    DOT_PATTERN_VERIFY = 0,
    DOT_PATTERN_SYNTH = 1
} DotPattern;

typedef struct {
    int64_t n;
    int threads;
    int repeat_kernel;
    int rep;
    DotPattern pattern;
    const char *variant;
    const char *out;
} DotConfig;

static inline double dot_now_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

/* Allocates 64-byte aligned buffer without pre-touching pages (preserves first-touch). */
static inline double *dot_alloc_aligned(size_t count) {
    size_t bytes = count * sizeof(double);
    if (bytes == 0) {
        bytes = 64;
    } else {
        bytes = ((bytes + 63) / 64) * 64;
    }
#ifdef _WIN32
    return (double *)_aligned_malloc(bytes, 64);
#else
    return (double *)aligned_alloc(64, bytes);
#endif
}

static inline void dot_free_aligned(void *ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline double dot_val_a(int64_t i, DotPattern pat) {
    if (pat == DOT_PATTERN_VERIFY) {
        return 1.0;
    }
    return 1.0 + (double)(i % 97) * 0.01;
}

static inline double dot_val_b(int64_t i, DotPattern pat) {
    if (pat == DOT_PATTERN_VERIFY) {
        return (double)i;
    }
    return 1.0 / (1.0 + (double)(i % 53));
}

/*
 * 8-way unrolled accumulator so single-core sequential/MPI baselines exploit
 * hardware FMA/ILP parity with OpenMP `#pragma omp simd reduction`.
 */
static inline double dot_kernel_unrolled(const double *a, const double *b, int64_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    double tail = 0.0;
    for (; i < n; i++) {
        tail += a[i] * b[i];
    }
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail;
}

static inline const char *dot_pattern_name(DotPattern pat) {
    return (pat == DOT_PATTERN_VERIFY) ? "verify" : "synth";
}

static inline int dot_parse_cli(int argc, char **argv, DotConfig *cfg,
                                const char *default_variant) {
    cfg->n = 1000000;
    cfg->threads = 1;
    cfg->repeat_kernel = 1;
    cfg->rep = 0;
    cfg->pattern = DOT_PATTERN_VERIFY;
    cfg->variant = default_variant;
    cfg->out = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr,
                    "Usage: %s [--n N] [--threads P] [--variant V] "
                    "[--pattern verify|synth] [--repeat-kernel R] [--rep K] [--out PATH]\n",
                    argv[0]);
            return 1;
        } else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            cfg->n = (int64_t)strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg->threads = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--repeat-kernel") == 0 && i + 1 < argc) {
            cfg->repeat_kernel = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--rep") == 0 && i + 1 < argc) {
            cfg->rep = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--variant") == 0 && i + 1 < argc) {
            cfg->variant = argv[++i];
        } else if (strcmp(argv[i], "--pattern") == 0 && i + 1 < argc) {
            const char *p = argv[++i];
            if (strcmp(p, "verify") == 0) {
                cfg->pattern = DOT_PATTERN_VERIFY;
            } else if (strcmp(p, "synth") == 0) {
                cfg->pattern = DOT_PATTERN_SYNTH;
            } else {
                fprintf(stderr, "Unknown pattern: %s\n", p);
                return -1;
            }
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            cfg->out = argv[++i];
        } else {
            fprintf(stderr, "Invalid or incomplete argument: %s\n", argv[i]);
            return -1;
        }
    }

    if (cfg->n < 0 || cfg->threads < 1 || cfg->repeat_kernel < 1) {
        fprintf(stderr, "Invalid numeric parameter (n>=0, threads>=1, repeat-kernel>=1)\n");
        return -1;
    }
    return 0;
}

static inline int dot_append_json(const char *path, const char *impl,
                                  const DotConfig *cfg, int p_used,
                                  double result, double t_init,
                                  double t_compute, double t_comm,
                                  double t_total) {
    FILE *f = stdout;
    int close_file = 0;
    if (path != NULL && strcmp(path, "-") != 0) {
        f = fopen(path, "a");
        if (!f) {
            perror(path);
            return -1;
        }
        close_file = 1;
    }
    fprintf(f,
            "{\"impl\":\"%s\",\"variant\":\"%s\",\"N\":%lld,\"p\":%d,"
            "\"pattern\":\"%s\",\"repeat_kernel\":%d,\"rep\":%d,"
            "\"result\":%.15g,\"t_init\":%.9f,\"t_compute\":%.9f,"
            "\"t_comm\":%.9f,\"t_total\":%.9f}\n",
            impl, cfg->variant, (long long)cfg->n, p_used,
            dot_pattern_name(cfg->pattern), cfg->repeat_kernel, cfg->rep,
            result, t_init, t_compute, t_comm, t_total);
    if (close_file) {
        fclose(f);
    }
    return 0;
}

#endif /* DOT_COMMON_H */
