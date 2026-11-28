#include <omp.h>
#include "dot_common.h"

static inline double omp_wall_sec(void) {
#ifdef _WIN32
    return dot_now_sec();
#else
    return omp_get_wtime();
#endif
}

int main(int argc, char **argv) {
    DotConfig cfg;
    int rc = dot_parse_cli(argc, argv, &cfg, "reduction");
    if (rc != 0) {
        return (rc > 0) ? 0 : 1;
    }

    int is_reduction = (strcmp(cfg.variant, "reduction") == 0);
    int is_atomic = (strcmp(cfg.variant, "atomic") == 0);
    int is_critical = (strcmp(cfg.variant, "critical") == 0);
    if (!is_reduction && !is_atomic && !is_critical) {
        fprintf(stderr, "Unknown OpenMP dot variant: %s (expected reduction|atomic|critical)\n",
                cfg.variant);
        return 1;
    }

    omp_set_num_threads(cfg.threads);
    double t_start = omp_wall_sec();

    double t0 = omp_wall_sec();
    double *a = dot_alloc_aligned((size_t)cfg.n);
    double *b = dot_alloc_aligned((size_t)cfg.n);
    if (!a || !b) {
        fprintf(stderr, "Allocation failed for N=%lld\n", (long long)cfg.n);
        dot_free_aligned(a);
        dot_free_aligned(b);
        return 1;
    }

    /* First-touch parallel initialization aligned with static compute schedule */
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < cfg.n; i++) {
        a[i] = dot_val_a(i, cfg.pattern);
        b[i] = dot_val_b(i, cfg.pattern);
    }
    double t_init = omp_wall_sec() - t0;

    volatile double sink = 0.0;
    double result = 0.0;
    double t1 = omp_wall_sec();

    for (int r = 0; r < cfg.repeat_kernel; r++) {
        double s = 0.0;
        if (is_reduction) {
            #pragma omp parallel for simd reduction(+:s) schedule(static)
            for (int64_t i = 0; i < cfg.n; i++) {
                s += a[i] * b[i];
            }
        } else if (is_atomic) {
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < cfg.n; i++) {
                double prod = a[i] * b[i];
                #pragma omp atomic
                s += prod;
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < cfg.n; i++) {
                double prod = a[i] * b[i];
                #pragma omp critical
                {
                    s += prod;
                }
            }
        }
        result = s;
        sink += s;
    }

    double t_compute = (omp_wall_sec() - t1) / (double)cfg.repeat_kernel;
    (void)sink;
    double t_total = omp_wall_sec() - t_start;

    int write_rc = dot_append_json(cfg.out, "dot_omp", &cfg, cfg.threads,
                                   result, t_init, t_compute, 0.0, t_total);

    dot_free_aligned(a);
    dot_free_aligned(b);
    return (write_rc == 0) ? 0 : 1;
}
