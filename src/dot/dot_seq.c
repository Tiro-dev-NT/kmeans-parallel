#include "dot_common.h"

int main(int argc, char **argv) {
    DotConfig cfg;
    int rc = dot_parse_cli(argc, argv, &cfg, "seq");
    if (rc != 0) {
        return (rc > 0) ? 0 : 1;
    }

    double t_start = dot_now_sec();

    double t0 = dot_now_sec();
    double *a = dot_alloc_aligned((size_t)cfg.n);
    double *b = dot_alloc_aligned((size_t)cfg.n);
    if (!a || !b) {
        fprintf(stderr, "Allocation failed for N=%lld\n", (long long)cfg.n);
        dot_free_aligned(a);
        dot_free_aligned(b);
        return 1;
    }
    for (int64_t i = 0; i < cfg.n; i++) {
        a[i] = dot_val_a(i, cfg.pattern);
        b[i] = dot_val_b(i, cfg.pattern);
    }
    double t_init = dot_now_sec() - t0;

    volatile double sink = 0.0;
    double result = 0.0;
    double t1 = dot_now_sec();
    for (int r = 0; r < cfg.repeat_kernel; r++) {
        double s = 0.0;
        for (int64_t i = 0; i < cfg.n; i++) {
            s += a[i] * b[i];
        }
        result = s;
        sink += s;
    }
    double t_compute = (dot_now_sec() - t1) / (double)cfg.repeat_kernel;
    (void)sink;

    double t_total = dot_now_sec() - t_start;

    int write_rc = dot_append_json(cfg.out, "dot_seq", &cfg, 1, result,
                                   t_init, t_compute, 0.0, t_total);

    dot_free_aligned(a);
    dot_free_aligned(b);
    return (write_rc == 0) ? 0 : 1;
}
