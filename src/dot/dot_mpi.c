#include <mpi.h>
#include "dot_common.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    DotConfig cfg;
    int parse_rc = 0;
    if (rank == 0) {
        parse_rc = dot_parse_cli(argc, argv, &cfg, "mpi");
    }
    MPI_Bcast(&parse_rc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (parse_rc != 0) {
        MPI_Finalize();
        return (parse_rc > 0) ? 0 : 1;
    }

    int64_t n_bcast = cfg.n;
    int pat_bcast = (int)cfg.pattern;
    int rep_kernel_bcast = cfg.repeat_kernel;
    MPI_Bcast(&n_bcast, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&pat_bcast, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&rep_kernel_bcast, 1, MPI_INT, 0, MPI_COMM_WORLD);

    DotPattern pat = (DotPattern)pat_bcast;
    int64_t base = n_bcast / size;
    int64_t rem = n_bcast % size;
    int64_t local_n = base + (rank < rem ? 1 : 0);
    int64_t offset = (int64_t)rank * base + (rank < rem ? rank : rem);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    double t0 = MPI_Wtime();
    double *a = dot_alloc_aligned((size_t)local_n);
    double *b = dot_alloc_aligned((size_t)local_n);
    int alloc_ok = (a != NULL && b != NULL) ? 1 : 0;
    int all_alloc_ok = 0;
    MPI_Allreduce(&alloc_ok, &all_alloc_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all_alloc_ok) {
        if (rank == 0) {
            fprintf(stderr, "Allocation failed across ranks for N=%lld\n",
                    (long long)n_bcast);
        }
        dot_free_aligned(a);
        dot_free_aligned(b);
        MPI_Finalize();
        return 1;
    }
    for (int64_t i = 0; i < local_n; i++) {
        int64_t g = offset + i;
        a[i] = dot_val_a(g, pat);
        b[i] = dot_val_b(g, pat);
    }
    double t_init_local = MPI_Wtime() - t0;

    MPI_Barrier(MPI_COMM_WORLD);

    volatile double sink = 0.0;
    double global_sum = 0.0;
    double t_compute_acc = 0.0;
    double t_comm_acc = 0.0;

    for (int r = 0; r < rep_kernel_bcast; r++) {
        double tc0 = MPI_Wtime();
        double local_s = 0.0;
        for (int64_t i = 0; i < local_n; i++) {
            local_s += a[i] * b[i];
        }
        double tc1 = MPI_Wtime();
        t_compute_acc += (tc1 - tc0);

        double tm0 = MPI_Wtime();
        double reduced = 0.0;
        MPI_Reduce(&local_s, &reduced, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        double tm1 = MPI_Wtime();
        t_comm_acc += (tm1 - tm0);

        if (rank == 0) {
            global_sum = reduced;
        }
        sink += local_s;
    }
    (void)sink;

    double t_compute_local = t_compute_acc / (double)rep_kernel_bcast;
    double t_comm_local = t_comm_acc / (double)rep_kernel_bcast;
    double t_total_local = MPI_Wtime() - t_start;

    double t_init = 0.0, t_compute = 0.0, t_comm = 0.0, t_total = 0.0;
    MPI_Reduce(&t_init_local, &t_init, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_compute_local, &t_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm_local, &t_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total_local, &t_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int write_rc = 0;
    if (rank == 0) {
        write_rc = dot_append_json(cfg.out, "dot_mpi", &cfg, size, global_sum,
                                   t_init, t_compute, t_comm, t_total);
    }

    dot_free_aligned(a);
    dot_free_aligned(b);
    MPI_Finalize();
    return (write_rc == 0) ? 0 : 1;
}
