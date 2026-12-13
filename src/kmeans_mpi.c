#include <float.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/cli.h"
#include "common/dataset.h"
#include "common/init.h"
#include "common/kmeans.h"
#include "common/result.h"
#include "common/timer.h"

int kmeans_run(const Dataset *ds, const Config *cfg,
               double *centroids, int32_t *labels, double *sse, Timing *t) {
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int64_t local_n = ds->n;
    const int32_t d = ds->d;
    const int k = cfg->k;
    const size_t kd = (size_t)k * (size_t)d;
    const int reduce_len = k * d + k + 1;

    double *reduce_buf = alloc_aligned_doubles((size_t)reduce_len);
    double *new_centroids = alloc_aligned_doubles(kd > 0 ? kd : 1);
    int32_t *work_labels = labels;
    int own_labels = 0;

    if (!cfg->fuse && work_labels == NULL && local_n > 0) {
        work_labels = (int32_t *)malloc((size_t)local_n * sizeof(int32_t));
        own_labels = 1;
    }

    if (!reduce_buf || !new_centroids || (!cfg->fuse && local_n > 0 && !work_labels)) {
        free_aligned(reduce_buf);
        free_aligned(new_centroids);
        if (own_labels) {
            free(work_labels);
        }
        return -1;
    }

    double t_assign_local = 0.0;
    double t_update_local = 0.0;
    double t_comm_local = 0.0;
    double final_sse = 0.0;
    int iters = 0;

    MPI_Barrier(MPI_COMM_WORLD);

    for (int it = 0; it < cfg->max_iter; it++) {
        memset(reduce_buf, 0, (size_t)reduce_len * sizeof(double));
        double *local_sum = reduce_buf;
        double *local_count = reduce_buf + kd;
        double local_sse = 0.0;

        if (cfg->fuse) {
            double t0 = MPI_Wtime();
            for (int64_t i = 0; i < local_n; i++) {
                const double *xi = ds->x + (size_t)i * (size_t)d;
                int best_c = 0;
                double best_dist = DBL_MAX;

                for (int c = 0; c < k; c++) {
                    const double *mc = centroids + (size_t)c * (size_t)d;
                    double dist = 0.0;
                    #pragma omp simd reduction(+:dist)   /* same SIMD sum as kmeans_omp.c (-fopenmp-simd) */
                    for (int32_t j = 0; j < d; j++) {
                        double diff = xi[j] - mc[j];
                        dist += diff * diff;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }

                if (work_labels) {
                    work_labels[i] = (int32_t)best_c;
                }
                local_sse += best_dist;
                double *sc = local_sum + (size_t)best_c * (size_t)d;
                for (int32_t j = 0; j < d; j++) {
                    sc[j] += xi[j];
                }
                local_count[best_c] += 1.0;
            }
            t_assign_local += MPI_Wtime() - t0;
        } else {
            double t0 = MPI_Wtime();
            for (int64_t i = 0; i < local_n; i++) {
                const double *xi = ds->x + (size_t)i * (size_t)d;
                int best_c = 0;
                double best_dist = DBL_MAX;

                for (int c = 0; c < k; c++) {
                    const double *mc = centroids + (size_t)c * (size_t)d;
                    double dist = 0.0;
                    #pragma omp simd reduction(+:dist)   /* same SIMD sum as kmeans_omp.c (-fopenmp-simd) */
                    for (int32_t j = 0; j < d; j++) {
                        double diff = xi[j] - mc[j];
                        dist += diff * diff;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }
                work_labels[i] = (int32_t)best_c;
                local_sse += best_dist;
            }
            double t1 = MPI_Wtime();
            t_assign_local += t1 - t0;

            for (int64_t i = 0; i < local_n; i++) {
                const double *xi = ds->x + (size_t)i * (size_t)d;
                int c = work_labels[i];
                double *sc = local_sum + (size_t)c * (size_t)d;
                for (int32_t j = 0; j < d; j++) {
                    sc[j] += xi[j];
                }
                local_count[c] += 1.0;
            }
            t_update_local += MPI_Wtime() - t1;
        }

        reduce_buf[kd + (size_t)k] = local_sse;

        double tc0 = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, reduce_buf, reduce_len, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
        t_comm_local += MPI_Wtime() - tc0;

        final_sse = reduce_buf[kd + (size_t)k];

        double tu0 = MPI_Wtime();
        double max_shift_sq = 0.0;
        for (int c = 0; c < k; c++) {
            double cnt = local_count[c];
            double *nc = new_centroids + (size_t)c * (size_t)d;
            const double *oc = centroids + (size_t)c * (size_t)d;
            if (cnt > 0.0) {
                double inv = 1.0 / cnt;
                double shift_sq = 0.0;
                const double *sc = local_sum + (size_t)c * (size_t)d;
                for (int32_t j = 0; j < d; j++) {
                    nc[j] = sc[j] * inv;
                    double delta = nc[j] - oc[j];
                    shift_sq += delta * delta;
                }
                if (shift_sq > max_shift_sq) {
                    max_shift_sq = shift_sq;
                }
            } else {
                memcpy(nc, oc, (size_t)d * sizeof(double));
            }
        }
        memcpy(centroids, new_centroids, kd * sizeof(double));
        if (!cfg->fuse) {
            t_update_local += MPI_Wtime() - tu0;
        }

        iters = it + 1;
        if (cfg->tol > 0.0 && max_shift_sq < cfg->tol * cfg->tol) {
            break;
        }
    }

    double t_assign_max = 0.0, t_update_max = 0.0, t_comm_max = 0.0;
    MPI_Reduce(&t_assign_local, &t_assign_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_update_local, &t_update_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm_local, &t_comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        t->assign += t_assign_max;
        t->update += t_update_max;
        t->comm += t_comm_max;
    }
    *sse = final_sse;

    free_aligned(reduce_buf);
    free_aligned(new_centroids);
    if (own_labels) {
        free(work_labels);
    }
    return iters;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double t_start = MPI_Wtime();

    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    int parse_rc = 0;
    if (rank == 0) {
        parse_rc = cli_parse(argc, argv, &cfg);
    }
    MPI_Bcast(&parse_rc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (parse_rc != 0) {
        MPI_Finalize();
        return (parse_rc > 0) ? 0 : 1;
    }

    int want_labels = 0;
    if (rank == 0) {
        want_labels = (cfg.labels_out != NULL && strcmp(cfg.labels_out, "/dev/null") != 0) ? 1 : 0;
    }

    int cfg_ints[5] = {0, 0, 0, 0, 0};
    double tol_bcast = 0.0;
    uint64_t seed_bcast = 0;
    if (rank == 0) {
        cfg_ints[0] = cfg.k;
        cfg_ints[1] = cfg.max_iter;
        cfg_ints[2] = (int)cfg.init;
        cfg_ints[3] = cfg.fuse;
        cfg_ints[4] = want_labels;
        tol_bcast = cfg.tol;
        seed_bcast = cfg.seed;
    }
    MPI_Bcast(cfg_ints, 5, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&tol_bcast, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&seed_bcast, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        memset(&cfg, 0, sizeof(cfg));
        cfg.k = cfg_ints[0];
        cfg.max_iter = cfg_ints[1];
        cfg.init = (InitMethod)cfg_ints[2];
        cfg.fuse = cfg_ints[3];
        cfg.tol = tol_bcast;
        cfg.seed = seed_bcast;
        cfg.variant = "-";
    }
    want_labels = cfg_ints[4];   /* every rank must know: all of them join MPI_Gatherv */

    Dataset full_ds = {0, 0, NULL};
    double *centroids = NULL;
    Timing timing = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int setup_ok = 1;

    if (rank == 0) {
        double t_io0 = MPI_Wtime();
        if (dataset_load(cfg.input, &full_ds) != 0 || full_ds.n < cfg.k) {
            setup_ok = 0;
        }
        timing.io = MPI_Wtime() - t_io0;

        if (setup_ok) {
            double t_in0 = MPI_Wtime();
            centroids = alloc_aligned_doubles((size_t)cfg.k * (size_t)full_ds.d);
            if (!centroids ||
                init_centroids(&full_ds, cfg.k, cfg.init, cfg.seed,
                               cfg.init_file, centroids) != 0) {
                setup_ok = 0;
            }
            timing.init = MPI_Wtime() - t_in0;
        }
    }

    MPI_Bcast(&setup_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!setup_ok) {
        if (rank == 0) {
            fprintf(stderr, "Rank 0 failed dataset load or centroid init.\n");
            dataset_free(&full_ds);
            free_aligned(centroids);
        }
        MPI_Finalize();
        return 1;
    }

    int64_t global_n = (rank == 0) ? full_ds.n : 0;
    int32_t global_d = (rank == 0) ? full_ds.d : 0;
    MPI_Bcast(&global_n, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&global_d, 1, MPI_INT32_T, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        centroids = alloc_aligned_doubles((size_t)cfg.k * (size_t)global_d);
        if (!centroids) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    int64_t base = global_n / size;
    int64_t rem = global_n % size;
    int64_t local_n = base + (rank < rem ? 1 : 0);

    Dataset local_ds = {
        local_n,
        global_d,
        alloc_aligned_doubles(local_n > 0 ? (size_t)local_n * (size_t)global_d : 1)
    };
    int32_t *local_labels = NULL;
    if (want_labels) {
        local_labels = (int32_t *)malloc((size_t)(local_n > 0 ? local_n : 1) * sizeof(int32_t));
    }
    if (!local_ds.x || (want_labels && !local_labels)) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int *sendcounts = NULL;
    int *displs = NULL;
    if (rank == 0) {
        sendcounts = (int *)malloc((size_t)size * sizeof(int));
        displs = (int *)malloc((size_t)size * sizeof(int));
        if (!sendcounts || !displs) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int offset = 0;
        for (int r = 0; r < size; r++) {
            int cnt = (int)(base + (r < rem ? 1 : 0));
            sendcounts[r] = cnt;
            displs[r] = offset;
            offset += cnt;
        }
    }

    MPI_Datatype point_type;
    MPI_Type_contiguous(global_d, MPI_DOUBLE, &point_type);
    MPI_Type_commit(&point_type);

    double tc_setup0 = MPI_Wtime();
    MPI_Scatterv(full_ds.x, sendcounts, displs, point_type,
                 local_ds.x, (int)local_n, point_type, 0, MPI_COMM_WORLD);
    MPI_Bcast(centroids, cfg.k * global_d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double tc_setup = MPI_Wtime() - tc_setup0;

    if (rank == 0) {
        timing.comm += tc_setup;
        dataset_free(&full_ds);
    }

    double sse = 0.0;
    int iters = kmeans_run(&local_ds, &cfg, centroids, local_labels, &sse, &timing);

    if (want_labels) {
        int32_t *full_labels = NULL;
        if (rank == 0) {
            full_labels = (int32_t *)malloc((size_t)global_n * sizeof(int32_t));
            if (!full_labels) {
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        double tg0 = MPI_Wtime();
        MPI_Gatherv(local_labels, (int)local_n, MPI_INT32_T,
                    full_labels, sendcounts, displs, MPI_INT32_T,
                    0, MPI_COMM_WORLD);
        double tg1 = MPI_Wtime();

        if (rank == 0) {
            timing.comm += (tg1 - tg0);
            double tio1 = MPI_Wtime();
            if (labels_save(cfg.labels_out, full_labels, global_n) != 0) {
                fprintf(stderr, "Failed to save labels to %s\n", cfg.labels_out);
            }
            timing.io += MPI_Wtime() - tio1;
            free(full_labels);
        }
    }

    int exit_code = 0;
    if (rank == 0) {
        timing.total = MPI_Wtime() - t_start;
        RunResult res = {
            "mpi",
            "-",
            global_n,
            global_d,
            cfg.k,
            size,
            iters,
            sse,
            timing
        };
        if (iters < 0 || result_append_json(cfg.out, &cfg, &res) != 0) {
            exit_code = 1;
        }
    }

    MPI_Type_free(&point_type);
    free(sendcounts);
    free(displs);
    free(local_labels);
    dataset_free(&local_ds);
    free_aligned(centroids);
    MPI_Finalize();
    return exit_code;
}
