#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#include "common/cli.h"
#include "common/dataset.h"
#include "common/init.h"
#include "common/kmeans.h"
#include "common/result.h"
#include "common/timer.h"

/*
 * OpenMP K-means (Lloyd). One iteration has 4 steps, see kmeans_run():
 *   1. assign     : each point -> index of its nearest centroid  (parallel over N)
 *   2. accumulate : add each point into sum[c] and count[c]      (parallel over N)
 *   3. update     : mu[c] = sum[c] / count[c]                    (sequential, k*d work)
 *   4. stop test  : largest centroid shift < tol
 * By default steps 1 and 2 run in ONE loop over the points ("fused");
 * --no-fuse runs them as two separate loops.
 *
 * Work split: every parallel loop over the N points uses schedule(static), so
 * with p threads each thread gets one contiguous block of about N/p points.
 *
 * The five --variant values differ ONLY in step 2: how threads add a point into
 * the SHARED arrays sum[k*d] and count[k] without a data race:
 *   atomic      : #pragma omp atomic on every shared element
 *   critical    : one critical section per point
 *   local       : private copy per thread, padded to 64 B, merged after the loop
 *   local-nopad : same as local but copies packed back to back (false sharing)
 *   reduction   : OpenMP array-section reduction (default, "-")
 * Everything else (nearest centroid, SSE as reduction(+), lab[i] = c) is the
 * same in all variants. lab[i] needs no protection: point i belongs to one thread.
 *
 * Memory layout: centroids mu and sum are row-major k x d, so centroid c is
 * mu[c*d .. c*d + d-1]; point i is ds->x[i*d .. i*d + d-1].
 */
typedef enum { V_ATOMIC, V_CRITICAL, V_LOCAL, V_LOCAL_NOPAD, V_REDUCTION } Variant;

static Variant parse_variant(const char *s) {
    if (strcmp(s, "atomic") == 0)      return V_ATOMIC;
    if (strcmp(s, "critical") == 0)    return V_CRITICAL;
    if (strcmp(s, "local") == 0)       return V_LOCAL;
    if (strcmp(s, "local-nopad") == 0) return V_LOCAL_NOPAD;
    return V_REDUCTION;                /* "reduction" and the default "-" */
}
static const char *variant_name(Variant v) {
    static const char *names[] = {"atomic", "critical", "local", "local-nopad", "reduction"};
    return names[v];
}

/*
 * Nearest centroid of point xi; strict '<' so the lowest index wins ties.
 * Only READS mu, so threads can call it at the same time without protection.
 * "omp simd" vectorises the loop over the d coordinates; it starts no threads.
 */
static int nearest(const double *xi, const double *mu, int k, int d, double *best_out) {
    int best_c = 0;
    double best = DBL_MAX;
    for (int c = 0; c < k; c++) {
        const double *mu_c = mu + (size_t)c * d;
        double dist = 0.0;
        #pragma omp simd reduction(+:dist)
        for (int j = 0; j < d; j++) {
            double diff = xi[j] - mu_c[j];
            dist += diff * diff;
        }
        if (dist < best) { best = dist; best_c = c; }
    }
    *best_out = best;
    return best_c;
}

/* Step 3: mu = sum / count; an empty cluster keeps its old centroid.
 * Returns the largest SQUARED shift of any centroid. */
static double update_centroids(double *mu, const double *sum, const double *count, int k, int d) {
    double max_shift = 0.0;
    for (int c = 0; c < k; c++) {
        if (count[c] == 0.0) continue;          /* empty cluster */
        double *mu_c = mu + (size_t)c * d;
        const double *sum_c = sum + (size_t)c * d;
        double shift = 0.0;
        for (int j = 0; j < d; j++) {
            double v = sum_c[j] / count[c];
            double delta = v - mu_c[j];
            shift += delta * delta;
            mu_c[j] = v;
        }
        if (shift > max_shift) max_shift = shift;
    }
    return max_shift;
}

/* Round n doubles up to a multiple of 8 doubles = 8 * 8 B = 64 B (one cache line). */
static size_t round_up_to_cache_line(size_t n) { return (n + 7) / 8 * 8; }

/* Work buffers that live for the whole run. */
typedef struct {
    Variant v;
    /* local / local-nopad only: thread t's private copies start at
     * priv_sum + t * sum_stride and priv_count + t * count_stride. */
    size_t sum_stride, count_stride;
    double *priv_sum, *priv_count;
} Work;

/*
 * Step 2 (and also step 1 when fused): ONE parallel pass over the N points that
 * adds every point into sum/count. sum and count must be zero on entry.
 *   assign = 1 (fused)    : find the nearest centroid here; returns the SSE.
 *   assign = 0 (--no-fuse): read the cluster from lab[] (set by step 1); returns 0.
 */
static double accumulate(const Dataset *ds, const double *mu, int k, int d, int assign,
                         int32_t *lab, double *sum, double *count, const Work *w) {
    const int64_t n = ds->n;
    const size_t kd = (size_t)k * d;            /* number of doubles in sum[] */
    double sse = 0.0;

    switch (w->v) {

    /*
     * reduction (default)
     *   split     : schedule(static) over the N points
     *   contention: none inside the loop. OpenMP gives every thread its own
     *               zeroed copy of sum[0:kd], count[0:k] and sse, and adds the
     *               copies into the shared arrays when the loop ends.
     *   barrier   : implicit, at the end of the parallel for
     */
    case V_REDUCTION:
        #pragma omp parallel for schedule(static) reduction(+:sse) \
                reduction(+:sum[0:kd]) reduction(+:count[0:k])
        for (int64_t i = 0; i < n; i++) {
            const double *xi = ds->x + (size_t)i * d;      /* point i */
            int c;
            if (assign) {
                double dist;
                c = nearest(xi, mu, k, d, &dist);
                sse += dist;
                if (lab) lab[i] = c;
            } else {
                c = lab[i];
            }
            double *sum_c = sum + (size_t)c * d;           /* row c of sum[] */
            for (int j = 0; j < d; j++) sum_c[j] += xi[j];
            count[c] += 1.0;
        }
        break;

    /*
     * atomic
     *   split     : schedule(static) over the N points
     *   contention: sum[] and count[] are shared; two threads may add a point to
     *               the same cluster c at the same moment. Each single update
     *               "sum_c[j] += xi[j]" and "count[c] += 1" is made atomic
     *               (d + 1 atomic operations per point).
     *   barrier   : implicit, at the end of the parallel for
     */
    case V_ATOMIC:
        #pragma omp parallel for schedule(static) reduction(+:sse)
        for (int64_t i = 0; i < n; i++) {
            const double *xi = ds->x + (size_t)i * d;
            int c;
            if (assign) {
                double dist;
                c = nearest(xi, mu, k, d, &dist);
                sse += dist;
                if (lab) lab[i] = c;
            } else {
                c = lab[i];
            }
            double *sum_c = sum + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                #pragma omp atomic
                sum_c[j] += xi[j];
            }
            #pragma omp atomic
            count[c] += 1.0;
        }
        break;

    /*
     * critical
     *   split     : schedule(static) over the N points
     *   contention: the whole update of one point (d sums + 1 count) is one
     *               critical section, so only one thread at a time touches
     *               sum/count. Correct, but step 2 becomes serial.
     *   barrier   : implicit, at the end of the parallel for
     */
    case V_CRITICAL:
        #pragma omp parallel for schedule(static) reduction(+:sse)
        for (int64_t i = 0; i < n; i++) {
            const double *xi = ds->x + (size_t)i * d;
            int c;
            if (assign) {
                double dist;
                c = nearest(xi, mu, k, d, &dist);
                sse += dist;
                if (lab) lab[i] = c;
            } else {
                c = lab[i];
            }
            double *sum_c = sum + (size_t)c * d;
            #pragma omp critical(kmeans_acc)
            {
                for (int j = 0; j < d; j++) sum_c[j] += xi[j];
                count[c] += 1.0;
            }
        }
        break;

    /*
     * local / local-nopad
     *   split     : schedule(static) over the N points
     *   contention: none inside the loop. Thread t adds only into ITS OWN copy
     *               (my_sum, my_count), then the copies are merged.
     *   barrier   : implicit at the end of the first omp for. After it every
     *               private copy is complete, so the merge may read all of them.
     *   merge     : sum[e] = copy_0[e] + copy_1[e] + ... + copy_{nt-1}[e]. The
     *               k*d elements are split among the threads and always added in
     *               thread order 0..nt-1, so the result does not depend on timing.
     *   local vs local-nopad: only the stride between copies (set in kmeans_run).
     *               local starts every copy on a new 64-byte cache line, so two
     *               threads never write the same line. local-nopad packs the
     *               copies back to back, so neighbouring threads can write the
     *               same line (false sharing): kept on purpose, to measure it.
     */
    case V_LOCAL:
    case V_LOCAL_NOPAD:
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            double *my_sum = w->priv_sum + (size_t)tid * w->sum_stride;
            double *my_count = w->priv_count + (size_t)tid * w->count_stride;
            /* Only this thread uses its copy, so no barrier is needed here. */
            memset(my_sum, 0, kd * sizeof(double));
            memset(my_count, 0, (size_t)k * sizeof(double));

            #pragma omp for schedule(static) reduction(+:sse)
            for (int64_t i = 0; i < n; i++) {
                const double *xi = ds->x + (size_t)i * d;
                int c;
                if (assign) {
                    double dist;
                    c = nearest(xi, mu, k, d, &dist);
                    sse += dist;
                    if (lab) lab[i] = c;
                } else {
                    c = lab[i];
                }
                double *sum_c = my_sum + (size_t)c * d;
                for (int j = 0; j < d; j++) sum_c[j] += xi[j];
                my_count[c] += 1.0;
            }
            /* implicit barrier: every private copy is complete */

            /* Merge in thread order 0..nt-1, so the result does not depend on timing. */
            #pragma omp for schedule(static)
            for (size_t e = 0; e < kd; e++) {
                double total = 0.0;
                for (int t = 0; t < nt; t++) total += w->priv_sum[(size_t)t * w->sum_stride + e];
                sum[e] = total;
            }
            #pragma omp for schedule(static)
            for (int c = 0; c < k; c++) {
                double total = 0.0;
                for (int t = 0; t < nt; t++) total += w->priv_count[(size_t)t * w->count_stride + c];
                count[c] = total;
            }
        }
        break;
    }
    return sse;
}

int kmeans_run(const Dataset *ds, const Config *cfg,
               double *centroids, int32_t *labels, double *sse, Timing *t) {
    const int64_t n = ds->n;
    const int d = ds->d, k = cfg->k;
    const size_t kd = (size_t)k * d;

    Work w = {0};
    w.v = parse_variant(cfg->variant);
    const int is_local = (w.v == V_LOCAL || w.v == V_LOCAL_NOPAD);
    if (is_local) {
        /* One private copy per thread; a parallel region uses at most this many. */
        const int max_threads = omp_get_max_threads();
        if (w.v == V_LOCAL) {               /* each copy starts on a new cache line */
            w.sum_stride = round_up_to_cache_line(kd);
            w.count_stride = round_up_to_cache_line((size_t)k);
        } else {                            /* local-nopad: copies back to back */
            w.sum_stride = kd;
            w.count_stride = (size_t)k;
        }
        w.priv_sum = alloc_aligned_doubles((size_t)max_threads * w.sum_stride);
        w.priv_count = alloc_aligned_doubles((size_t)max_threads * w.count_stride);
    }
    double *sum = alloc_aligned_doubles(kd);
    double *count = alloc_aligned_doubles((size_t)k);
    int32_t *lab = labels;
    if (!cfg->fuse && !lab) lab = malloc((size_t)n * sizeof *lab);   /* --no-fuse needs labels */

    int iters = -1;
    if (!sum || !count) goto out;
    if (!cfg->fuse && !lab) goto out;
    if (is_local && (!w.priv_sum || !w.priv_count)) goto out;

    iters = 0;
    double last_sse = 0.0;
    for (int it = 0; it < cfg->max_iter; it++) {
        memset(sum, 0, kd * sizeof(double));
        memset(count, 0, (size_t)k * sizeof(double));
        double iter_sse = 0.0, t0 = now_sec();
        if (cfg->fuse) {
            /* Steps 1 + 2 in one parallel pass over the points. */
            iter_sse = accumulate(ds, centroids, k, d, 1, lab, sum, count, &w);
            t->assign += now_sec() - t0;
        } else {
            /* Step 1: assign. Each thread writes only lab[i] of its own points,
             * so no protection is needed; the SSE is a reduction. */
            #pragma omp parallel for schedule(static) reduction(+:iter_sse)
            for (int64_t i = 0; i < n; i++) {
                double dist;
                lab[i] = nearest(ds->x + (size_t)i * d, centroids, k, d, &dist);
                iter_sse += dist;
            }
            /* implicit barrier: all labels are ready before step 2 */
            double t1 = now_sec();
            t->assign += t1 - t0;
            /* Step 2: accumulate, using the labels from step 1. */
            accumulate(ds, centroids, k, d, 0, lab, sum, count, &w);
            t->update += now_sec() - t1;
        }
        /* Step 3: new centroids, sequential (only k*d work). */
        double t2 = now_sec();
        double shift = update_centroids(centroids, sum, count, k, d);
        t->update += now_sec() - t2;
        last_sse = iter_sse;
        iters = it + 1;
        /* Step 4: stop when every centroid moved less than tol. shift is a
         * squared distance, so compare with tol*tol. tol <= 0: run all max_iter. */
        if (cfg->tol > 0.0 && shift < cfg->tol * cfg->tol) break;
    }
    *sse = last_sse;

out:
    free_aligned(sum);
    free_aligned(count);
    free_aligned(w.priv_sum);
    free_aligned(w.priv_count);
    if (lab != labels) free(lab);
    return iters;
}

int main(int argc, char **argv) {
    double t_start = now_sec();
    Config cfg;
    int rc = cli_parse(argc, argv, &cfg);
    if (rc != 0) return rc > 0 ? 0 : 1;        /* 1 = --help */
    omp_set_num_threads(cfg.threads);          /* p = --threads, used by every parallel loop */

    Timing tm = {0};
    Dataset ds;
    double t0 = now_sec();
    if (dataset_load(cfg.input, &ds) != 0) {
        fprintf(stderr, "cannot read %s\n", cfg.input);
        return 1;
    }
    tm.io = now_sec() - t0;
    if (ds.n < cfg.k) {
        fprintf(stderr, "need n >= k\n");
        dataset_free(&ds);
        return 1;
    }

    int want = cfg.labels_out && strcmp(cfg.labels_out, "/dev/null") != 0;
    double *mu = alloc_aligned_doubles((size_t)cfg.k * ds.d);
    int32_t *labels = want ? malloc((size_t)ds.n * sizeof *labels) : NULL;
    int code = 1;
    if (!mu || (want && !labels)) goto done;

    /* Initial centroids: sequential, shared with seq and mpi (common/init.c),
     * so every backend starts from the same centroids for a given seed. */
    t0 = now_sec();
    if (init_centroids(&ds, cfg.k, cfg.init, cfg.seed, cfg.init_file, mu) != 0) goto done;
    tm.init = now_sec() - t0;

    double sse = 0.0;
    int iters = kmeans_run(&ds, &cfg, mu, labels, &sse, &tm);
    if (iters < 0) goto done;
    if (want) {
        t0 = now_sec();
        if (labels_save(cfg.labels_out, labels, ds.n) != 0) goto done;
        tm.io += now_sec() - t0;
    }
    tm.total = now_sec() - t_start;
    RunResult r = {"omp", variant_name(parse_variant(cfg.variant)), ds.n, ds.d, cfg.k,
                   cfg.threads, iters, sse, tm};
    code = result_append_json(cfg.out, &cfg, &r) == 0 ? 0 : 1;
done:
    free(labels);
    free_aligned(mu);
    dataset_free(&ds);
    return code;
}
