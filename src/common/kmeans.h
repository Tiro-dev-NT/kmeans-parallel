#ifndef KMEANS_H
#define KMEANS_H

#include <stdint.h>
#include "common/cli.h"
#include "common/dataset.h"
#include "common/timer.h"

/*
 * Runs Lloyd's K-means clustering.
 *
 * Contract across all backends (seq, omp, mpi):
 * - `centroids` [in/out]: buffer of size (size_t)cfg->k * ds->d doubles,
 *   initialized with starting centroids on entry and overwritten with final centroids.
 * - `labels` [out]: buffer of size (size_t)ds->n int32_t elements (on MPI, rank 0 only
 *   populates full `labels` when cfg->labels_out != NULL && != "/dev/null", or caller passes
 *   NULL when labels are not needed).
 * - `*sse` [out]: final SSE = sum_{i=0..N-1} ||x_i - mu_{c(i)}||^2.
 * - `t` [in/out]: accumulates t->assign, t->update, t->comm (in seconds).
 * - Tie-breaking: strictly `<` (`dist < best_dist`) iterating centroid index c = 0..K-1
 *   so lowest centroid index always wins ties.
 * - Empty clusters (count[c] == 0): retain previous centroid mu_c unchanged.
 * - Convergence stop criterion when cfg->tol > 0:
 *     max_{c=0..K-1} ||mu_c^(t+1) - mu_c^(t)||^2 < cfg->tol * cfg->tol.
 *   When cfg->tol <= 0: execute exactly cfg->max_iter iterations.
 *
 * Returns number of executed iterations (>= 0), or -1 on error.
 */
int kmeans_run(const Dataset *ds, const Config *cfg,
               double *centroids, int32_t *labels, double *sse, Timing *t);

#endif /* KMEANS_H */
