#ifndef INIT_H
#define INIT_H

#include <stdint.h>
#include "common/cli.h"
#include "common/dataset.h"

/*
 * Initializes k * ds->d centroid coordinates in row-major order into `centroids`
 * (caller-allocated buffer of size (size_t)k * ds->d doubles).
 *
 * Contract:
 * - Always executes sequentially on rank 0 / master so all implementations
 *   (seq, omp, mpi) start from identical centroids for a given (seed, method).
 * - Uses a deterministic PRNG (e.g., splitmix64 / xorshift64*) seeded by `seed`
 *   instead of libc rand(), guaranteeing cross-platform reproducibility.
 * - For INIT_FILE, reads binary file layout:
 *     int32_t k_file, int32_t d_file, followed by k_file * d_file doubles (row-major).
 *   Fails (-1) if k_file != k or d_file != ds->d.
 *
 * Returns 0 on success, -1 on error.
 */
int init_centroids(const Dataset *ds, int k, InitMethod m, uint64_t seed,
                   const char *init_file, double *centroids);

#endif /* INIT_H */
