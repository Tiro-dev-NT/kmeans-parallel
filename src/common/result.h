#ifndef RESULT_H
#define RESULT_H

#include <stdint.h>
#include "common/cli.h"
#include "common/timer.h"

typedef struct {
    const char *impl;     /* "seq" | "omp" | "mpi" | "cuda" */
    const char *variant;  /* "atomic" | "critical" | "local" | "local-nopad" | "reduction" | "-" */
    int64_t n;
    int32_t d;
    int k;
    int p;                /* number of threads (OMP) or ranks (MPI) or 1 (seq) */
    int iters;            /* actual executed iterations */
    double sse;           /* final Sum of Squared Errors (inertia) */
    Timing t;             /* decomposed wall-clock timings */
} RunResult;

/*
 * Appends a single JSON-lines record to `path` (or stdout if path == NULL or "-").
 * Fields emitted:
 * {"impl":..., "variant":..., "N":..., "D":..., "K":..., "init":..., "seed":...,
 *  "p":..., "fuse":..., "rep":..., "iters":..., "sse":..., "t_io":..., "t_init":...,
 *  "t_assign":..., "t_update":..., "t_comm":..., "t_total":...}
 * Returns 0 on success, -1 on I/O error.
 */
int result_append_json(const char *path, const Config *cfg, const RunResult *r);

#endif /* RESULT_H */
