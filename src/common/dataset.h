#ifndef DATASET_H
#define DATASET_H

#include <stddef.h>
#include <stdint.h>

/*
 * Row-major dataset matrix X of shape (n, d): element (i, k) is at x[(size_t)i * d + k].
 *
 * Binary file layout (.bin) — NO struct padding (exact 12-byte header):
 *   bytes [0..7]  : int64_t n (little-endian)
 *   bytes [8..11] : int32_t d (little-endian)
 *   bytes [12..]  : n * d IEEE-754 double values, row-major
 *
 * Always read n and d with two separate fread() calls; never fread() into a padded C struct.
 */
typedef struct {
    int64_t n;   /* number of points */
    int32_t d;   /* number of dimensions */
    double *x;   /* n * d elements, 64-byte aligned */
} Dataset;

/* Returns 0 on success, -1 on I/O or allocation error. */
int dataset_load(const char *path, Dataset *ds);

/* Returns 0 on success, -1 on I/O error. */
int dataset_save(const char *path, const Dataset *ds);

/* Loads n int32 cluster labels from .labels binary file. Returns NULL on error. */
int32_t *labels_load(const char *path, int64_t n);

/* Saves n int32 cluster labels to binary file. Returns 0 on success, -1 on error. */
int labels_save(const char *path, const int32_t *labels, int64_t n);

/* Frees ds->x via free_aligned() and resets n, d, x to 0/NULL. */
void dataset_free(Dataset *ds);

/*
 * Allocates zero-initialized count doubles aligned to 64 bytes.
 * Note: On Windows (_WIN32) uses _aligned_malloc, on POSIX uses aligned_alloc(64, ...).
 * Always release with free_aligned().
 */
double *alloc_aligned_doubles(size_t count);

/* Releases memory allocated by alloc_aligned_doubles(). */
void free_aligned(void *ptr);

#endif /* DATASET_H */
