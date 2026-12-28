#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <malloc.h>
#endif
#include "common/dataset.h"

double *alloc_aligned_doubles(size_t count) {
    if (count > SIZE_MAX / sizeof(double) - 64) return NULL;   /* overflow */
    size_t bytes = count * sizeof(double);
    bytes = (bytes + 63) / 64 * 64;        /* C11: size must be a multiple of 64 */
    if (bytes == 0) bytes = 64;            /* count == 0 still gets a pointer */
#ifdef _WIN32
    double *p = _aligned_malloc(bytes, 64);
#else
    double *p = aligned_alloc(64, bytes);
#endif
    if (p) memset(p, 0, bytes);            /* dataset.h: zero-initialized */
    return p;
}

void free_aligned(void *ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

int dataset_load(const char *path, Dataset *ds) {
    ds->n = 0; ds->d = 0; ds->x = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int64_t n; int32_t d;
    if (fread(&n, sizeof n, 1, f) != 1 || fread(&d, sizeof d, 1, f) != 1
        || n < 0 || d <= 0 || (uint64_t)n > SIZE_MAX / sizeof(double) / (size_t)d) {
        fclose(f);
        return -1;
    }
    size_t cnt = (size_t)n * (size_t)d;
    double *x = alloc_aligned_doubles(cnt);
    if (!x || fread(x, sizeof(double), cnt, f) != cnt) {
        free_aligned(x);
        fclose(f);
        return -1;
    }
    fclose(f);
    ds->n = n; ds->d = d; ds->x = x;
    return 0;
}

int dataset_save(const char *path, const Dataset *ds) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t cnt = (size_t)ds->n * (size_t)ds->d;
    int ok = fwrite(&ds->n, sizeof ds->n, 1, f) == 1
          && fwrite(&ds->d, sizeof ds->d, 1, f) == 1
          && fwrite(ds->x, sizeof(double), cnt, f) == cnt;
    if (fclose(f) != 0) ok = 0;            /* buffered write errors surface here */
    return ok ? 0 : -1;
}

int32_t *labels_load(const char *path, int64_t n) {
    if (n < 0) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    int32_t *lab = malloc(n > 0 ? (size_t)n * sizeof(int32_t) : 1);
    if (!lab || fread(lab, sizeof(int32_t), (size_t)n, f) != (size_t)n) {
        free(lab);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return lab;
}

int labels_save(const char *path, const int32_t *labels, int64_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(labels, sizeof(int32_t), (size_t)n, f) == (size_t)n;
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}

void dataset_free(Dataset *ds) {
    if (!ds) return;
    free_aligned(ds->x);
    ds->n = 0; ds->d = 0; ds->x = NULL;
}
