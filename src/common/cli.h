#ifndef CLI_H
#define CLI_H

#include <stdint.h>

typedef enum {
    INIT_RANDOM = 0,
    INIT_KMEANSPP = 1,
    INIT_FILE = 2
} InitMethod;

typedef struct {
    const char *input;       /* --input  data/xxx.bin (required) */
    const char *out;         /* --out    results/raw/run.jsonl (NULL = stdout) */
    const char *labels_out;  /* --labels-out (NULL or "/dev/null" = skip writing labels) */
    const char *init_file;   /* --init-file  (required when init == INIT_FILE) */
    int k;                   /* --k (required, >= 1) */
    int max_iter;            /* --max-iter (default: 20) */
    double tol;              /* --tol      (default: 0.0 => run exact max_iter) */
    InitMethod init;         /* --init random|kmeans++|file (default: kmeans++) */
    uint64_t seed;           /* --seed     (default: 42) */
    int threads;             /* --threads  (OpenMP only; default: 1) */
    const char *variant;     /* --variant atomic|critical|local|local-nopad|reduction (default: "-") */
    int fuse;                /* 1 by default; --no-fuse sets 0 */
    int rep;                 /* --rep      (repetition index for logging, default: 0) */
} Config;

/*
 * Parses command-line arguments into cfg (initializes defaults first).
 * Returns 0 on success, -1 on invalid arguments (prints usage to stderr),
 * or 1 if --help was requested.
 */
int cli_parse(int argc, char **argv, Config *cfg);

/* Returns string name for InitMethod ("random", "kmeans++", "file"). */
const char *init_method_name(InitMethod m);

#endif /* CLI_H */
