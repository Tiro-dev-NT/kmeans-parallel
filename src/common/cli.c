#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/cli.h"

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --input FILE --k K [options]\n"
        "  --out FILE          JSONL output (default: stdout)\n"
        "  --labels-out FILE   write int32 labels\n"
        "  --init random|kmeans++|file   (default kmeans++)\n"
        "  --init-file FILE    required with --init file\n"
        "  --max-iter N (20)  --tol T (0)  --seed S (42)\n"
        "  --threads P (1)  --variant V (-)  --no-fuse  --rep R (0)\n",
        prog);
}

/* String -> number; rejects "", "12abc" and overflow. */
static int to_int(const char *s, int *out) {
    char *end; errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX) return -1;
    *out = (int)v;
    return 0;
}
static int to_u64(const char *s, uint64_t *out) {
    char *end; errno = 0;
    if (strchr(s, '-')) return -1;          /* strtoull turns "-1" into a huge value */
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || end == s || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}
static int to_double(const char *s, double *out) {
    char *end; errno = 0;
    double v = strtod(s, &end);
    if (errno || end == s || *end != '\0') return -1;
    *out = v;
    return 0;
}

const char *init_method_name(InitMethod m) {
    switch (m) {
    case INIT_RANDOM:   return "random";
    case INIT_KMEANSPP: return "kmeans++";
    case INIT_FILE:     return "file";
    }
    return "?";
}

int cli_parse(int argc, char **argv, Config *cfg) {
    Config def = {
        .input = NULL, .out = NULL, .labels_out = NULL, .init_file = NULL,
        .k = 0, .max_iter = 20, .tol = 0.0, .init = INIT_KMEANSPP,
        .seed = 42, .threads = 1, .variant = "-", .fuse = 1, .rep = 0
    };
    *cfg = def;

    static const struct option opts[] = {
        {"input",      required_argument, NULL, 'i'},
        {"out",        required_argument, NULL, 'o'},
        {"labels-out", required_argument, NULL, 'l'},
        {"init-file",  required_argument, NULL, 'f'},
        {"k",          required_argument, NULL, 'k'},
        {"max-iter",   required_argument, NULL, 'm'},
        {"tol",        required_argument, NULL, 't'},
        {"init",       required_argument, NULL, 'I'},
        {"seed",       required_argument, NULL, 's'},
        {"threads",    required_argument, NULL, 'p'},
        {"variant",    required_argument, NULL, 'v'},
        {"no-fuse",    no_argument,       NULL, 'n'},
        {"rep",        required_argument, NULL, 'r'},
        {"help",       no_argument,       NULL, 'h'},
        {NULL, 0, NULL, 0}
    };

    optind = 1;
    int c, bad = 0;
    while ((c = getopt_long(argc, argv, "h", opts, NULL)) != -1) {
        switch (c) {
        case 'i': cfg->input = optarg; break;
        case 'o': cfg->out = optarg; break;
        case 'l': cfg->labels_out = optarg; break;
        case 'f': cfg->init_file = optarg; break;
        case 'k': bad |= to_int(optarg, &cfg->k); break;
        case 'm': bad |= to_int(optarg, &cfg->max_iter); break;
        case 't': bad |= to_double(optarg, &cfg->tol); break;
        case 's': bad |= to_u64(optarg, &cfg->seed); break;
        case 'p': bad |= to_int(optarg, &cfg->threads); break;
        case 'v': cfg->variant = optarg; break;
        case 'n': cfg->fuse = 0; break;
        case 'r': bad |= to_int(optarg, &cfg->rep); break;
        case 'I':
            if      (strcmp(optarg, "random") == 0)   cfg->init = INIT_RANDOM;
            else if (strcmp(optarg, "kmeans++") == 0) cfg->init = INIT_KMEANSPP;
            else if (strcmp(optarg, "file") == 0)     cfg->init = INIT_FILE;
            else bad = -1;
            break;
        case 'h': usage(argv[0]); return 1;
        default:  bad = -1; break;           /* '?': getopt already printed the error */
        }
    }

    /* Validate after the loop, so option order does not matter. */
    static const char *variants[] = {"-", "atomic", "critical", "local", "local-nopad", "reduction"};
    int v_ok = 0;
    for (size_t j = 0; j < sizeof variants / sizeof variants[0]; j++)
        if (strcmp(cfg->variant, variants[j]) == 0) v_ok = 1;

    const char *err = NULL;
    if (bad)                                        err = "invalid option or number";
    else if (optind < argc)                         err = "unexpected extra argument";
    else if (!cfg->input)                           err = "--input is required";
    else if (cfg->k < 1)                            err = "--k must be >= 1";
    else if (cfg->max_iter < 1)                     err = "--max-iter must be >= 1";
    else if (cfg->tol < 0.0)                        err = "--tol must be >= 0";
    else if (cfg->threads < 1)                      err = "--threads must be >= 1";
    else if (!v_ok)                                 err = "unknown --variant";
    else if (cfg->init == INIT_FILE && !cfg->init_file) err = "--init file needs --init-file";
    if (err) {
        fprintf(stderr, "error: %s\n", err);
        usage(argv[0]);
        return -1;
    }
    return 0;
}
