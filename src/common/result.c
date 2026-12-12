#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "common/result.h"

/* JSON has no NaN/Infinity: write null so the line still parses. */
static void put_num(FILE *f, const char *key, double v, const char *fmt) {
    fprintf(f, ",\"%s\":", key);
    if (isfinite(v)) fprintf(f, fmt, v); else fputs("null", f);
}

int result_append_json(const char *path, const Config *cfg, const RunResult *r) {
    int to_stdout = (path == NULL || strcmp(path, "-") == 0);
    FILE *f = to_stdout ? stdout : fopen(path, "a");
    if (!f) return -1;

    fprintf(f, "{\"impl\":\"%s\",\"variant\":\"%s\",\"N\":%" PRId64 ",\"D\":%" PRId32
               ",\"K\":%d,\"init\":\"%s\",\"seed\":%" PRIu64 ",\"p\":%d,\"fuse\":%d"
               ",\"rep\":%d,\"iters\":%d",
            r->impl, r->variant, r->n, r->d, r->k, init_method_name(cfg->init),
            cfg->seed, r->p, cfg->fuse, cfg->rep, r->iters);
    put_num(f, "sse",      r->sse,      "%.17g");
    put_num(f, "t_io",     r->t.io,     "%.9f");
    put_num(f, "t_init",   r->t.init,   "%.9f");
    put_num(f, "t_assign", r->t.assign, "%.9f");
    put_num(f, "t_update", r->t.update, "%.9f");
    put_num(f, "t_comm",   r->t.comm,   "%.9f");
    put_num(f, "t_total",  r->t.total,  "%.9f");
    fputs("}\n", f);

    int ok = !ferror(f);
    if (to_stdout) { if (fflush(stdout) != 0) ok = 0; }
    else if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}
