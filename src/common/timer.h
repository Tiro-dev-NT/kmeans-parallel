#ifndef TIMER_H
#define TIMER_H

typedef struct {
    double io;      /* dataset reading / writing (seconds) */
    double init;    /* centroid initialization (seconds) */
    double assign;  /* assignment step (or fused assign+accumulate when fuse=1) */
    double update;  /* centroid accumulation/update step (0 or reduction-only when fuse=1) */
    double comm;    /* MPI communication (Scatterv/Bcast/Allreduce/Gatherv) */
    double total;   /* end-to-end wall-clock runtime (seconds) */
} Timing;

/* Returns monotonic wall-clock timestamp in seconds. */
double now_sec(void);

#endif /* TIMER_H */
