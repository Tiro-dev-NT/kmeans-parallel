#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
//common
#include "common/cli.h"
#include "common/dataset.h"
#include "common/init.h"
#include "common/kmeans.h"
#include "common/result.h"
#include "common/timer.h"

//NEAREST

static int nearest(const double *xi, const double *mu, int k, int d, double *best_out){
    int best_c = 0;                             //index of the best centroid
    double best = DBL_MAX;                      //Best squared distance so far, start = "infi"
    for (int c = 0; c < k; c++){                //try centroid 0->k-1
        const double *mu_c = mu + (size_t)c*d;  //start
        double dist = 0;                        //Sum

        #pragma omp simd reduction(+:dist)      //The CPU add several terms at once

        for (int j = 0; j < d;j++){
            double diff = xi[j] - mu_c[j];       //difference in dimension
            dist += diff*diff;                   //^2
        }
        if (dist < best) {
            best = dist;
            best_c = c;
        }
    }
    
    *best_out = best;                           //future
    return best_c;                              //send output

}

//UPDATE CENTROIDS

static double update_centroids(double *mu, const double *sum, const double *count, int k, int d){
    double max_shift = 0;                                   //largest shift so far
    for (int c=0; c<k; c++){
        if(count[c]==0) continue;

        double *mu_c = mu + (size_t)c * d;                  //start
        const double *sum_c = sum + (size_t)c*d;
        double shift = 0;                                   //how far centroid c moves

        for (int j = 0; j<d; j++){
            double v = sum_c[j] / count[c];                 //new coordinate = mean(tb)
            double delta = v - mu_c[j];
            shift += delta*delta;
            mu_c[j] =v;                                     //new value
        }
        if (shift > max_shift) max_shift = shift;
    }
    return max_shift;
}

//RUN

int kmeans_run(const Dataset *ds, const Config *cfg, double *centroids, int32_t *labels, double *sse, Timing *t){
    const int64_t n = ds->n;
    const int d = ds->d, k =cfg->k;              //dims, clusters

    double *sum = alloc_aligned_doubles((size_t) k*d);
    double *count = alloc_aligned_doubles((size_t)k);

    int32_t *lab = labels;                      //labels of points
    if (!cfg->fuse && !lab)                     //--no-fuse needs labels
        lab = malloc((size_t)n * sizeof *lab);

    if (!sum || !count || (!cfg->fuse && !lab)){    //out of memory
        free_aligned(sum);
        free_aligned(count);
        if (lab != labels) free(lab);
        return -1;
    }

    int iters = 0;                              //rounds done
    double last_sse = 0;
    for (int it = 0; it < cfg->max_iter; it++){
        memset(sum, 0, (size_t)k*d*sizeof(double));     //clear
        memset(count, 0, (size_t)k*sizeof(double));
        double iter_sse = 0, t0 = now_sec();            //start clock

        if (cfg->fuse){                         //assign + add in one pass
            for (int64_t i = 0; i < n; i++){
                const double *xi = ds->x + (size_t)i*d;     //point i
                double best;
                int c = nearest(xi, centroids, k, d, &best);
                if (lab) lab[i] = c;
                iter_sse += best;
                double *sum_c = sum + (size_t)c*d;
                for (int j = 0; j < d; j++) sum_c[j] += xi[j];
                count[c] += 1;
            }
            t->assign += now_sec() - t0;
        } else {                                //two passes, timed apart
            for (int64_t i = 0; i < n; i++){    //pass 1: assign
                double best;
                lab[i] = nearest(ds->x + (size_t)i*d, centroids, k, d, &best);
                iter_sse += best;
            }
            double t1 = now_sec();
            t->assign += t1 - t0;
            for (int64_t i = 0; i < n; i++){    //pass 2: add
                const double *xi = ds->x + (size_t)i*d;
                double *sum_c = sum + (size_t)lab[i]*d;
                for (int j = 0; j < d; j++) sum_c[j] += xi[j];
                count[lab[i]] += 1;
            }
            t->update += now_sec() - t1;
        }

        double t2 = now_sec();
        double shift = update_centroids(centroids, sum, count, k, d);  //move centroids
        t->update += now_sec() - t2;
        last_sse = iter_sse;
        iters = it + 1;
        if (cfg->tol > 0 && shift < cfg->tol*cfg->tol) break;   //shift is squared
    }

    *sse = last_sse;
    //give memory back
    free_aligned(sum);
    free_aligned(count);
    if (lab != labels) free(lab);
    return iters;
}

//MAIN

int main(int argc, char **argv){
    double t_start = now_sec();
    Config cfg;
    int rc = cli_parse(argc, argv, &cfg);
    if (rc != 0) return rc > 0 ? 0 : 1;         //1 = --help
    Timing tm = {0};

    Dataset ds;                                 //read data
    double t0 = now_sec();
    if (dataset_load(cfg.input, &ds) != 0){
        fprintf(stderr, "cannot read %s\n", cfg.input);
        return 1;
    }
    tm.io = now_sec() - t0;
    if (ds.n < cfg.k){
        fprintf(stderr, "need n >= k\n");
        dataset_free(&ds);
        return 1;
    }

    int want = cfg.labels_out && strcmp(cfg.labels_out, "/dev/null") != 0;    //save labels?
    double *mu = alloc_aligned_doubles((size_t)cfg.k * ds.d);
    int32_t *labels = NULL;
    if (want) labels = malloc((size_t)ds.n * sizeof *labels);
    int code = 1;
    if (!mu || (want && !labels)) goto done;

    t0 = now_sec();                             //first centroids
    if (init_centroids(&ds, cfg.k, cfg.init, cfg.seed, cfg.init_file, mu) != 0) goto done;
    tm.init = now_sec() - t0;

    double sse = 0;
    int iters = kmeans_run(&ds, &cfg, mu, labels, &sse, &tm);
    if (iters < 0) goto done;
    if (want){
        t0 = now_sec();
        if (labels_save(cfg.labels_out, labels, ds.n) != 0) goto done;
        tm.io += now_sec() - t0;
    }
    tm.total = now_sec() - t_start;

    RunResult r = {"seq", "-", ds.n, ds.d, cfg.k, 1, iters, sse, tm};    //one line of json
    code = result_append_json(cfg.out, &cfg, &r) == 0 ? 0 : 1;
done:
    free(labels);
    free_aligned(mu);
    dataset_free(&ds);
    return code;
}
