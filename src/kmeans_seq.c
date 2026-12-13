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
    for (int c = 0; c < k; c++){                //try centroid 1->k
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