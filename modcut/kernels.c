/* Kernels of ModCut++: coordinate ascent on X = F F^T, rounding, leaf alignment and
 * single-node moves. A graph is given in CSR form (ptr, adj), with optional edge
 * weights (weight == NULL for an unweighted graph), node degrees deg and M2 = 2m. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef int64_t idx;
typedef int32_t node;

/* One sweep of coordinate ascent over the rows of F in the given order. The vector
 * mean = sum_i p_i v_i is updated along the way and recomputed at the end. */
void sweep(idx n, const idx *ptr, const node *adj, const float *weight, const double *deg, double M2,
           idx k, float *F, double *mean, const node *order) {
    float *g = malloc(k * sizeof(float));
    float *mu = malloc(k * sizeof(float));
    for (idx c = 0; c < k; c++) mu[c] = mean[c];
    for (idx q = 0; q < n; q++) {
        idx i = order[q];
        float *vi = F + i * k;
        if (deg[i] <= 0) continue;
        float d = (float)deg[i], p = (float)(deg[i] / M2);
        for (idx c = 0; c < k; c++) g[c] = -d * (mu[c] - p * vi[c]);
        for (idx e = ptr[i]; e < ptr[i + 1]; e++) {
            const float *vj = F + (idx)adj[e] * k;
            float w = weight ? weight[e] : 1.f;
            for (idx c = 0; c < k; c++) g[c] += w * vj[c];
        }
        float norm = 0;
        for (idx c = 0; c < k; c++) norm += g[c] * g[c];
        norm = sqrtf(norm);
        if (norm < 1e-30f) continue;
        norm = 1.f / norm;
        for (idx c = 0; c < k; c++) {
            float v = g[c] * norm;
            mu[c] += p * (v - vi[c]);
            vi[c] = v;
        }
    }
    for (idx c = 0; c < k; c++) {
        double t = 0;
        for (idx i = 0; i < n; i++) t += deg[i] / M2 * F[i * k + c];
        mean[c] = t;
    }
    free(g);
    free(mu);
}

/* Dual variables beta_i = (1/2) sum_j W_ij <v_i, v_j>, stored as beta_i / p_i.
 * Returns sum_i beta_i, which equals S(X). */
double dual(idx n, const idx *ptr, const node *adj, const float *weight, const double *deg, double M2,
            idx k, const float *F, const double *mean, double *beta_over_p) {
    double total = 0;
    for (idx i = 0; i < n; i++) {
        if (deg[i] <= 0) { beta_over_p[i] = 0; continue; }
        const float *vi = F + i * k;
        double a = 0, b = 0;
        for (idx e = ptr[i]; e < ptr[i + 1]; e++) {
            const float *vj = F + (idx)adj[e] * k;
            float x = 0;
            for (idx c = 0; c < k; c++) x += vi[c] * vj[c];
            a += (weight ? weight[e] : 1.0) * x;
        }
        for (idx c = 0; c < k; c++) b += vi[c] * mean[c];
        beta_over_p[i] = 0.5 * (a / deg[i] - b);
        total += beta_over_p[i] * deg[i] / M2;
    }
    return total;
}

/* xorshift128+ random numbers */
static uint64_t state[2];

static inline uint64_t next_u64(void) {
    uint64_t a = state[0], b = state[1];
    state[0] = b;
    a ^= a << 23;
    state[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
    return state[1] + b;
}

static inline double uniform(void) { return (next_u64() >> 11) * 0x1.0p-53; }

void set_seed(uint64_t x) {
    state[0] = x * 0x9E3779B97F4A7C15ULL + 1;
    state[1] = x ^ 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < 20; i++) next_u64();
}

/* Modularity of a two-way partition with labels s_i in {-1, 1}. */
double modularity(idx n, const idx *ptr, const node *adj, const float *weight, const double *deg, double M2,
                  const int8_t *s) {
    double inside = 0, vol = 0;
    for (idx i = 0; i < n; i++) {
        double t = 0;
        vol += deg[i] * s[i];
        for (idx e = ptr[i]; e < ptr[i + 1]; e++) t += (weight ? weight[e] : 1.0) * s[adj[e]];
        inside += t * s[i];
    }
    return 0.5 * (inside / M2 - (vol / M2) * (vol / M2));
}

/* Step 4: single-node moves until no move improves the modularity. With best != 0 the
 * best move is taken each time, otherwise the nodes are scanned in order. */
double refine(idx n, const idx *ptr, const node *adj, const float *weight, const double *deg, double M2,
              int8_t *s, int best) {
    double *field = malloc(n * sizeof(double)), vol = 0, m = M2 / 2;
    for (idx i = 0; i < n; i++) {
        double t = 0;
        vol += deg[i] * s[i];
        for (idx e = ptr[i]; e < ptr[i + 1]; e++) t += (weight ? weight[e] : 1.0) * s[adj[e]];
        field[i] = t;
    }
#define GAIN(i) (-s[i] * field[i] / m + (deg[i] * s[i] * vol - deg[i] * deg[i]) / (2 * m * m))
#define FLIP(i)                                                                                        \
    {                                                                                                  \
        vol -= 2 * deg[i] * s[i];                                                                      \
        for (idx e = ptr[i]; e < ptr[i + 1]; e++) field[adj[e]] -= 2 * (weight ? weight[e] : 1.0) * s[i]; \
        s[i] = -s[i];                                                                                  \
    }
    if (best) {
        for (;;) {
            idx arg = -1;
            double top = 1e-13;
            for (idx i = 0; i < n; i++) {
                double x = GAIN(i);
                if (x > top) { top = x; arg = i; }
            }
            if (arg < 0) break;
            FLIP(arg);
        }
    } else {
        int changed = 1;
        while (changed) {
            changed = 0;
            for (idx i = 0; i < n; i++)
                if (GAIN(i) > 1e-13) { FLIP(i); changed = 1; }
        }
    }
    free(field);
    return modularity(n, ptr, adj, weight, deg, M2, s);
}

/* Steps 2 and 3: draw one candidate with the hyperplane rule (clipped == 0) or the clipped
 * rule with threshold tau. If align != 0, place every leaf on the side of its neighbour. */
double candidate(idx n, const idx *ptr, const node *adj, const float *weight, const double *deg, double M2,
                 idx k, const float *F, int clipped, double tau, int align, int8_t *s) {
    float *g = malloc(k * sizeof(float));
    for (idx c = 0; c < k; c++) {
        double a = uniform(), b = uniform();
        g[c] = sqrt(-2 * log(1 - a)) * cos(6.283185307179586 * b);
    }
    for (idx i = 0; i < n; i++) {
        const float *v = F + i * k;
        float z = 0;
        for (idx c = 0; c < k; c++) z += g[c] * v[c];
        if (!clipped) {
            s[i] = z >= 0 ? 1 : -1;
        } else {
            double u = z / tau;
            u = u > 1 ? 1 : u < -1 ? -1 : u;
            s[i] = uniform() < 0.5 * (1 + u) ? 1 : -1;
        }
    }
    if (align && !weight)
        for (idx i = 0; i < n; i++)
            if (ptr[i + 1] - ptr[i] == 1) {
                idx j = adj[ptr[i]];
                if (ptr[j + 1] - ptr[j] > 1 || j < i) s[i] = s[j];
            }
    free(g);
    return modularity(n, ptr, adj, weight, deg, M2, s);
}
