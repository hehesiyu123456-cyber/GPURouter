/* P1-C · native stamp/dedup hot path (GCC -O3 -shared, no MSVC required).
 *
 * Pure C99, Windows DLL via MinGW-W64.  No Python headers: ctypes ABI only.
 * Functions operate on raw int32 arrays and optionally write counts as int16,
 * exactly mirroring the NumPy `lin = ys*nx+xs; np.unique; bincount` patterns.
 * Every function returns 0 on success, -1 on invalid arguments.  The Python
 * wrapper falls back to the original NumPy code whenever the DLL is absent or
 * a call returns non-zero, so the OFF path is byte-for-byte unchanged.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Dedup a linear index array and sum an optional float weight per unique key.
 * P2-B: O(n) open-addressing hash accumulation in ORIGINAL input order, then
 * sort only the unique keys into np.unique order.  This is both faster than
 * the Phase-1 qsort-of-n path and *closer* to np.bincount: NumPy accumulates
 * each bin's weights in original array order, which the hash path preserves.
 * Input arrays are NOT modified.  `out_lin`/`out_counts` have room for n.
 */
typedef struct { int32_t k; double w; } GrPair;
static int gr_pair_cmp(const void *a, const void *b) {
    int32_t ka = ((const GrPair *)a)->k, kb = ((const GrPair *)b)->k;
    return (ka > kb) - (ka < kb);
}

int gr_dedup_sum_i32f32(
    const int32_t *lin, const double *w, int32_t n,
    int32_t *out_lin, int16_t *out_counts, int32_t *out_unique)
{
    if (!lin || !out_lin || !out_counts || !out_unique || n < 0) return -1;
    if (n == 0) { *out_unique = 0; return 0; }

    /* Power-of-two hash table with >= 2n slots keeps load factor <= 0.5. */
    uint32_t cap = 2;
    while (cap < (uint32_t)n * 2) cap <<= 1;
    int32_t *keys = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    double *sums = (double *)malloc((size_t)cap * sizeof(double));
    unsigned char *used = (unsigned char *)calloc(cap, 1);
    GrPair *uniq = (GrPair *)malloc((size_t)n * sizeof(GrPair));
    if (!keys || !sums || !used || !uniq) {
        free(keys); free(sums); free(used); free(uniq);
        return -1;
    }
    const uint32_t mask = cap - 1;
    int32_t u = 0;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t k = lin[i];
        const double wi = w ? w[i] : 1.0;
        uint32_t h = (uint32_t)k * 2654435761u & mask;
        for (;;) {
            if (!used[h]) {
                used[h] = 1; keys[h] = k; sums[h] = wi;
                uniq[u].k = k; uniq[u].w = 0.0; /* real sum copied below */
                ++u;
                break;
            }
            if (keys[h] == k) { sums[h] += wi; break; }
            h = (h + 1) & mask;
        }
    }
    /* Copy final sums into the compact unique array, then sort by key. */
    for (int32_t j = 0; j < u; ++j) {
        uint32_t h = (uint32_t)uniq[j].k * 2654435761u & mask;
        while (keys[h] != uniq[j].k) h = (h + 1) & mask;
        uniq[j].w = sums[h];
    }
    qsort(uniq, (size_t)u, sizeof(GrPair), gr_pair_cmp);
    for (int32_t j = 0; j < u; ++j) {
        out_lin[j] = uniq[j].k;
        out_counts[j] = (int16_t)uniq[j].w;
    }
    free(keys); free(sums); free(used); free(uniq);
    *out_unique = u;
    return 0;
}

/* P2-B: native capsule rasterisation of a polyline, exact mirror of
 * GridField.rasterize_polyline_indices (double-precision per-cell minimum
 * squared distance to each segment).  Output is row-major (gy, gx), exactly
 * the order produced by numpy.nonzero. */
int gr_polyline_indices(
    const double *pts, int32_t npts, double radius,
    double ox, double oy, double pitch, int32_t nx, int32_t ny,
    int32_t *out_ys, int32_t *out_xs, int32_t out_cap)
{
    if (!pts || !out_ys || !out_xs || npts < 2 || radius <= 0.0 ||
        pitch <= 0.0 || nx <= 0 || ny <= 0) return -1;
    double minx = pts[0], maxx = pts[0], miny = pts[1], maxy = pts[1];
    for (int32_t i = 1; i < npts; ++i) {
        double x = pts[i * 2], y = pts[i * 2 + 1];
        if (x < minx) minx = x; if (x > maxx) maxx = x;
        if (y < miny) miny = y; if (y > maxy) maxy = y;
    }
    int32_t gx0 = (int32_t)floor((minx - radius - ox) / pitch);
    int32_t gy0 = (int32_t)floor((miny - radius - oy) / pitch);
    int32_t gx1 = (int32_t)ceil((maxx + radius - ox) / pitch);
    int32_t gy1 = (int32_t)ceil((maxy + radius - oy) / pitch);
    if (gx0 < 0) gx0 = 0; if (gy0 < 0) gy0 = 0;
    if (gx1 > nx - 1) gx1 = nx - 1; if (gy1 > ny - 1) gy1 = ny - 1;
    if (gx1 < gx0 || gy1 < gy0) return 0;
    const double rr = radius * radius;
    int32_t n = 0;
    for (int32_t gy = gy0; gy <= gy1; ++gy) {
        const double cy = oy + (double)gy * pitch;
        for (int32_t gx = gx0; gx <= gx1; ++gx) {
            const double cx = ox + (double)gx * pitch;
            double best = HUGE_VAL;
            for (int32_t s = 0; s < npts - 1; ++s) {
                const double ax = pts[s * 2], ay = pts[s * 2 + 1];
                const double bx = pts[(s + 1) * 2], by = pts[(s + 1) * 2 + 1];
                const double vx = bx - ax, vy = by - ay;
                const double dd = vx * vx + vy * vy;
                double d2;
                if (dd <= 0.0) {
                    const double dx = cx - ax, dy = cy - ay;
                    d2 = dx * dx + dy * dy;
                } else {
                    double t = ((cx - ax) * vx + (cy - ay) * vy) / dd;
                    if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
                    const double dx = cx - ax - t * vx;
                    const double dy = cy - ay - t * vy;
                    d2 = dx * dx + dy * dy;
                }
                if (d2 < best) best = d2;
            }
            if (best <= rr) {
                if (n >= out_cap) return -2;
                out_ys[n] = gy; out_xs[n] = gx; ++n;
            }
        }
    }
    return n;
}

/* Rect disjointness test matching Python `_rects_disjoint`: closed rectangles
 * that merely touch count as overlapping.  roi = (x0,y0,x1,y1) float64.  */
int gr_rects_disjoint(const double *a, const double *b)
{
    return (a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]) ? 1 : 0;
}

/* Rasterise a disk into grid indices: conservative Euclidean disk superset of
 * Shapely's inscribed buffer polygon (matches rasterize_disk_indices exactly).
 * For each candidate row, contiguous runs of inside cells are emitted as
 * (gy, gx0, gx1) triples so Python expands them into per-cell indices.
 * `out_runs` capacity = nrows * 1 run per row (worst case each row one run).
 * Returns number of runs, or -1 on invalid args. */
int gr_disk_indices(
    double cx, double cy, double radius, double ox, double oy, double pitch,
    int32_t nx, int32_t ny, int32_t *out_ys, int32_t *out_xs, int32_t out_cap)
{
    if (!out_ys || !out_xs || radius <= 0.0 || pitch <= 0.0 || nx <= 0 || ny <= 0) return -1;
    int32_t gx0 = (int32_t)floor((cx - radius - ox) / pitch);
    int32_t gy0 = (int32_t)floor((cy - radius - oy) / pitch);
    int32_t gx1 = (int32_t)ceil((cx + radius - ox) / pitch);
    int32_t gy1 = (int32_t)ceil((cy + radius - oy) / pitch);
    if (gx0 < 0) gx0 = 0; if (gy0 < 0) gy0 = 0;
    if (gx1 > nx - 1) gx1 = nx - 1; if (gy1 > ny - 1) gy1 = ny - 1;
    if (gx1 < gx0 || gy1 < gy0) return 0;
    const double rr = radius * radius;
    int32_t n = 0;
    for (int32_t gy = gy0; gy <= gy1; ++gy) {
        double dy = oy + (double)gy * pitch - cy;
        double dy2 = dy * dy;
        if (dy2 > rr) continue;
        for (int32_t gx = gx0; gx <= gx1; ++gx) {
            double dx = ox + (double)gx * pitch - cx;
            if (dx * dx + dy2 <= rr) {
                if (n >= out_cap) return -2;
                out_ys[n] = gy; out_xs[n] = gx; ++n;
            }
        }
    }
    return n;
}

