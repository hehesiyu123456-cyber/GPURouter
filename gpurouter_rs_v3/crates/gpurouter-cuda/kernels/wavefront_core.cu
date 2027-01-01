// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Auto-extracted by tools/compile_ptx.py (build-time only).
#if defined(WAVE5_FP16)
#define W5_FINITE_MAX 60000.0f
#else
#define W5_FINITE_MAX 1.0e30f
#endif
#if defined(WAVE5_FP16)
// Minimal IEEE-754 binary16 with float conversion helpers; avoids any external
// CUDA toolkit header dependency on the NVRTC compile path.
struct __half_w5 {
    unsigned short raw;
    __device__ __forceinline__ __half_w5() : raw(0) {}
    __device__ __forceinline__ __half_w5(float f) {
        unsigned int x = *reinterpret_cast<unsigned int*>(&f);
        unsigned int sign = (x >> 16) & 0x8000u;
        int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
        unsigned int mant = x & 0x7fffffu;
        if (exp <= 0) { raw = (unsigned short)sign; }
        else if (exp >= 31) { raw = (unsigned short)(sign | 0x7c00u); }
        else { raw = (unsigned short)(sign | (exp << 10) | (mant >> 13)); }
    }
    __device__ __forceinline__ operator float() const {
        unsigned int sign = (unsigned int)(raw & 0x8000u) << 16;
        unsigned int exp = (raw >> 10) & 0x1fu;
        unsigned int mant = (unsigned int)(raw & 0x03ffu) << 13;
        unsigned int x;
        if (exp == 0) { x = sign; }
        else if (exp == 31) { x = sign | 0x7f800000u | mant; }
        else { x = sign | ((exp - 15 + 127) << 23) | mant; }
        return *reinterpret_cast<float*>(&x);
    }
    __device__ __forceinline__ __half_w5& operator=(float f) {
        *this = __half_w5(f);
        return *this;
    }
    __device__ __forceinline__ __half_w5& operator+=(float f) {
        *this = __half_w5((float)(*this) + f);
        return *this;
    }
    __device__ __forceinline__ __half_w5 operator+(float f) const {
        return __half_w5((float)(*this) + f);
    }
    __device__ __forceinline__ __half_w5 operator+(const __half_w5& o) const {
        return __half_w5((float)(*this) + (float)o);
    }
    __device__ __forceinline__ bool operator<(float f) const { return (float)(*this) < f; }
    __device__ __forceinline__ bool operator<(const __half_w5& o) const { return (float)(*this) < (float)o; }
    __device__ __forceinline__ bool operator>(float f) const { return (float)(*this) > f; }
};
typedef __half_w5 dist_t;
#else
typedef float dist_t;
#endif
__device__ __forceinline__ float w5_dist_in(const dist_t* p, size_t i) {
    float v = (float)p[i];
    return v < W5_FINITE_MAX ? v : 1.0e30f;
}
__device__ __forceinline__ void w5_dist_out(dist_t* p, size_t i, float v) {
    p[i] = (v < W5_FINITE_MAX) ? dist_t(v) : dist_t(W5_FINITE_MAX);
}
extern "C" __global__
void fill_dist_kernel(dist_t* __restrict__ buf, const dist_t val, const size_t n)
{
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) buf[i] = val;
}

extern "C" __global__
void wavefront_relax_step(
    const dist_t* __restrict__ dist_in,
    dist_t* __restrict__ dist_out,
    const unsigned char* __restrict__ passable,
    const unsigned char* __restrict__ via_ok,
    const float* __restrict__ cell_mult,
    const float* __restrict__ h_pen,
    const float* __restrict__ v_pen,
    const int nl,
    const int ny,
    const int nx,
    const float pitch,
    const float via_cost,
    const int rx0, const int ry0, const int rx1, const int ry1,
    int* __restrict__ changed_flag
) {
    const int gx = rx0 + blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = ry0 + blockIdx.y * blockDim.y + threadIdx.y;
    const int l  = blockIdx.z;
    if (gx > rx1 || gy > ry1 || l >= nl) return;

    const size_t plane = (size_t)ny * (size_t)nx;
    const size_t idx = (size_t)l * plane + (size_t)gy * (size_t)nx + (size_t)gx;

    if (passable[idx] == 0) return;

    float best = 1.0e30f;
    const float mult = cell_mult[idx];
    const float step_h = pitch * h_pen[l] * mult;
    const float step_v = pitch * v_pen[l] * mult;
    const float step_d = pitch * 1.41421356f * 0.5f * (h_pen[l] + v_pen[l]) * mult;

    if (gx > rx0) { float c = w5_dist_in(dist_in, idx - 1) + step_h; if (c < best) best = c; }
    if (gx < rx1) { float c = w5_dist_in(dist_in, idx + 1) + step_h; if (c < best) best = c; }
    if (gy > ry0) { float c = w5_dist_in(dist_in, idx - nx) + step_v; if (c < best) best = c; }
    if (gy < ry1) { float c = w5_dist_in(dist_in, idx + nx) + step_v; if (c < best) best = c; }

    if (gx > rx0 && gy > ry0) { float c = w5_dist_in(dist_in, idx - nx - 1) + step_d; if (c < best) best = c; }
    if (gx < rx1 && gy > ry0) { float c = w5_dist_in(dist_in, idx - nx + 1) + step_d; if (c < best) best = c; }
    if (gx > rx0 && gy < ry1) { float c = w5_dist_in(dist_in, idx + nx - 1) + step_d; if (c < best) best = c; }
    if (gx < rx1 && gy < ry1) { float c = w5_dist_in(dist_in, idx + nx + 1) + step_d; if (c < best) best = c; }

    const size_t xy_idx = (size_t)gy * (size_t)nx + (size_t)gx;
    if (via_ok[xy_idx] != 0) {
        for (int l2 = 0; l2 < nl; ++l2) {
            if (l2 == l) continue;
            float c = w5_dist_in(dist_in, (size_t)l2 * plane + xy_idx) + via_cost;
            if (c < best) best = c;
        }
    }

    if (best < W5_FINITE_MAX) w5_dist_out(dist_out, idx, best);
    if (best < w5_dist_in(dist_in, idx) - 1e-4f) {
        *changed_flag = 1;
    }
}

extern "C" __global__
void wavefront_relax_resident(
    const dist_t* __restrict__ dist_in,
    dist_t* __restrict__ dist_out,
    const unsigned char* __restrict__ hard_perm,
    const unsigned char* __restrict__ hard_hole,
    const short* __restrict__ static_neck,
    const short* __restrict__ static_wide,
    const short* __restrict__ static_via,
    const short* __restrict__ demand_trk,
    const short* __restrict__ demand_via,
    const short* __restrict__ demand_drl,
    const unsigned char* __restrict__ term_open,
    const unsigned char* __restrict__ own_via_open,
    const float* __restrict__ history_cost,
    const float* __restrict__ h_pen,
    const float* __restrict__ v_pen,
    const int nl,
    const int ny,
    const int nx,
    const float pitch,
    const float via_cost,
    const float p_fac,
    const float wide_pen,
    const int strict_hard,
    const int rx0, const int ry0, const int rx1, const int ry1,
    int* __restrict__ changed_flag,
    const unsigned char* __restrict__ blk_active_prev,
    unsigned char* __restrict__ blk_active_next,
    const int gd_x, const int gd_y,
    const int use_list,
    const int* __restrict__ blk_list,
    const int n_run,
    const int* __restrict__ blk_count
) {
    // ---------------------------------------------------------------
    // Frontier-driven block skipping + compacted launch.
    // A cell can only improve if some 8-neighbour (same layer) or some
    // via-neighbour (same xy, other layer) changed in the previous
    // iteration. So a 16x16 block only has to run when any block in its
    // 3x3 xy neighbourhood — on ANY layer — was active last iteration.
    // Skipped blocks keep their previous distance, which is provably
    // identical to what a full relaxation would have written (dist is
    // monotonically non-increasing, so "no neighbour changed" implies
    // "no cell here changes").
    //
    // `compact_run_blocks` collects those blocks into `blk_list`, so the
    // relax kernel is launched over the frontier only. Without this the
    // launch alone cost ~0.87 ms on a full-board grid (64k blocks) even
    // when every block exits immediately.
    // ---------------------------------------------------------------
    int my_blk;
    if (use_list == 1) {
        if ((int)blockIdx.x >= n_run) return;
        my_blk = blk_list[blockIdx.x];
    } else if (use_list == 2) {
        // GPUROUTER_FAST_WAVEFRONT=1: device-side n_run. The launch covers the
        // worst-case block count, but every block beyond the compacted frontier
        // length (read from device memory, NO host sync) exits after one load.
        if ((int)blockIdx.x >= blk_count[0]) return;
        my_blk = blk_list[blockIdx.x];
    } else {
        my_blk = (int)(blockIdx.z * gd_y * gd_x + blockIdx.y * gd_x + blockIdx.x);
    }
    const int blk_plane = gd_x * gd_y;
    const int bz = my_blk / blk_plane;
    const int b_rem = my_blk - bz * blk_plane;
    const int by = b_rem / gd_x;
    const int bx = b_rem - by * gd_x;
    const size_t blk_idx = (size_t)my_blk;

    // S6-2: the 3x3 x nl neighbourhood activity test used to run entirely on
    // thread (0,0) as up to 72 *sequential* global loads while the other 1023
    // threads idled at __syncthreads().  With 8 layers that serial scan was a
    // measurable share of every wavefront step.  Spread the checks over the
    // whole block so they issue in parallel; the reduction is a single shared
    // atomic and the answer is bit-identical to the old sequential scan.
    __shared__ int s_run;
    if (threadIdx.x == 0 && threadIdx.y == 0) s_run = 0;
    __syncthreads();
    {
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int n_chk = nl * 9;
        if (tid < n_chk) {
            const int dz = tid / 9;
            const int d = tid - dz * 9;
            const int dy = d / 3 - 1;
            const int dx = d - (d / 3) * 3 - 1;
            const int yy = by + dy;
            const int xx = bx + dx;
            if (yy >= 0 && yy < gd_y && xx >= 0 && xx < gd_x) {
                if (blk_active_prev[(size_t)dz * blk_plane + (size_t)yy * gd_x + xx] != 0) {
                    atomicMax(&s_run, 1);
                }
            }
        }
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) blk_active_next[blk_idx] = 0;
    __syncthreads();
    if (!s_run) return;

    const int gx = rx0 + bx * blockDim.x + threadIdx.x;
    const int gy = ry0 + by * blockDim.y + threadIdx.y;
    const int l  = bz;
    if (gx > rx1 || gy > ry1 || l >= nl) return;

    const size_t plane = (size_t)ny * (size_t)nx;
    const size_t xy_idx = (size_t)gy * (size_t)nx + (size_t)gx;
    const size_t idx = (size_t)l * plane + xy_idx;

    const float cur = w5_dist_in(dist_in, idx);
    const bool is_term = (term_open[idx] != 0);
    bool pass = is_term || (hard_perm[idx] == 0 && static_neck[idx] <= 0);
    if (strict_hard && !is_term && demand_trk[idx] > 0) {
        pass = false;
    }
    if (!pass) {
        w5_dist_out(dist_out, idx, cur);
        return;
    }

    float mult = history_cost[idx];
    if (!strict_hard) {
        const float dt = demand_trk[idx] > 0 ? (float)demand_trk[idx] : 0.0f;
        const float dv = demand_via[xy_idx] > 0 ? (float)demand_via[xy_idx] : 0.0f;
        mult *= (1.0f + p_fac * (dt + 0.5f * dv));
    }
    if (wide_pen > 1.01f && static_wide[idx] > 0) {
        mult *= wide_pen;
    }

    float best = (cur < W5_FINITE_MAX) ? cur : 1.0e30f;
    const float step_h = pitch * h_pen[l] * mult;
    const float step_v = pitch * v_pen[l] * mult;
    const float step_d = pitch * 1.41421356f * 0.5f * (h_pen[l] + v_pen[l]) * mult;

    if (gx > rx0) { float c = w5_dist_in(dist_in, idx - 1) + step_h; if (c < best) best = c; }
    if (gx < rx1) { float c = w5_dist_in(dist_in, idx + 1) + step_h; if (c < best) best = c; }
    if (gy > ry0) { float c = w5_dist_in(dist_in, idx - nx) + step_v; if (c < best) best = c; }
    if (gy < ry1) { float c = w5_dist_in(dist_in, idx + nx) + step_v; if (c < best) best = c; }

    if (gx > rx0 && gy > ry0) { float c = w5_dist_in(dist_in, idx - nx - 1) + step_d; if (c < best) best = c; }
    if (gx < rx1 && gy > ry0) { float c = w5_dist_in(dist_in, idx - nx + 1) + step_d; if (c < best) best = c; }
    if (gx > rx0 && gy < ry1) { float c = w5_dist_in(dist_in, idx + nx - 1) + step_d; if (c < best) best = c; }
    if (gx < rx1 && gy < ry1) { float c = w5_dist_in(dist_in, idx + nx + 1) + step_d; if (c < best) best = c; }

    const bool vok = (own_via_open[xy_idx] != 0) ||
        (hard_hole[xy_idx] == 0 && static_via[xy_idx] <= 0 && demand_drl[xy_idx] <= 0 &&
         (!strict_hard || demand_via[xy_idx] <= 0));
    if (vok) {
        const float v_cong = (!strict_hard && own_via_open[xy_idx] == 0 && demand_via[xy_idx] > 0)
            ? (p_fac * 24.0f * (float)demand_via[xy_idx])
            : 0.0f;
        for (int l2 = 0; l2 < nl; ++l2) {
            if (l2 == l) continue;
            float c = w5_dist_in(dist_in, (size_t)l2 * plane + xy_idx) + via_cost + v_cong;
            if (c < best) best = c;
        }
    }

    if (best < W5_FINITE_MAX) w5_dist_out(dist_out, idx, best);
    if (best < w5_dist_in(dist_in, idx) - 1e-4f) {
        *changed_flag = 1;
        blk_active_next[blk_idx] = 1;
    }
}

extern "C" __global__
void compact_run_blocks(
    const unsigned char* __restrict__ blk_active_prev,
    unsigned char* __restrict__ blk_active_next,
    int* __restrict__ blk_list,
    int* __restrict__ blk_count,
    const int nl,
    const int gd_x,
    const int gd_y
) {
    const int plane = gd_x * gd_y;
    const int total = nl * plane;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    // Blocks that are not launched this round must not keep a stale "active"
    // flag from two iterations ago (the two bitmaps are swapped, not cleared).
    blk_active_next[idx] = 0;
    const int z = idx / plane;
    const int rem = idx - z * plane;
    const int by = rem / gd_x;
    const int bx = rem - by * gd_x;

    int run = 0;
    for (int dz = 0; dz < nl && !run; ++dz) {
        const int base = dz * plane;
        for (int dy = -1; dy <= 1 && !run; ++dy) {
            const int yy = by + dy;
            if (yy < 0 || yy >= gd_y) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const int xx = bx + dx;
                if (xx < 0 || xx >= gd_x) continue;
                if (blk_active_prev[base + yy * gd_x + xx] != 0) {
                    run = 1;
                    break;
                }
            }
        }
    }
    if (run) {
        const int p = atomicAdd(blk_count, 1);
        blk_list[p] = idx;
    }
}

extern "C" __global__
void backtrack_resident_kernel(
    const dist_t* __restrict__ dist,
    const unsigned char* __restrict__ hard_hole,
    const short* __restrict__ static_via,
    const short* __restrict__ demand_via,
    const short* __restrict__ demand_drl,
    const unsigned char* __restrict__ own_via_open,
    const int strict_hard,
    const int nl,
    const int ny,
    const int nx,
    const int* __restrict__ targets,
    const int num_targets,
    const int max_steps,
    int* __restrict__ out_path,
    int* __restrict__ out_len
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const size_t plane = (size_t)ny * (size_t)nx;
    float best_v = 5.0e5f;
    int best_l = -1, best_gy = -1, best_gx = -1;

    for (int i = 0; i < num_targets; ++i) {
        int tl = targets[i * 3 + 0];
        int tx = targets[i * 3 + 1];
        int ty = targets[i * 3 + 2];
        if (tl >= 0 && tl < nl && tx >= 0 && tx < nx && ty >= 0 && ty < ny) {
            float v = w5_dist_in(dist, (size_t)tl * plane + (size_t)ty * nx + tx);
            if (v < best_v) {
                best_v = v;
                best_l = tl; best_gy = ty; best_gx = tx;
            }
        }
    }
    if (best_l < 0) {
        *out_len = 0;
        return;
    }

    const int dxs[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dys[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    int l = best_l, gy = best_gy, gx = best_gx;
    float cur_v = best_v;
    int count = 0;
    out_path[0] = l; out_path[1] = gx; out_path[2] = gy;
    count = 1;

    for (int step = 0; step < max_steps - 1; ++step) {
        if (cur_v <= 1e-4f) {
            *out_len = count;
            return;
        }
        float next_v = cur_v - 1e-4f;
        int next_kind = 9;
        int nl_best = -1, ngy_best = -1, ngx_best = -1;

        for (int d = 0; d < 8; ++d) {
            int nx_c = gx + dxs[d];
            int ny_c = gy + dys[d];
            if (nx_c >= 0 && nx_c < nx && ny_c >= 0 && ny_c < ny) {
                float nv = w5_dist_in(dist, (size_t)l * plane + (size_t)ny_c * nx + nx_c);
                if (nv < next_v || (nv <= next_v + 1e-6f && next_kind > 0)) {
                    next_v = nv; next_kind = 0;
                    nl_best = l; ngy_best = ny_c; ngx_best = nx_c;
                }
            }
        }

        const size_t xy_idx = (size_t)gy * (size_t)nx + (size_t)gx;
        const bool vok = (own_via_open[xy_idx] != 0) ||
            (hard_hole[xy_idx] == 0 && static_via[xy_idx] <= 0 && demand_drl[xy_idx] <= 0 &&
             (!strict_hard || demand_via[xy_idx] <= 0));
        if (vok) {
            for (int l2 = 0; l2 < nl; ++l2) {
                if (l2 == l) continue;
                float nv = w5_dist_in(dist, (size_t)l2 * plane + xy_idx);
                if (nv < next_v - 1e-6f) {
                    next_v = nv; next_kind = 1;
                    nl_best = l2; ngy_best = gy; ngx_best = gx;
                }
            }
        }

        if (nl_best < 0) {
            *out_len = 0;
            return;
        }
        cur_v = next_v;
        l = nl_best; gy = ngy_best; gx = ngx_best;
        out_path[count * 3 + 0] = l;
        out_path[count * 3 + 1] = gx;
        out_path[count * 3 + 2] = gy;
        count += 1;
    }
    *out_len = 0;
}

extern "C" __global__
void scatter_add_i16_roi_cnts(
    short* __restrict__ grid,
    const int li,
    const int ny,
    const int nx,
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const short* __restrict__ cnts,
    const int n,
    const int rx0, const int ry0, const int rx1, const int ry1,
    const int sign
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int x = xs[i];
    const int y = ys[i];
    if (x < rx0 || x > rx1 || y < ry0 || y > ry1) return;
    const size_t idx = ((size_t)li * (size_t)ny + (size_t)y) * (size_t)nx + (size_t)x;
    grid[idx] = (short)((int)grid[idx] + sign * (int)cnts[i]);
}

extern "C" __global__
void scatter_add_i16_roi_const(
    short* __restrict__ grid,
    const int li,
    const int ny,
    const int nx,
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const int n,
    const int rx0, const int ry0, const int rx1, const int ry1,
    const int delta
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int x = xs[i];
    const int y = ys[i];
    if (x < rx0 || x > rx1 || y < ry0 || y > ry1) return;
    const size_t idx = ((size_t)li * (size_t)ny + (size_t)y) * (size_t)nx + (size_t)x;
    grid[idx] = (short)((int)grid[idx] + delta);
}

/* ------------------------------------------------------------------------- */
/* v2.3 · GPUROUTER_V23_FAST_DEMAND (opt-in, default OFF)                     */
/* Deterministic flat i16 scatter kernels for the sparse demand / halo /      */
/* switch-open-net updates.  Every cell is touched by at most ONE thread in   */
/* each call (the caller passes a deduplicated index vector), so no atomic    */
/* float add and no order-dependent accumulation exists: the result is        */
/* bit-identical to the CuPy fancy-index `grid[li, ys, xs] += delta` it       */
/* replaces.  The `li`/`ys`/`xs` triple addresses the grid directly, which    */
/* avoids CuPy's per-element broadcast index build (1.6 ms -> 0.009 ms).      */
/* ------------------------------------------------------------------------- */
extern "C" __global__
void fd_scatter_i16_const(
    short* __restrict__ grid,
    const int nl,
    const int li,
    const int ny,
    const int nx,
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const int n,
    const int delta
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int y = ys[i];
    const int x = xs[i];
    if (li < 0 || li >= nl || y < 0 || y >= ny || x < 0 || x >= nx) return;
    const long long p = ((long long)li * (long long)ny + (long long)y) * (long long)nx + (long long)x;
    grid[p] = (short)((int)grid[p] + delta);
}

extern "C" __global__
void fd_scatter_i16_cnts(
    short* __restrict__ grid,
    const int nl,
    const int li,
    const int ny,
    const int nx,
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const short* __restrict__ cnts,
    const int n,
    const int sign
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int y = ys[i];
    const int x = xs[i];
    if (li < 0 || li >= nl || y < 0 || y >= ny || x < 0 || x >= nx) return;
    const long long p = ((long long)li * (long long)ny + (long long)y) * (long long)nx + (long long)x;
    grid[p] = (short)((int)grid[p] + sign * (int)cnts[i]);
}

/* v2.3 · 2-D (ny x nx) variant for the via / drill demand grids. */
extern "C" __global__
void fd_scatter2d_i16_const(
    short* __restrict__ grid,
    const int ny,
    const int nx,
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const int n,
    const int delta
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int y = ys[i];
    const int x = xs[i];
    if (y < 0 || y >= ny || x < 0 || x >= nx) return;
    const long long p = (long long)y * (long long)nx + (long long)x;
    grid[p] = (short)((int)grid[p] + delta);
}

extern "C" __global__
void fd_scatter2d_i16_cnts(
    short* __restrict__ grid,
    const int ny,
    const int nx,
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const short* __restrict__ cnts,
    const int n,
    const int sign
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int y = ys[i];
    const int x = xs[i];
    if (y < 0 || y >= ny || x < 0 || x >= nx) return;
    const long long p = (long long)y * (long long)nx + (long long)x;
    grid[p] = (short)((int)grid[p] + sign * (int)cnts[i]);
}

/* v2.3 · disk-dilation COUNTS into a flat int32 scratch: one atomicAdd per   */
/* (source cell, disk offset) pair.  Atomic add on integers is commutative,   */
/* so the result is exactly the multiset count of covered offsets, identical  */
/* to the host `np.unique(..., return_counts=True)` path; the caller then     */
/* enumerates the non-zero cells in ascending flat order (= np.unique order). */
extern "C" __global__
void fd_disk_counts(
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const int n,
    const int* __restrict__ oy,
    const int* __restrict__ ox,
    const int noff,
    const int ny,
    const int nx,
    int* __restrict__ out
) {
    const long long total = (long long)n * (long long)noff;
    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total;
         t += (long long)gridDim.x * blockDim.x) {
        const int i = (int)(t / noff);
        const int j = (int)(t - (long long)i * noff);
        const long long ty = (long long)ys[i] + (long long)oy[j];
        const long long tx = (long long)xs[i] + (long long)ox[j];
        if (ty >= 0 && ty < ny && tx >= 0 && tx < nx)
            atomicAdd(&out[ty * (long long)nx + tx], 1);
    }
}

/* v2.3 · same disk dilation, but OR-ing one bit per layer into a packed     */
/* uint64 raster: a whole task (all layers) is grown in one pass and the     */
/* per-layer cells are unpacked afterwards, exactly like the host bit-sliced */
/* `dilate_binary_xp` path.  atomicOr is commutative; the final bitmask per  */
/* cell is the exact set of (source cell + disk offset) coverages.           */
extern "C" __global__
void fd_disk_or_bits(
    unsigned long long* __restrict__ out,
    const int* __restrict__ ys,
    const int* __restrict__ xs,
    const int n,
    const unsigned long long bit,
    const int* __restrict__ oy,
    const int* __restrict__ ox,
    const int noff,
    const int ny,
    const int nx
) {
    const long long total = (long long)n * (long long)noff;
    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total;
         t += (long long)gridDim.x * blockDim.x) {
        const int i = (int)(t / noff);
        const int j = (int)(t - (long long)i * noff);
        const long long ty = (long long)ys[i] + (long long)oy[j];
        const long long tx = (long long)xs[i] + (long long)ox[j];
        if (ty >= 0 && ty < ny && tx >= 0 && tx < nx)
            atomicOr(&out[ty * (long long)nx + tx], bit);
    }
}


extern "C" __global__
void init_batch_rois_kernel(
    dist_t* __restrict__ dist_a,
    dist_t* __restrict__ dist_b,
    const int nl,
    const int ny,
    const int nx,
    const int num_tasks,
    const int* __restrict__ rois,
    const dist_t inf_val
) {
    const int task_id = (int)blockIdx.z / nl;
    const int l       = (int)blockIdx.z % nl;
    if (task_id >= num_tasks || l >= nl) return;
    const int rx0 = rois[task_id * 4 + 0];
    const int ry0 = rois[task_id * 4 + 1];
    const int rx1 = rois[task_id * 4 + 2];
    const int ry1 = rois[task_id * 4 + 3];
    const int gx = rx0 + (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int gy = ry0 + (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (gx > rx1 || gy > ry1) return;
    const size_t idx = ((size_t)l * (size_t)ny + (size_t)gy) * (size_t)nx + (size_t)gx;
    w5_dist_out(dist_a, idx, inf_val);
    w5_dist_out(dist_b, idx, inf_val);
}

extern "C" __global__
void seed_batch_sources_kernel(
    const int* __restrict__ all_src,
    const int* __restrict__ src_task_ids,
    const int n_src,
    dist_t* __restrict__ dist_a,
    dist_t* __restrict__ dist_b,
    const int* __restrict__ rois,
    const int nl,
    const int ny,
    const int nx,
    const int bx_sz,
    const int by_sz,
    const int use_blk_skip,
    const int* __restrict__ task_blk_meta,
    unsigned char* __restrict__ blk_prev
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_src) return;
    const int t  = src_task_ids[i];
    const int l  = all_src[i * 3 + 0];
    const int gx = all_src[i * 3 + 1];
    const int gy = all_src[i * 3 + 2];
    const int rx0 = rois[t * 4 + 0];
    const int ry0 = rois[t * 4 + 1];
    const int rx1 = rois[t * 4 + 2];
    const int ry1 = rois[t * 4 + 3];
    if (l < 0 || l >= nl || gx < rx0 || gx > rx1 || gy < ry0 || gy > ry1) return;
    const size_t idx = ((size_t)l * (size_t)ny + (size_t)gy) * (size_t)nx + (size_t)gx;
    w5_dist_out(dist_a, idx, 0.0f);
    w5_dist_out(dist_b, idx, 0.0f);
    if (use_blk_skip) {
        const int blk_off = task_blk_meta[t * 3 + 0];
        const int gd_x    = task_blk_meta[t * 3 + 1];
        const int gd_y    = task_blk_meta[t * 3 + 2];
        const int sbx = (gx - rx0) / bx_sz;
        const int sby = (gy - ry0) / by_sz;
        if (sbx >= 0 && sbx < gd_x && sby >= 0 && sby < gd_y) {
            const size_t bidx = (size_t)blk_off + ((size_t)l * (size_t)gd_y + (size_t)sby) * (size_t)gd_x + (size_t)sbx;
            blk_prev[bidx] = 1;
        }
    }
}

extern "C" __global__
void wavefront_relax_batch_resident(
    const dist_t* __restrict__ dist_in,
    dist_t* __restrict__ dist_out,
    const unsigned char* __restrict__ hard_perm,
    const unsigned char* __restrict__ hard_hole,
    const short* __restrict__ static_neck,
    const short* __restrict__ static_wide,
    const short* __restrict__ static_via,
    const short* __restrict__ demand_trk,
    const short* __restrict__ demand_via,
    const short* __restrict__ demand_drl,
    const unsigned char* __restrict__ term_open,
    const unsigned char* __restrict__ own_via_open,
    const float* __restrict__ history_cost,
    const float* __restrict__ h_pen,
    const float* __restrict__ v_pen,
    const int nl,
    const int ny,
    const int nx,
    const float pitch,
    const int num_tasks,
    const int* __restrict__ rois,
    const float* __restrict__ via_costs,
    const float* __restrict__ p_facs,
    const float* __restrict__ wide_pens,
    const int* __restrict__ strict_hards,
    const int* __restrict__ task_active,
    int* __restrict__ task_changed,
    const int use_blk_skip,
    const int* __restrict__ task_blk_meta,
    const unsigned char* __restrict__ blk_active_prev,
    unsigned char* __restrict__ blk_active_next
) {
    const int task_id = (int)blockIdx.z / nl;
    const int l       = (int)blockIdx.z % nl;
    if (task_id >= num_tasks || l >= nl) return;
    if (task_active[task_id] == 0) return;

    const int rx0 = rois[task_id * 4 + 0];
    const int ry0 = rois[task_id * 4 + 1];
    const int rx1 = rois[task_id * 4 + 2];
    const int ry1 = rois[task_id * 4 + 3];

    const int bx = (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int gx0_blk = rx0 + bx * (int)blockDim.x;
    const int gy0_blk = ry0 + by * (int)blockDim.y;
    if (gx0_blk > rx1 || gy0_blk > ry1) return;

    size_t blk_idx = 0;
    if (use_blk_skip) {
        const int blk_off = task_blk_meta[task_id * 3 + 0];
        const int gd_x    = task_blk_meta[task_id * 3 + 1];
        const int gd_y    = task_blk_meta[task_id * 3 + 2];
        if (bx >= gd_x || by >= gd_y) return;
        const int blk_plane = gd_x * gd_y;
        blk_idx = (size_t)blk_off + (size_t)l * (size_t)blk_plane + (size_t)by * (size_t)gd_x + (size_t)bx;

        __shared__ int s_run;
        if (threadIdx.x == 0 && threadIdx.y == 0) s_run = 0;
        __syncthreads();
        {
            const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
            const int bthreads = (int)(blockDim.x * blockDim.y);
            const int n_chk = nl * 9;
            for (int chk = tid; chk < n_chk; chk += bthreads) {
                const int dz = chk / 9;
                const int d = chk - dz * 9;
                const int dy = d / 3 - 1;
                const int dx = d - (d / 3) * 3 - 1;
                const int yy = by + dy;
                const int xx = bx + dx;
                if (yy >= 0 && yy < gd_y && xx >= 0 && xx < gd_x) {
                    if (blk_active_prev[(size_t)blk_off + (size_t)dz * (size_t)blk_plane + (size_t)yy * (size_t)gd_x + (size_t)xx] != 0) {
                        atomicMax(&s_run, 1);
                    }
                }
            }
        }
        if (threadIdx.x == 0 && threadIdx.y == 0) blk_active_next[blk_idx] = 0;
        __syncthreads();
        if (!s_run) return;
    }

    const int gx = gx0_blk + (int)threadIdx.x;
    const int gy = gy0_blk + (int)threadIdx.y;
    if (gx > rx1 || gy > ry1) return;

    const size_t plane = (size_t)ny * (size_t)nx;
    const size_t xy_idx = (size_t)gy * (size_t)nx + (size_t)gx;
    const size_t idx = (size_t)l * plane + xy_idx;

    const float cur = w5_dist_in(dist_in, idx);
    const int strict_hard = strict_hards[task_id];
    const bool is_term = (term_open[idx] != 0);
    bool pass = is_term || (hard_perm[idx] == 0 && static_neck[idx] <= 0);
    if (strict_hard && !is_term && demand_trk[idx] > 0) {
        pass = false;
    }
    if (!pass) {
        w5_dist_out(dist_out, idx, cur);
        return;
    }

    const float p_fac = p_facs[task_id];
    const float wide_pen = wide_pens[task_id];
    const float via_cost = via_costs[task_id];

    float mult = history_cost[idx];
    if (!strict_hard) {
        const float dt = demand_trk[idx] > 0 ? (float)demand_trk[idx] : 0.0f;
        const float dv = demand_via[xy_idx] > 0 ? (float)demand_via[xy_idx] : 0.0f;
        mult *= (1.0f + p_fac * (dt + 0.5f * dv));
    }
    if (wide_pen > 1.01f && static_wide[idx] > 0) {
        mult *= wide_pen;
    }

    float best = (cur < W5_FINITE_MAX) ? cur : 1.0e30f;
    const float step_h = pitch * h_pen[l] * mult;
    const float step_v = pitch * v_pen[l] * mult;
    const float step_d = pitch * 1.41421356f * 0.5f * (h_pen[l] + v_pen[l]) * mult;

    if (gx > rx0) { float c = w5_dist_in(dist_in, idx - 1) + step_h; if (c < best) best = c; }
    if (gx < rx1) { float c = w5_dist_in(dist_in, idx + 1) + step_h; if (c < best) best = c; }
    if (gy > ry0) { float c = w5_dist_in(dist_in, idx - nx) + step_v; if (c < best) best = c; }
    if (gy < ry1) { float c = w5_dist_in(dist_in, idx + nx) + step_v; if (c < best) best = c; }

    if (gx > rx0 && gy > ry0) { float c = w5_dist_in(dist_in, idx - nx - 1) + step_d; if (c < best) best = c; }
    if (gx < rx1 && gy > ry0) { float c = w5_dist_in(dist_in, idx - nx + 1) + step_d; if (c < best) best = c; }
    if (gx > rx0 && gy < ry1) { float c = w5_dist_in(dist_in, idx + nx - 1) + step_d; if (c < best) best = c; }
    if (gx < rx1 && gy < ry1) { float c = w5_dist_in(dist_in, idx + nx + 1) + step_d; if (c < best) best = c; }

    const bool vok = (own_via_open[xy_idx] != 0) ||
        (hard_hole[xy_idx] == 0 && static_via[xy_idx] <= 0 && demand_drl[xy_idx] <= 0 &&
         (!strict_hard || demand_via[xy_idx] <= 0));
    if (vok) {
        const float v_cong = (!strict_hard && own_via_open[xy_idx] == 0 && demand_via[xy_idx] > 0)
            ? (p_fac * 24.0f * (float)demand_via[xy_idx])
            : 0.0f;
        for (int l2 = 0; l2 < nl; ++l2) {
            if (l2 == l) continue;
            float c = w5_dist_in(dist_in, (size_t)l2 * plane + xy_idx) + via_cost + v_cong;
            if (c < best) best = c;
        }
    }

    if (best < W5_FINITE_MAX) w5_dist_out(dist_out, idx, best);
    if (best < w5_dist_in(dist_in, idx) - 1e-4f) {
        task_changed[task_id] = 1;
        if (use_blk_skip) {
            blk_active_next[blk_idx] = 1;
        }
    }
}

extern "C" __global__
void backtrack_batch_resident_kernel(
    const dist_t* __restrict__ dist_a,
    const dist_t* __restrict__ dist_b,
    const int* __restrict__ task_buf_sel,
    const unsigned char* __restrict__ hard_hole,
    const short* __restrict__ static_via,
    const short* __restrict__ demand_via,
    const short* __restrict__ demand_drl,
    const unsigned char* __restrict__ own_via_open,
    const int* __restrict__ strict_hards,
    const int nl,
    const int ny,
    const int nx,
    const int num_tasks,
    const int* __restrict__ rois,
    const int* __restrict__ all_targets,
    const int* __restrict__ tgt_offsets,
    const int max_steps,
    int* __restrict__ out_paths,
    int* __restrict__ out_lens
) {
    if (threadIdx.x != 0) return;
    const int task_id = (int)blockIdx.x;
    if (task_id >= num_tasks) return;

    const dist_t* dist = (task_buf_sel[task_id] == 0) ? dist_a : dist_b;
    const int strict_hard = strict_hards[task_id];
    const int rx0 = rois[task_id * 4 + 0];
    const int ry0 = rois[task_id * 4 + 1];
    const int rx1 = rois[task_id * 4 + 2];
    const int ry1 = rois[task_id * 4 + 3];

    const int t_begin = tgt_offsets[task_id];
    const int t_end   = tgt_offsets[task_id + 1];
    int* out_path = out_paths + (size_t)task_id * (size_t)max_steps * 3;

    const size_t plane = (size_t)ny * (size_t)nx;
    float best_v = 5.0e5f;
    int best_l = -1, best_gy = -1, best_gx = -1;

    for (int i = t_begin; i < t_end; ++i) {
        int tl = all_targets[i * 3 + 0];
        int tx = all_targets[i * 3 + 1];
        int ty = all_targets[i * 3 + 2];
        if (tl >= 0 && tl < nl && tx >= rx0 && tx <= rx1 && ty >= ry0 && ty <= ry1) {
            float v = w5_dist_in(dist, (size_t)tl * plane + (size_t)ty * nx + tx);
            if (v < best_v) {
                best_v = v;
                best_l = tl; best_gy = ty; best_gx = tx;
            }
        }
    }
    if (best_l < 0) {
        out_lens[task_id] = 0;
        return;
    }

    const int dxs[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dys[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    int l = best_l, gy = best_gy, gx = best_gx;
    float cur_v = best_v;
    int count = 0;
    out_path[0] = l; out_path[1] = gx; out_path[2] = gy;
    count = 1;

    for (int step = 0; step < max_steps - 1; ++step) {
        if (cur_v <= 1e-4f) {
            out_lens[task_id] = count;
            return;
        }
        float next_v = cur_v - 1e-4f;
        int next_kind = 9;
        int nl_best = -1, ngy_best = -1, ngx_best = -1;

        for (int d = 0; d < 8; ++d) {
            int nx_c = gx + dxs[d];
            int ny_c = gy + dys[d];
            if (nx_c >= rx0 && nx_c <= rx1 && ny_c >= ry0 && ny_c <= ry1) {
                float nv = w5_dist_in(dist, (size_t)l * plane + (size_t)ny_c * nx + nx_c);
                if (nv < next_v || (nv <= next_v + 1e-6f && next_kind > 0)) {
                    next_v = nv; next_kind = 0;
                    nl_best = l; ngy_best = ny_c; ngx_best = nx_c;
                }
            }
        }

        const size_t xy_idx = (size_t)gy * (size_t)nx + (size_t)gx;
        const bool vok = (own_via_open[xy_idx] != 0) ||
            (hard_hole[xy_idx] == 0 && static_via[xy_idx] <= 0 && demand_drl[xy_idx] <= 0 &&
             (!strict_hard || demand_via[xy_idx] <= 0));
        if (vok) {
            for (int l2 = 0; l2 < nl; ++l2) {
                if (l2 == l) continue;
                float nv = w5_dist_in(dist, (size_t)l2 * plane + xy_idx);
                if (nv < next_v - 1e-6f) {
                    next_v = nv; next_kind = 1;
                    nl_best = l2; ngy_best = gy; ngx_best = gx;
                }
            }
        }

        if (nl_best < 0) {
            out_lens[task_id] = 0;
            return;
        }
        cur_v = next_v;
        l = nl_best; gy = ngy_best; gx = ngx_best;
        out_path[count * 3 + 0] = l;
        out_path[count * 3 + 1] = gx;
        out_path[count * 3 + 2] = gy;
        count += 1;
    }
    out_lens[task_id] = 0;
}

// P1-B · device-side convergence reduction.  Reproduces the host loop's
// per-task stop decision exactly, but the target-distance minimum is computed
// ON DEVICE: the host reads a single `done_count` scalar per convergence
// check instead of downloading all target distances + changed flags.
extern "C" __global__
void batch_convergence_reduce(
    const dist_t* __restrict__ dist,
    const int* __restrict__ targets,
    const int* __restrict__ tgt_offsets,
    int* __restrict__ task_active,
    const int* __restrict__ task_changed,
    const int* __restrict__ eff_max_iters,
    float* __restrict__ last_best,
    int* __restrict__ stable_hits,
    int* __restrict__ task_done_sel,
    int* __restrict__ done_count,
    const int num_tasks,
    const int plane_size,
    const int nx,
    const int max_flat,
    const int cur_buf_idx,
    const int it,
    const float inf_cost)
{
    const int t = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (t >= num_tasks) return;
    if (task_active[t] == 0) return;

    int best_flat = -1;
    const int ts = tgt_offsets[t];
    const int te = tgt_offsets[t + 1];
    for (int k = ts; k < te; ++k) {
        const int l = targets[k * 3 + 0];
        const int gy = targets[k * 3 + 2];
        const int gx = targets[k * 3 + 1];
        int flat = l * plane_size + gy * nx + gx;
        if (flat < 0) flat = 0; else if (flat > max_flat) flat = max_flat;
        if (best_flat < 0 || w5_dist_in(dist, flat) < w5_dist_in(dist, best_flat)) best_flat = flat;
    }
    float best_t = (best_flat >= 0) ? (float)w5_dist_in(dist, best_flat) : inf_cost;
    bool stop = false;
    if (best_t < inf_cost * 0.5f) {
        if (best_t >= last_best[t] - 1e-3f) stable_hits[t] += 1;
        else stable_hits[t] = 0;
        last_best[t] = best_t;
        if (stable_hits[t] >= 1) stop = true;
    } else if (task_changed[t] == 0) {
        stop = true;
    }
    if (!stop && it >= eff_max_iters[t]) stop = true;
    if (stop) {
        task_active[t] = 0;
        task_done_sel[t] = cur_buf_idx;
        atomicAdd(done_count, 1);
    }
}

// ---------------------------------------------------------------------------
// GPUROUTER_FAST_WAVEFRONT=1 · device-side convergence probe.
// One single-block launch folds BOTH readbacks the Python loop used to make
// every `check_every` iterations (`src_buf.ravel()[tgt_flat].min()` and
// `int(self._changed[0])`) into ONE 8-byte int32[2] transfer:
//     probe[0] = min(dist[target_k])   as float bits (or INF when no target)
//     probe[1] = changed_flag          (copied verbatim; NOT reset here)
// The wavefront kernel / convergence semantics are untouched: the Python side
// applies the identical `stable_hits` rule to the identical numbers.
// ---------------------------------------------------------------------------
extern "C" __global__
void converge_probe(
    const dist_t* __restrict__ dist,
    const int* __restrict__ tgt_flat,
    const int num_targets,
    const int* __restrict__ changed_flag,
    int* __restrict__ probe
) {
    __shared__ float s_val[256];
    __shared__ int   s_any[256];
    const int tid = threadIdx.x;
    float v = 5.0e5f;
    int any = 0;
    for (int i = tid; i < num_targets; i += 256) {
        const int f = tgt_flat[i];
        if (f >= 0) {
            const float d = w5_dist_in(dist, (size_t)f);
            if (d < v) { v = d; any = 1; }
        }
    }
    s_val[tid] = v;
    s_any[tid] = any;
    __syncthreads();
    for (int s = 128; s >= 1; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] < s_val[tid]) s_val[tid] = s_val[tid + s];
            if (s_any[tid + s]) s_any[tid] = 1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        probe[0] = __float_as_int(s_val[0]);
        probe[1] = changed_flag[0];
    }
}

// ---------------------------------------------------------------------------
// GPUROUTER_FAST_WAVEFRONT=1 · one launch resets the ROI slice of BOTH
// ping-pong distance buffers (same cell set, same INF sentinel as the two
// Python slice assignments it replaces).
// ---------------------------------------------------------------------------
extern "C" __global__
void fill_two_roi(
    dist_t* __restrict__ a, dist_t* __restrict__ b,
    const int nl, const int ny, const int nx,
    const int rx0, const int ry0, const int rx1, const int ry1,
    const float v)
{
    const int w = rx1 - rx0 + 1;
    const int h = ry1 - ry0 + 1;
    const int plane = w * h;
    const int total = nl * plane;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += gridDim.x * blockDim.x) {
        const int l = i / plane;
        const int rem = i - l * plane;
        const int yy = ry0 + rem / w;
        const int xx = rx0 + rem - (rem / w) * w;
        const size_t idx = (size_t)l * ny * nx + (size_t)yy * nx + xx;
        a[idx] = (v < W5_FINITE_MAX) ? dist_t(v) : dist_t(W5_FINITE_MAX);
        b[idx] = (v < W5_FINITE_MAX) ? dist_t(v) : dist_t(W5_FINITE_MAX);
    }
}

// ---------------------------------------------------------------------------
// L2 · GPUROUTER_L2_PERSISTENT=1 · device-side queue-driven persistent
// wavefront.  Replaces the host's `for it in range(eff_max_iters)` launch loop
// with ONE launch: a device-side frontier queue of 32x32 blocks, a small
// resident grid, a software grid barrier between rounds, and the same
// convergence rule the host loop used.  Semantics are identical to the
// ping-pong full-grid relax: a block is in round t+1's frontier iff it changed
// in round t (plus its 3x3 x nl neighbourhood), and each round reads the frozen
// dist_in / writes dist_out, so the result does not depend on pop order.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void wfq_grid_bar(volatile int* bar, int nblocks, int* sense) {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int s = *sense ^ 1;
        *sense = s;
        __threadfence();
        if (atomicAdd((int*)&bar[0], 1) == nblocks - 1) {
            bar[0] = 0;
            __threadfence();
            bar[1] = s;
        } else {
            while (bar[1] != s) { }
        }
    }
    __syncthreads();
}

extern "C" __global__
void wf_seed_queue(
    const int* __restrict__ sources,   // (M,3) int32 [l,gx,gy]
    const int n_src,
    const int q_cap,                   // capacity of q_cur (== nl*gd_x*gd_y)
    const int rx0, const int ry0,
    const int gd_x, const int gd_y,
    const int nl,
    int* __restrict__ q_cur,
    int* __restrict__ q_n,
    int* __restrict__ blk_stamp
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) { q_n[0] = 0; q_n[1] = 0; }
    __syncthreads();
    if (i >= n_src) return;
    const int gx = sources[i*3+1], gy = sources[i*3+2];
    if (gx < rx0 || gy < ry0) return;
    const int bx = (gx - rx0) / 32;
    const int by = (gy - ry0) / 32;
    if (bx < 0 || bx >= gd_x || by < 0 || by >= gd_y) return;
    const int blk_plane = gd_x * gd_y;
    // All layers participate: the serial kernel's activity test walks the
    // 3x3 xy neighbourhood on EVERY layer, so a via transition from the source
    // layer is already visible in round 1.
    for (int dz = 0; dz < nl; ++dz) {
        for (int k = 0; k < 9; ++k) {
            const int dy = k / 3 - 1, dx = k % 3 - 1;
            const int yy = by + dy, xx = bx + dx;
            if (yy < 0 || yy >= gd_y || xx < 0 || xx >= gd_x) continue;
            const int blk = dz * blk_plane + yy * gd_x + xx;
            if (atomicExch(&blk_stamp[blk], 1) != 1) {
                const int pos = atomicAdd(&q_n[0], 1);
                if (pos < q_cap) q_cur[pos] = blk;
            }
        }
    }
}

extern "C" __global__
void wf_queue_persistent(
    const dist_t* __restrict__ dist_a,
    dist_t* __restrict__ dist_b,
    const unsigned char* __restrict__ hard_perm,
    const unsigned char* __restrict__ hard_hole,
    const short* __restrict__ static_neck,
    const short* __restrict__ static_wide,
    const short* __restrict__ static_via,
    const short* __restrict__ demand_trk,
    const short* __restrict__ demand_via,
    const short* __restrict__ demand_drl,
    const unsigned char* __restrict__ term_open,
    const unsigned char* __restrict__ own_via_open,
    const float* __restrict__ history_cost,
    const float* __restrict__ h_pen,
    const float* __restrict__ v_pen,
    const int nl,
    const int ny,
    const int nx,
    const float pitch,
    const float via_cost,
    const float p_fac,
    const float wide_pen,
    const int strict_hard,
    const int rx0, const int ry0, const int rx1, const int ry1,
    const int gd_x, const int gd_y,
    int* __restrict__ q_a,
    int* __restrict__ q_b,
    const int q_cap,                  // capacity of q_a / q_b (== nl*gd_x*gd_y)
    int* __restrict__ q_n,            // [0]=cur_n, [1]=next_n
    int* __restrict__ blk_stamp,      // dedupe stamp
    int* __restrict__ bar,            // [0]=arrived, [1]=sense
    int* __restrict__ state,          // [0]=stop, [1]=changed, [2]=rounds, [3]=parity
    const int* __restrict__ tgt_flat, // K flat indices
    const int n_tgt,
    const int max_rounds,
    const int check_every
) {
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    const int nthreads = (int)(blockDim.x * blockDim.y);
    const int blk_plane = gd_x * gd_y;
    const size_t plane = (size_t)ny * (size_t)nx;
    const int nblocks = (int)gridDim.x;
    int local_sense = 0;

    int* q_cur = q_a;
    int* q_nxt = q_b;
    const dist_t* din = dist_a;
    dist_t* dout = dist_b;

    __shared__ int s_changed;

    int round = 0;
    float last_best = 1.0e30f;
    int stable_hits = 0;

    while (true) {
        // q_n[0] was published behind a barrier at the end of the previous
        // round (or by wf_seed_queue before the launch), so every block sees
        // the same value here.
        const int cur_n = q_n[0];
        if (cur_n <= 0 || cur_n > q_cap || round >= max_rounds) break;

        // ---- process this round's frontier ------------------------------
        for (int qi = (int)blockIdx.x; qi < cur_n; qi += nblocks) {
            const int my_blk = q_cur[qi];
            const int bz = my_blk / blk_plane;
            const int b_rem = my_blk - bz * blk_plane;
            const int by = b_rem / gd_x;
            const int bx = b_rem - by * gd_x;

            if (tid == 0) s_changed = 0;
            __syncthreads();

            const int gx = rx0 + bx * (int)blockDim.x + (int)threadIdx.x;
            const int gy = ry0 + by * (int)blockDim.y + (int)threadIdx.y;
            const int l = bz;
            if (gx <= rx1 && gy <= ry1 && l < nl) {
                const size_t xy_idx = (size_t)gy * (size_t)nx + (size_t)gx;
                const size_t idx = (size_t)l * plane + xy_idx;
                const float cur = w5_dist_in(din, idx);
                const bool is_term = (term_open[idx] != 0);
                bool pass = is_term || (hard_perm[idx] == 0 && static_neck[idx] <= 0);
                if (strict_hard && !is_term && demand_trk[idx] > 0) pass = false;
                if (!pass) {
                    w5_dist_out(dout, idx, cur);
                } else {
                    float mult = history_cost[idx];
                    if (!strict_hard) {
                        const float dt = demand_trk[idx] > 0 ? (float)demand_trk[idx] : 0.0f;
                        const float dv = demand_via[xy_idx] > 0 ? (float)demand_via[xy_idx] : 0.0f;
                        mult *= (1.0f + p_fac * (dt + 0.5f * dv));
                    }
                    if (wide_pen > 1.01f && static_wide[idx] > 0) mult *= wide_pen;
                    float best = (cur < W5_FINITE_MAX) ? cur : 1.0e30f;
                    const float step_h = pitch * h_pen[l] * mult;
                    const float step_v = pitch * v_pen[l] * mult;
                    const float step_d = pitch * 1.41421356f * 0.5f * (h_pen[l] + v_pen[l]) * mult;
                    if (gx > rx0) { float c = w5_dist_in(din, idx - 1) + step_h; if (c < best) best = c; }
                    if (gx < rx1) { float c = w5_dist_in(din, idx + 1) + step_h; if (c < best) best = c; }
                    if (gy > ry0) { float c = w5_dist_in(din, idx - nx) + step_v; if (c < best) best = c; }
                    if (gy < ry1) { float c = w5_dist_in(din, idx + nx) + step_v; if (c < best) best = c; }
                    if (gx > rx0 && gy > ry0) { float c = w5_dist_in(din, idx - nx - 1) + step_d; if (c < best) best = c; }
                    if (gx < rx1 && gy > ry0) { float c = w5_dist_in(din, idx - nx + 1) + step_d; if (c < best) best = c; }
                    if (gx > rx0 && gy < ry1) { float c = w5_dist_in(din, idx + nx - 1) + step_d; if (c < best) best = c; }
                    if (gx < rx1 && gy < ry1) { float c = w5_dist_in(din, idx + nx + 1) + step_d; if (c < best) best = c; }
                    const bool vok = (own_via_open[xy_idx] != 0) ||
                        (hard_hole[xy_idx] == 0 && static_via[xy_idx] <= 0 && demand_drl[xy_idx] <= 0 &&
                         (!strict_hard || demand_via[xy_idx] <= 0));
                    if (vok) {
                        const float v_cong = (!strict_hard && own_via_open[xy_idx] == 0 && demand_via[xy_idx] > 0)
                            ? (p_fac * 24.0f * (float)demand_via[xy_idx]) : 0.0f;
                        for (int l2 = 0; l2 < nl; ++l2) {
                            if (l2 == l) continue;
                            float c = w5_dist_in(din, (size_t)l2 * plane + xy_idx) + via_cost + v_cong;
                            if (c < best) best = c;
                        }
                    }
                    if (best < W5_FINITE_MAX) w5_dist_out(dout, idx, best);
                    if (best < w5_dist_in(din, idx) - 1e-4f) s_changed = 1;
                }
            }
            __syncthreads();
            // Push the 3x3 x nl neighbourhood of a changed block, spread over
            // the whole block: a single-thread loop of 72 atomicExch serialised
            // ~0.1 ms per round on a 592-entry frontier.
            if (s_changed) {
                if (tid == 0) atomicAdd(&state[1], 1);
                const int n_chk = nl * 9;
                for (int k = tid; k < n_chk; k += nthreads) {
                    const int dz = k / 9;
                    const int d = k - dz * 9;
                    const int dy = d / 3 - 1;
                    const int dx = d - (d / 3) * 3 - 1;
                    const int yy = by + dy;
                    const int xx = bx + dx;
                    if (yy < 0 || yy >= gd_y || xx < 0 || xx >= gd_x) continue;
                    const int nb = dz * blk_plane + yy * gd_x + xx;
                    if (atomicExch(&blk_stamp[nb], round + 2) != round + 2) {
                        const int pos = atomicAdd(&q_n[1], 1);
                        if (pos < q_cap) q_nxt[pos] = nb;
                    }
                }
            }
            __syncthreads();
        }

        // ---- end of round: all blocks finished writing q_n[1] ------------
        wfq_grid_bar(bar, nblocks, &local_sense);
        { int* t = q_cur; q_cur = q_nxt; q_nxt = t; }
        { const dist_t* t = din; din = dout; dout = (dist_t*)t; }
        round += 1;

        // ---- convergence check (device-side, same rule as the host loop) --
        if (round % check_every == 0) {
            if (blockIdx.x == 0 && tid == 0) {
                float best_t = 1.0e30f;
                for (int i = 0; i < n_tgt; ++i) {
                    const int f = tgt_flat[i];
                    if (f >= 0) { float d = w5_dist_in(din, (size_t)f); if (d < best_t) best_t = d; }
                }
                bool stop = false;
                // Mirror the host loop: `best_t < _DIST_INF * 0.5` (5e5 for the
                // fp32 sentinel 1e6; the fp16 sentinel 60000 maps to 1e30 in
                // w5_dist_in and is therefore never "reached").
                if (best_t < 5.0e5f) {
                    if (best_t >= last_best - 1e-3f) stable_hits += 1; else stable_hits = 0;
                    last_best = best_t;
                    if (stable_hits >= 1) stop = true;
                } else if (state[1] == 0) {
                    stop = true;
                }
                state[0] = stop ? 1 : 0;
            }
            wfq_grid_bar(bar, nblocks, &local_sense);
            if (state[0] != 0) break;
        }

        // ---- publish next frontier (barriered so every block agrees) ------
        if (blockIdx.x == 0 && tid == 0) {
            q_n[0] = q_n[1];
            q_n[1] = 0;
            state[1] = 0;
        }
        wfq_grid_bar(bar, nblocks, &local_sense);
    }
    if (blockIdx.x == 0 && tid == 0) { state[2] = round; state[3] = round & 1; }
}
