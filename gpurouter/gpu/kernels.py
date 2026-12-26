"""Fused Single-Launch CUDA C++ Wavefront & VRAM-Resident PathFinder Kernels.

Provides:
1. `wavefront_relax_step`: General pre-masked CUDA kernel (+ CPU fallback).
2. `wavefront_relax_resident`: Zero-copy VRAM-resident PathFinder kernel that reads
   `static_neck_cnt`, `demand_track`, `demand_via`, `demand_drill`, `history_cost`
   directly in GPU registers—zero per-net array allocations and zero PCIe grid copies!
3. `backtrack_resident_kernel`: Single-thread CUDA C++ steepest-descent backtracker
   in VRAM L2 cache—downloads only the path vertices (~4 KB) instead of 65 MB tensors!
"""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .context import HAS_CUPY, ComputeContext, cp
from . import vram_arena as _vram_arena

INF_COST = 1.0e6
# Wave 5 low-VRAM opt-in (GPUROUTER_VRAM_SOLVER_DTYPE=fp16): NVRTC CUDA
# kernels take an explicit `float`/`half` template via the DIST_T macro, so
# only the two distance buffers change precision.  All obstacle/demand/history
# grids stay at their exact original dtypes, and fp16 is clamped to 65504 so
# the 1e6 INF sentinel remains an unambiguous "unreachable" marker.
_DIST_DTYPE = cp.float16 if (_vram_arena.SOLVER_DTYPE == "fp16" and cp is not None) else (cp.float32 if cp is not None else None)
_DIST_CPP = "half" if _vram_arena.SOLVER_DTYPE == "fp16" else "float"
_DIST_INF = 60000.0 if _vram_arena.SOLVER_DTYPE == "fp16" else INF_COST
SQRT2 = math.sqrt(2.0)

# P1-B · explicit opt-in device-side convergence.  Default 0: the original
# host-side target-distance reduction is byte-for-byte unchanged.  When 1, a
# NVRTC reduction kernel performs the same per-task stop decision on device and
# the host reads one `done_count` scalar instead of all target distances.
_CUDA_PERSISTENT = os.environ.get("GPUROUTER_CUDA_PERSISTENT", "0") == "1"
try:
    _PERSISTENT_STRIDE = max(1, int(os.environ.get("GPUROUTER_CUDA_SYNC_STRIDE", "0")) or 16)
except (TypeError, ValueError):
    _PERSISTENT_STRIDE = 16

_CUDA_SRC = r"""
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
    const int n_run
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
    if (use_list) {
        if ((int)blockIdx.x >= n_run) return;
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
"""

_MOD = None


def _get_cuda_mod():
    global _MOD
    if _MOD is None and HAS_CUPY:
        _opts = ["-DWAVE5_FP16"] if _DIST_CPP == "half" else []
        if _DIST_CPP == "half":
            _sp = os.path.dirname(cp.__file__)
            _fp16_inc = os.path.join(_sp, "nvidia", "cuda_runtime", "include")
            if not os.path.isfile(os.path.join(_fp16_inc, "cuda_fp16.h")):
                _fp16_inc = os.path.join(os.path.dirname(_sp), "nvidia", "cuda_runtime", "include")
            if os.path.isfile(os.path.join(_fp16_inc, "cuda_fp16.h")):
                _opts.append("-I" + _fp16_inc)
            else:
                _opts.append("-I" + os.path.join(os.path.dirname(os.path.dirname(cp.__file__)), "_core", "include", "cupy"))
        _MOD = cp.RawModule(code=_CUDA_SRC, options=tuple(_opts))
    return _MOD


_SHARED_GRID_KEYS = (
    "hard_perm_dev",
    "hard_hole_dev",
    "static_neck_dev",
    "static_wide_dev",
    "static_via_dev",
    "demand_trk_dev",
    "demand_via_dev",
    "demand_drl_dev",
    "term_open_dev",
    "own_via_open_dev",
    "history_dev",
)


def scatter_add_i16_roi(
    ctx: ComputeContext,
    grid_dev: Any,
    li: int,
    ys_dev: Any,
    xs_dev: Any,
    roi: Tuple[int, int, int, int],
    delta: int,
    cnts_dev: Any = None,
) -> None:
    """Apply an in-place int16 sparse delta masked to cell ROI ``(rx0, ry0, rx1, ry1)``.

    Zero GPU-CPU synchronisations and zero temporary array allocations on CUDA;
    exact inverse when called again with ``-delta`` on deduplicated index lists.
    """
    n = int(ys_dev.shape[0])
    if n <= 0:
        return
    rx0, ry0, rx1, ry1 = roi
    if ctx.use_gpu:
        ny, nx = int(grid_dev.shape[-2]), int(grid_dev.shape[-1])
        layer_idx = int(li) if grid_dev.ndim == 3 else 0
        grid_1d = ((n + 255) // 256, 1, 1)
        block_1d = (256, 1, 1)
        mod = _get_cuda_mod()
        if cnts_dev is not None:
            kern = mod.get_function("scatter_add_i16_roi_cnts")
            kern(
                grid_1d, block_1d,
                (
                    grid_dev, np.int32(layer_idx), np.int32(ny), np.int32(nx),
                    ys_dev, xs_dev, cnts_dev, np.int32(n),
                    np.int32(rx0), np.int32(ry0), np.int32(rx1), np.int32(ry1),
                    np.int32(delta),
                ),
            )
        else:
            kern = mod.get_function("scatter_add_i16_roi_const")
            kern(
                grid_1d, block_1d,
                (
                    grid_dev, np.int32(layer_idx), np.int32(ny), np.int32(nx),
                    ys_dev, xs_dev, np.int32(n),
                    np.int32(rx0), np.int32(ry0), np.int32(rx1), np.int32(ry1),
                    np.int32(delta),
                ),
            )
        return

    mask = (xs_dev >= rx0) & (xs_dev <= rx1) & (ys_dev >= ry0) & (ys_dev <= ry1)
    if not bool(np.any(mask)):
        return
    my = ys_dev[mask]
    mx = xs_dev[mask]
    d = (cnts_dev[mask] * np.int16(delta)) if cnts_dev is not None else np.int16(delta)
    if grid_dev.ndim == 3:
        grid_dev[li, my, mx] += d
    else:
        grid_dev[my, mx] += d


class FusedWavefrontSolver:
    """Deterministic GPU (CUDA RawModule) / CPU wavefront shortest-path engine."""

    def __init__(self, ctx: ComputeContext, nl: int, ny: int, nx: int, pitch_mil: float) -> None:
        self.ctx = ctx
        self.nl, self.ny, self.nx = nl, ny, nx
        self.pitch = float(pitch_mil)
        xp = ctx.xp
        self.dist_a = xp.full((nl, ny, nx), _DIST_INF, dtype=_DIST_DTYPE)
        self.dist_b = xp.full((nl, ny, nx), _DIST_INF, dtype=_DIST_DTYPE)
        self.h_pen = np.ones((nl,), dtype=np.float32)
        self.v_pen = np.ones((nl,), dtype=np.float32)
        self._h_pen_dev = xp.ones((nl,), dtype=xp.float32)
        self._v_pen_dev = xp.ones((nl,), dtype=xp.float32)
        self._batch_path_buf = None
        self._batch_path_lens = None
        if ctx.use_gpu:
            self._changed = cp.zeros((1,), dtype=cp.int32)
            self._path_buf = cp.zeros((16384 * 3,), dtype=cp.int32)
            self._path_len = cp.zeros((1,), dtype=cp.int32)
            # Frontier activity bitmaps, 16x16 block granularity, ROI-relative.
            self._blk_ny = (ny + 15) // 16
            self._blk_nx = (nx + 15) // 16
            self._blk_total_max = nl * self._blk_ny * self._blk_nx
            self._blk_a = cp.zeros((self._blk_total_max,), dtype=cp.uint8)
            self._blk_b = cp.zeros((self._blk_total_max,), dtype=cp.uint8)
            self._blk_list = cp.zeros((self._blk_total_max,), dtype=cp.int32)
            self._blk_count = cp.zeros((1,), dtype=cp.int32)

    def _fill_dist(self, val: float, sl: Optional[Tuple[slice, slice, slice]] = None) -> None:
        """Reset distance buffer(s) to the INF sentinel."""
        if sl is None:
            self.dist_a.fill(val)
            self.dist_b.fill(val)
        else:
            self.dist_a[sl] = val
            self.dist_b[sl] = val

    def set_layer_penalties(self, h_multipliers: Sequence[float], v_multipliers: Sequence[float]) -> None:
        xp = self.ctx.xp
        self.h_pen = np.asarray(h_multipliers, dtype=np.float32)
        self.v_pen = np.asarray(v_multipliers, dtype=np.float32)
        if self.ctx.use_gpu:
            self._h_pen_dev = cp.asarray(self.h_pen)
            self._v_pen_dev = cp.asarray(self.v_pen)
            cp.get_default_memory_pool().free_all_blocks()

    def solve_sssp(
        self,
        sources: Sequence[Tuple[int, int, int]],
        passable_u8,
        via_ok_u8,
        cell_mult_f32,
        via_cost: float = 45.0,
        roi: Optional[Tuple[int, int, int, int]] = None,
        max_iters: int = 3000,
        check_every: int = 16,
    ) -> Tuple[np.ndarray, int, float]:
        """Standalone masked SSSP solver (used by benchmarks & C0 parity check)."""
        xp = self.ctx.xp
        rx0, ry0, rx1, ry1 = roi if roi is not None else (0, 0, self.nx - 1, self.ny - 1)
        rx0, ry0 = max(0, rx0), max(0, ry0)
        rx1, ry1 = min(self.nx - 1, rx1), min(self.ny - 1, ry1)

        self._fill_dist(_DIST_INF)
        for l, gx, gy in sources:
            if 0 <= l < self.nl and 0 <= gx < self.nx and 0 <= gy < self.ny:
                self.dist_a[l, gy, gx] = 0.0
                self.dist_b[l, gy, gx] = 0.0

        pass_u8 = passable_u8.astype(xp.uint8, copy=False)
        vok_u8 = via_ok_u8.astype(xp.uint8, copy=False)

        self.ctx.synchronize()
        t0 = time.perf_counter()

        if self.ctx.use_gpu:
            kern = _get_cuda_mod().get_function("wavefront_relax_step")
            bx, by = 16, 16
            grid_dim = ((rx1 - rx0 + bx) // bx, (ry1 - ry0 + by) // by, self.nl)
            block_dim = (bx, by, 1)
            src_buf, dst_buf = self.dist_a, self.dist_b
            iters_done = 0
            for it in range(1, max_iters + 1):
                if it % check_every == 0:
                    self._changed.fill(0)
                kern(
                    grid_dim,
                    block_dim,
                    (
                        src_buf, dst_buf, pass_u8, vok_u8, cell_mult_f32,
                        self._h_pen_dev, self._v_pen_dev,
                        np.int32(self.nl), np.int32(self.ny), np.int32(self.nx),
                        np.float32(self.pitch), np.float32(via_cost),
                        np.int32(rx0), np.int32(ry0), np.int32(rx1), np.int32(ry1),
                        self._changed,
                    ),
                )
                src_buf, dst_buf = dst_buf, src_buf
                iters_done = it
                if it % check_every == 0 and int(self._changed[0]) == 0:
                    break
            self.ctx.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return src_buf.get(), iters_done, dt_ms

        cur = self.dist_a[:, ry0 : ry1 + 1, rx0 : rx1 + 1]
        p_roi = pass_u8[:, ry0 : ry1 + 1, rx0 : rx1 + 1].astype(bool)
        v_roi = vok_u8[ry0 : ry1 + 1, rx0 : rx1 + 1].astype(bool)
        m_roi = cell_mult_f32[:, ry0 : ry1 + 1, rx0 : rx1 + 1]
        hp = self.h_pen[:, None, None]
        vp = self.v_pen[:, None, None]
        dp = 0.5 * (hp + vp) * SQRT2
        iters_done = 0
        for it in range(1, max_iters + 1):
            prev = cur.copy()
            cand = prev.copy()
            sh = self.pitch * hp * m_roi
            sv = self.pitch * vp * m_roi
            sd = self.pitch * dp * m_roi
            cand[:, :, 1:] = np.minimum(cand[:, :, 1:], prev[:, :, :-1] + sh[:, :, 1:])
            cand[:, :, :-1] = np.minimum(cand[:, :, :-1], prev[:, :, 1:] + sh[:, :, :-1])
            cand[:, 1:, :] = np.minimum(cand[:, 1:, :], prev[:, :-1, :] + sv[:, 1:, :])
            cand[:, :-1, :] = np.minimum(cand[:, :-1, :], prev[:, 1:, :] + sv[:, :-1, :])
            cand[:, 1:, 1:] = np.minimum(cand[:, 1:, 1:], prev[:, :-1, :-1] + sd[:, 1:, 1:])
            cand[:, 1:, :-1] = np.minimum(cand[:, 1:, :-1], prev[:, :-1, 1:] + sd[:, 1:, :-1])
            cand[:, :-1, 1:] = np.minimum(cand[:, :-1, 1:], prev[:, 1:, :-1] + sd[:, :-1, 1:])
            cand[:, :-1, :-1] = np.minimum(cand[:, :-1, :-1], prev[:, 1:, 1:] + sd[:, :-1, :-1])
            lmin = np.min(prev, axis=0) + np.float32(via_cost)
            for l in range(self.nl):
                cand[l] = np.where(v_roi, np.minimum(cand[l], lmin), cand[l])
            cur[:] = np.where(p_roi, cand, prev)
            iters_done = it
            if it % check_every == 0 and not np.any(cur < prev - 1e-4):
                break
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(self.dist_a), iters_done, dt_ms

    def route_resident_gpu(
        self,
        sources_arr_dev,     # cp.ndarray (M, 3) int32: [l, gx, gy]
        targets_arr_dev,     # cp.ndarray (K, 3) int32: [l, gx, gy]
        hard_perm_dev,
        hard_hole_dev,
        static_neck_dev,
        static_wide_dev,
        static_via_dev,
        demand_trk_dev,
        demand_via_dev,
        demand_drl_dev,
        term_open_dev,
        own_via_open_dev,
        history_dev,
        via_cost: float,
        p_fac: float,
        wide_pen: float,
        strict_hard: bool,
        roi: Tuple[int, int, int, int],
        max_iters: int = 2200,
        check_every: int = 16,
    ) -> Optional[List[Tuple[int, int, int]]]:
        """100% VRAM-resident wavefront + in-VRAM backtrack (zero grid PCIe copies!)."""
        rx0, ry0, rx1, ry1 = roi
        rx0, ry0 = max(0, rx0), max(0, ry0)
        rx1, ry1 = min(self.nx - 1, rx1), min(self.ny - 1, ry1)

        if not self.ctx.use_gpu:
            # CPU fallback must expose the *same* semantics as the CUDA kernel;
            # previously it dereferenced VRAM-only frontier buffers and crashed.
            return self._route_resident_cpu(
                sources_arr_dev=sources_arr_dev, targets_arr_dev=targets_arr_dev,
                hard_perm_dev=hard_perm_dev, hard_hole_dev=hard_hole_dev,
                static_neck_dev=static_neck_dev, static_wide_dev=static_wide_dev,
                static_via_dev=static_via_dev, demand_trk_dev=demand_trk_dev,
                demand_via_dev=demand_via_dev, demand_drl_dev=demand_drl_dev,
                term_open_dev=term_open_dev, own_via_open_dev=own_via_open_dev,
                history_dev=history_dev, via_cost=via_cost, p_fac=p_fac,
                wide_pen=wide_pen, strict_hard=strict_hard,
                roi=(rx0, ry0, rx1, ry1), max_iters=max_iters, check_every=check_every,
            )

        # Reset ONLY the ROI slice of dist_a & dist_b (not the full 65 MB tensor!)
        self._fill_dist(_DIST_INF, (slice(None), slice(ry0, ry1 + 1), slice(rx0, rx1 + 1)))

        sl = sources_arr_dev[:, 0]
        sx = sources_arr_dev[:, 1]
        sy = sources_arr_dev[:, 2]
        self.dist_a[sl, sy, sx] = 0.0
        self.dist_b[sl, sy, sx] = 0.0

        mod = _get_cuda_mod()
        kern_relax = mod.get_function("wavefront_relax_resident")
        kern_bt = mod.get_function("backtrack_resident_kernel")
        kern_compact = mod.get_function("compact_run_blocks")

        # S6-2: 32x32 blocks cover 4x the cells per launch. The kernel derives
        # cell coordinates from blockDim, so the larger granularity is
        # behaviour-preserving but cuts full-grid launch/skip overhead on M3/M4.
        bx, by = 32, 32
        grid_dim = ((rx1 - rx0 + bx) // bx, (ry1 - ry0 + by) // by, self.nl)
        block_dim = (bx, by, 1)

        src_buf, dst_buf = self.dist_a, self.dist_b
        strict_i = np.int32(1 if strict_hard else 0)
        eff_max_iters = min(max_iters, (rx1 - rx0) + (ry1 - ry0) + 180)

        # Seed the frontier bitmap with the blocks that contain the sources.
        blk_prev, blk_next = self._blk_a, self._blk_b
        blk_prev.fill(0)
        blk_next.fill(0)
        gdim_x = (rx1 - rx0 + bx) // bx
        gdim_y = (ry1 - ry0 + by) // by
        if gdim_x > 0 and gdim_y > 0:
            s_blk_x = (sx - rx0) // bx
            s_blk_y = (sy - ry0) // by
            ok = (s_blk_x >= 0) & (s_blk_x < gdim_x) & (s_blk_y >= 0) & (s_blk_y < gdim_y)
            if bool(ok.any()):
                s_flat = (sl[ok].astype(cp.int64) * (gdim_y * gdim_x)
                          + s_blk_y[ok].astype(cp.int64) * gdim_x
                          + s_blk_x[ok].astype(cp.int64))
                blk_prev[s_flat] = 1

        plane_sz = self.ny * self.nx
        tgt_flat = targets_arr_dev[:, 0] * plane_sz + targets_arr_dev[:, 2] * self.nx + targets_arr_dev[:, 1]

        # Build the argument vector ONCE. Only the four ping-pong buffers change
        # between iterations; re-creating a dozen numpy scalars per launch was
        # costing tens of microseconds on every single wavefront step.
        args = [
            src_buf, dst_buf,                                              # 0, 1
            hard_perm_dev, hard_hole_dev,                                   # 2, 3
            static_neck_dev, static_wide_dev, static_via_dev,               # 4, 5, 6
            demand_trk_dev, demand_via_dev, demand_drl_dev,                 # 7, 8, 9
            term_open_dev, own_via_open_dev,                                # 10, 11
            history_dev, self._h_pen_dev, self._v_pen_dev,                  # 12, 13, 14
            np.int32(self.nl), np.int32(self.ny), np.int32(self.nx),        # 15, 16, 17
            np.float32(self.pitch), np.float32(via_cost),                   # 18, 19
            np.float32(p_fac), np.float32(wide_pen), strict_i,              # 20, 21, 22
            np.int32(rx0), np.int32(ry0), np.int32(rx1), np.int32(ry1),     # 23, 24, 25, 26
            self._changed,                                                 # 27
            blk_prev, blk_next,                                             # 28, 29
            np.int32(gdim_x), np.int32(gdim_y),                             # 30, 31
            np.int32(0), self._blk_list, np.int32(0),                       # 32, 33, 34
        ]
        i_src, i_dst = 0, 1
        i_bp, i_bn = 28, 29
        i_use, i_list, i_nrun = 32, 33, 34

        total_blocks = gdim_x * gdim_y * self.nl
        # S6-2: the compact-frontier path needs a device->host read of
        # `blk_count` on EVERY wavefront iteration. On Windows/CuPy that read
        # is a full synchronisation and dominated M3/M4 routing time. The
        # kernel already skips inactive 16x16 blocks internally, so launching
        # the fixed grid is semantically identical and avoids all per-step
        # syncs. Keep the old path behind an opt-in flag for A/B measurement.
        use_compact = (
            os.environ.get("GPUROUTER_COMPACT_FRONTIER", "0") == "1"
            and total_blocks > 2048
        )
        compact_grid = ((total_blocks + 255) // 256, 1, 1)
        compact_block = (256, 1, 1)
        if use_compact:
            args[i_use] = np.int32(1)

        last_best = _DIST_INF
        stable_hits = 0
        for it in range(1, eff_max_iters + 1):
            if it % check_every == 0:
                self._changed.fill(0)
            args[i_src] = src_buf
            args[i_dst] = dst_buf
            args[i_bp] = blk_prev
            args[i_bn] = blk_next
            if use_compact:
                self._blk_count.fill(0)
                kern_compact(compact_grid, compact_block, (
                    blk_prev, blk_next, self._blk_list, self._blk_count,
                    np.int32(self.nl), np.int32(gdim_x), np.int32(gdim_y),
                ))
                n_run = int(self._blk_count[0])
                if n_run == 0:
                    break
                args[i_nrun] = np.int32(n_run)
                kern_relax((n_run, 1, 1), block_dim, tuple(args))
            else:
                kern_relax(grid_dim, block_dim, tuple(args))
            src_buf, dst_buf = dst_buf, src_buf
            blk_prev, blk_next = blk_next, blk_prev
            if it % check_every == 0:
                best_t = float(src_buf.ravel()[tgt_flat].min())
                if best_t < _DIST_INF * 0.5:
                    if best_t >= last_best - 1e-3:
                        stable_hits += 1
                    else:
                        stable_hits = 0
                    last_best = best_t
                    if stable_hits >= 1:
                        break
                elif int(self._changed[0]) == 0:
                    break

        self._path_len.fill(0)
        kern_bt(
            (1, 1, 1),
            (1, 1, 1),
            (
                src_buf, hard_hole_dev, static_via_dev,
                demand_via_dev, demand_drl_dev, own_via_open_dev,
                strict_i,
                np.int32(self.nl), np.int32(self.ny), np.int32(self.nx),
                targets_arr_dev, np.int32(targets_arr_dev.shape[0]),
                np.int32(16384),
                self._path_buf, self._path_len,
            ),
        )
        plen = int(self._path_len[0])
        if plen <= 0:
            return None
        raw = self._path_buf[: plen * 3].get().reshape(plen, 3)
        # Reverse target->source into source->target
        return [(int(raw[k, 0]), int(raw[k, 1]), int(raw[k, 2])) for k in range(plen - 1, -1, -1)]

    @staticmethod
    def _rois_strictly_disjoint(rois: Sequence[Tuple[int, int, int, int]]) -> bool:
        n = len(rois)
        for i in range(n):
            ax0, ay0, ax1, ay1 = rois[i]
            for j in range(i + 1, n):
                bx0, by0, bx1, by1 = rois[j]
                if not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0):
                    return False
        return True

    def _clamp_roi(self, roi: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        rx0, ry0, rx1, ry1 = roi
        return (
            max(0, int(rx0)),
            max(0, int(ry0)),
            min(self.nx - 1, int(rx1)),
            min(self.ny - 1, int(ry1)),
        )

    def route_disjoint_batch_gpu(
        self,
        tasks_specs: Sequence[Dict[str, Any]],
        hard_perm_dev,
        hard_hole_dev,
        static_neck_dev,
        static_wide_dev,
        static_via_dev,
        demand_trk_dev,
        demand_via_dev,
        demand_drl_dev,
        term_open_dev,
        own_via_open_dev,
        history_dev,
        max_iters: int = 2200,
        check_every: int = 16,
    ) -> List[Optional[List[Tuple[int, int, int]]]]:
        """Zero-copy disjoint-ROI batch wavefront + in-VRAM backtrack on shared resident grids.

        Launches ONE CUDA grid ``(max_gdim_x, max_gdim_y, B * nl)`` where
        ``task_id = blockIdx.z / nl`` and ``l = blockIdx.z % nl``. Each task is
        strictly confined to its disjoint cell ROI in both relaxation and
        backtracking. No solver clones, no threads, and no per-task full-board copies.
        """
        num_tasks = len(tasks_specs)
        if num_tasks == 0:
            return []

        rois_list: List[Tuple[int, int, int, int]] = []
        for idx_t, spec in enumerate(tasks_specs):
            roi = self._clamp_roi(spec["roi"])
            if roi[0] > roi[2] or roi[1] > roi[3]:
                raise ValueError(f"Empty ROI for batch task {idx_t}: {roi}")
            rois_list.append(roi)
        if not self._rois_strictly_disjoint(rois_list):
            raise ValueError("Batch ROIs must be strictly cell-disjoint")

        if not self.ctx.use_gpu:
            out_cpu: List[Optional[List[Tuple[int, int, int]]]] = []
            for spec, roi in zip(tasks_specs, rois_list):
                out_cpu.append(
                    self._route_resident_cpu(
                        sources_arr_dev=spec["sources_arr_dev"],
                        targets_arr_dev=spec["targets_arr_dev"],
                        hard_perm_dev=hard_perm_dev,
                        hard_hole_dev=hard_hole_dev,
                        static_neck_dev=static_neck_dev,
                        static_wide_dev=static_wide_dev,
                        static_via_dev=static_via_dev,
                        demand_trk_dev=demand_trk_dev,
                        demand_via_dev=demand_via_dev,
                        demand_drl_dev=demand_drl_dev,
                        term_open_dev=term_open_dev,
                        own_via_open_dev=own_via_open_dev,
                        history_dev=history_dev,
                        via_cost=float(spec["via_cost"]),
                        p_fac=float(spec["p_fac"]),
                        wide_pen=float(spec["wide_pen"]),
                        strict_hard=bool(spec["strict_hard"]),
                        roi=roi,
                        max_iters=int(spec.get("max_iters", max_iters)),
                        check_every=int(spec.get("check_every", check_every)),
                    )
                )
            return out_cpu

        bx, by = 32, 32
        rois_cpu = np.asarray(rois_list, dtype=np.int32)
        via_costs_cpu = np.asarray([float(s["via_cost"]) for s in tasks_specs], dtype=np.float32)
        p_facs_cpu = np.asarray([float(s["p_fac"]) for s in tasks_specs], dtype=np.float32)
        wide_pens_cpu = np.asarray([float(s["wide_pen"]) for s in tasks_specs], dtype=np.float32)
        strict_hards_cpu = np.asarray([1 if s["strict_hard"] else 0 for s in tasks_specs], dtype=np.int32)

        task_blk_meta_cpu = np.zeros((num_tasks, 3), dtype=np.int32)
        eff_max_iters_list: List[int] = []
        max_gdim_x = 1
        max_gdim_y = 1
        blk_offset = 0
        for t, (rx0, ry0, rx1, ry1) in enumerate(rois_list):
            gdx = (rx1 - rx0 + bx) // bx
            gdy = (ry1 - ry0 + by) // by
            task_blk_meta_cpu[t, 0] = blk_offset
            task_blk_meta_cpu[t, 1] = gdx
            task_blk_meta_cpu[t, 2] = gdy
            blk_offset += self.nl * gdx * gdy
            if gdx > max_gdim_x:
                max_gdim_x = gdx
            if gdy > max_gdim_y:
                max_gdim_y = gdy
            t_max = int(tasks_specs[t].get("max_iters", max_iters))
            eff_max_iters_list.append(min(t_max, (rx1 - rx0) + (ry1 - ry0) + 180))

        total_blk_needed = blk_offset
        use_blk_skip = 1 if (total_blk_needed > 0 and total_blk_needed <= self._blk_total_max) else 0

        src_parts: List[Any] = []
        src_counts: List[int] = []
        tgt_parts: List[Any] = []
        tgt_offsets_cpu = np.zeros((num_tasks + 1,), dtype=np.int32)
        for t, spec in enumerate(tasks_specs):
            s_arr = cp.asarray(spec["sources_arr_dev"], dtype=cp.int32).reshape(-1, 3)
            t_arr = cp.asarray(spec["targets_arr_dev"], dtype=cp.int32).reshape(-1, 3)
            ns = int(s_arr.shape[0])
            nt = int(t_arr.shape[0])
            src_counts.append(ns)
            if ns > 0:
                src_parts.append(s_arr)
            if nt > 0:
                tgt_parts.append(t_arr)
            tgt_offsets_cpu[t + 1] = tgt_offsets_cpu[t] + nt

        if not src_parts or not tgt_parts:
            return [None] * num_tasks

        all_src_dev = cp.concatenate(src_parts, axis=0)
        src_task_ids_dev = cp.asarray(
            np.repeat(np.arange(num_tasks, dtype=np.int32), src_counts),
            dtype=cp.int32,
        )
        all_tgt_dev = cp.concatenate(tgt_parts, axis=0)
        tgt_offsets_dev = cp.asarray(tgt_offsets_cpu, dtype=cp.int32)

        rois_dev = cp.asarray(rois_cpu, dtype=cp.int32)
        via_costs_dev = cp.asarray(via_costs_cpu, dtype=cp.float32)
        p_facs_dev = cp.asarray(p_facs_cpu, dtype=cp.float32)
        wide_pens_dev = cp.asarray(wide_pens_cpu, dtype=cp.float32)
        strict_hards_dev = cp.asarray(strict_hards_cpu, dtype=cp.int32)
        task_blk_meta_dev = cp.asarray(task_blk_meta_cpu, dtype=cp.int32)
        task_active_cpu = np.ones((num_tasks,), dtype=np.int32)
        task_active_dev = cp.ones((num_tasks,), dtype=cp.int32)
        task_changed_dev = cp.zeros((num_tasks,), dtype=cp.int32)

        mod = _get_cuda_mod()
        kern_init = mod.get_function("init_batch_rois_kernel")
        kern_seed = mod.get_function("seed_batch_sources_kernel")
        kern_relax = mod.get_function("wavefront_relax_batch_resident")
        kern_bt = mod.get_function("backtrack_batch_resident_kernel")

        grid_dim = (max_gdim_x, max_gdim_y, num_tasks * self.nl)
        block_dim = (bx, by, 1)

        kern_init(
            grid_dim,
            block_dim,
            (
                self.dist_a, self.dist_b,
                np.int32(self.nl), np.int32(self.ny), np.int32(self.nx),
                np.int32(num_tasks), rois_dev, np.float32(_DIST_INF),
            ),
        )

        blk_prev, blk_next = self._blk_a, self._blk_b
        if use_blk_skip:
            blk_prev[:total_blk_needed].fill(0)
            blk_next[:total_blk_needed].fill(0)

        n_src_tot = int(all_src_dev.shape[0])
        kern_seed(
            ((n_src_tot + 127) // 128, 1, 1),
            (128, 1, 1),
            (
                all_src_dev, src_task_ids_dev, np.int32(n_src_tot),
                self.dist_a, self.dist_b, rois_dev,
                np.int32(self.nl), np.int32(self.ny), np.int32(self.nx),
                np.int32(bx), np.int32(by),
                np.int32(use_blk_skip), task_blk_meta_dev, blk_prev,
            ),
        )

        plane_sz = np.int64(self.ny) * np.int64(self.nx)
        max_flat = np.int64(self.nl) * plane_sz - 1
        all_tgt_flat = cp.clip(
            all_tgt_dev[:, 0].astype(cp.int64) * plane_sz
            + all_tgt_dev[:, 2].astype(cp.int64) * self.nx
            + all_tgt_dev[:, 1].astype(cp.int64),
            0,
            max_flat,
        )

        src_buf, dst_buf = self.dist_a, self.dist_b
        cur_buf_idx = 0
        args = [
            src_buf, dst_buf,                                              # 0, 1
            hard_perm_dev, hard_hole_dev,                                   # 2, 3
            static_neck_dev, static_wide_dev, static_via_dev,               # 4, 5, 6
            demand_trk_dev, demand_via_dev, demand_drl_dev,                 # 7, 8, 9
            term_open_dev, own_via_open_dev,                                # 10, 11
            history_dev, self._h_pen_dev, self._v_pen_dev,                  # 12, 13, 14
            np.int32(self.nl), np.int32(self.ny), np.int32(self.nx),        # 15, 16, 17
            np.float32(self.pitch), np.int32(num_tasks),                    # 18, 19
            rois_dev, via_costs_dev, p_facs_dev, wide_pens_dev,             # 20, 21, 22, 23
            strict_hards_dev, task_active_dev, task_changed_dev,            # 24, 25, 26
            np.int32(use_blk_skip), task_blk_meta_dev,                      # 27, 28
            blk_prev, blk_next,                                             # 29, 30
        ]

        eff_check = max(1, int(check_every))
        # P1-B: opt-in device-side convergence.  Keep the same stride by
        # default so the decision sequence is byte-for-byte identical; the
        # optional GPUROUTER_CUDA_SYNC_STRIDE extends the D2H interval.
        persistent = bool(_CUDA_PERSISTENT and _PERSISTENT_STRIDE > 0)
        if persistent:
            eff_check = max(1, int(_PERSISTENT_STRIDE))
        last_best = [_DIST_INF] * num_tasks
        stable_hits = [0] * num_tasks
        task_done_buf = np.zeros((num_tasks,), dtype=np.int32)
        max_eff_iters = max(eff_max_iters_list)
        if persistent:
            last_best_dev = cp.full((num_tasks,), np.float32(_DIST_INF), dtype=np.float32)
            stable_hits_dev = cp.zeros((num_tasks,), dtype=cp.int32)
            done_sel_dev = cp.zeros((num_tasks,), dtype=cp.int32)
            done_count_dev = cp.zeros((1,), dtype=cp.int32)
            eff_max_dev = cp.asarray(np.asarray(eff_max_iters_list, dtype=np.int32))
            kern_converge = _get_cuda_mod().get_function("batch_convergence_reduce")

        for it in range(1, max_eff_iters + 1):
            if it % eff_check == 0:
                task_changed_dev.fill(0)
            args[0] = src_buf
            args[1] = dst_buf
            args[29] = blk_prev
            args[30] = blk_next
            kern_relax(grid_dim, block_dim, tuple(args))
            src_buf, dst_buf = dst_buf, src_buf
            cur_buf_idx ^= 1
            if use_blk_skip:
                blk_prev, blk_next = blk_next, blk_prev

            if it % eff_check == 0:
                if persistent:
                    # One tiny D2H (a single int) instead of downloading every
                    # target distance and the changed-flags array.
                    done_count_dev.fill(0)
                    kern_converge(
                        ((num_tasks + 127) // 128, 1, 1), (128, 1, 1),
                        (
                            src_buf, all_tgt_dev, tgt_offsets_dev,
                            task_active_dev, task_changed_dev, eff_max_dev,
                            last_best_dev, stable_hits_dev, done_sel_dev,
                            done_count_dev,
                            np.int32(num_tasks), np.int32(self.ny * self.nx),
                            np.int32(self.nx), np.int32(max_flat),
                            np.int32(cur_buf_idx), np.int32(it),
                            np.float32(_DIST_INF),
                        ),
                    )
                    if int(done_count_dev[0]) > 0:
                        done_sel_cpu = done_sel_dev.get()
                        active_cpu = task_active_dev.get()
                        for t in range(num_tasks):
                            if active_cpu[t] == 0 and task_active_cpu[t] != 0:
                                task_active_cpu[t] = 0
                                task_done_buf[t] = int(done_sel_cpu[t])
                        if not np.any(task_active_cpu):
                            break
                else:
                    tgt_vals = src_buf.ravel()[all_tgt_flat].get()
                    chg_cpu = task_changed_dev.get()
                    any_deactivated = False
                    for t in range(num_tasks):
                        if task_active_cpu[t] == 0:
                            continue
                        ts, te = int(tgt_offsets_cpu[t]), int(tgt_offsets_cpu[t + 1])
                        best_t = float(tgt_vals[ts:te].min()) if te > ts else _DIST_INF
                        stop_t = False
                        if best_t < _DIST_INF * 0.5:
                            if best_t >= last_best[t] - 1e-3:
                                stable_hits[t] += 1
                            else:
                                stable_hits[t] = 0
                            last_best[t] = best_t
                            if stable_hits[t] >= 1:
                                stop_t = True
                        elif int(chg_cpu[t]) == 0:
                            stop_t = True
                        if not stop_t and it >= eff_max_iters_list[t]:
                            stop_t = True
                        if stop_t:
                            task_active_cpu[t] = 0
                            task_done_buf[t] = cur_buf_idx
                            any_deactivated = True
                    if not np.any(task_active_cpu):
                        break
                    if any_deactivated:
                        task_active_dev.set(task_active_cpu)

        for t in range(num_tasks):
            if task_active_cpu[t] != 0:
                task_done_buf[t] = cur_buf_idx

        max_steps = 16384
        if self._batch_path_buf is None or int(self._batch_path_buf.shape[0]) < num_tasks:
            cap = max(num_tasks, 16)
            self._batch_path_buf = cp.zeros((cap, max_steps, 3), dtype=cp.int32)
            self._batch_path_lens = cp.zeros((cap,), dtype=cp.int32)

        task_buf_sel_dev = cp.asarray(task_done_buf, dtype=cp.int32)
        out_lens_dev = self._batch_path_lens[:num_tasks]
        out_lens_dev.fill(0)

        kern_bt(
            (num_tasks, 1, 1),
            (1, 1, 1),
            (
                self.dist_a, self.dist_b, task_buf_sel_dev,
                hard_hole_dev, static_via_dev,
                demand_via_dev, demand_drl_dev, own_via_open_dev,
                strict_hards_dev,
                np.int32(self.nl), np.int32(self.ny), np.int32(self.nx),
                np.int32(num_tasks), rois_dev,
                all_tgt_dev, tgt_offsets_dev,
                np.int32(max_steps),
                self._batch_path_buf, out_lens_dev,
            ),
        )

        lens_cpu = out_lens_dev.get()
        max_plen = int(lens_cpu.max()) if num_tasks > 0 else 0
        if max_plen <= 0:
            return [None] * num_tasks

        raw_all = cp.ascontiguousarray(self._batch_path_buf[:num_tasks, :max_plen, :]).get()
        out_paths: List[Optional[List[Tuple[int, int, int]]]] = []
        for t in range(num_tasks):
            plen = int(lens_cpu[t])
            if plen <= 0:
                out_paths.append(None)
            else:
                raw = raw_all[t]
                out_paths.append(
                    [(int(raw[k, 0]), int(raw[k, 1]), int(raw[k, 2])) for k in range(plen - 1, -1, -1)]
                )
        return out_paths

    def _can_delegate_disjoint_batch(self, batch_specs: Sequence[Dict[str, Any]]) -> bool:
        if len(batch_specs) < 2:
            return False
        first = batch_specs[0]
        for key in _SHARED_GRID_KEYS:
            ref = first[key]
            for spec in batch_specs[1:]:
                if spec[key] is not ref:
                    return False
        rois = [self._clamp_roi(spec["roi"]) for spec in batch_specs]
        if any(r[0] > r[2] or r[1] > r[3] for r in rois):
            return False
        return self._rois_strictly_disjoint(rois)

    def route_batch_resident_gpu(
        self,
        batch_specs: Sequence[Dict[str, Any]],
        max_workers: Optional[int] = None,
    ) -> List[Optional[List[Tuple[int, int, int]]]]:
        """Route up to B independent tasks.

        When all items share the same resident grid tensors and have strictly
        cell-disjoint ROIs, delegates directly to ``route_disjoint_batch_gpu``
        (single CUDA grid launch, zero clones, zero threads, zero grid copies).
        Single-item calls use ``route_resident_gpu`` directly. Legacy callers
        passing per-task private grid copies fall back to the compatibility path.
        """
        if not batch_specs:
            return []
        if len(batch_specs) == 1:
            return [self.route_resident_gpu(**batch_specs[0])]
        if self._can_delegate_disjoint_batch(batch_specs):
            first = batch_specs[0]
            max_iters = max(int(s.get("max_iters", 2200)) for s in batch_specs)
            check_every = min(int(s.get("check_every", 16)) for s in batch_specs)
            return self.route_disjoint_batch_gpu(
                tasks_specs=batch_specs,
                hard_perm_dev=first["hard_perm_dev"],
                hard_hole_dev=first["hard_hole_dev"],
                static_neck_dev=first["static_neck_dev"],
                static_wide_dev=first["static_wide_dev"],
                static_via_dev=first["static_via_dev"],
                demand_trk_dev=first["demand_trk_dev"],
                demand_via_dev=first["demand_via_dev"],
                demand_drl_dev=first["demand_drl_dev"],
                term_open_dev=first["term_open_dev"],
                own_via_open_dev=first["own_via_open_dev"],
                history_dev=first["history_dev"],
                max_iters=max_iters,
                check_every=check_every,
            )
        if not self.ctx.use_gpu:
            return [self.route_resident_gpu(**spec) for spec in batch_specs]

        clones: List[FusedWavefrontSolver] = []
        clone_limit = _vram_arena.BATCH_CLONE_LIMIT
        if clone_limit > 0 and len(batch_specs) > clone_limit:
            return [self.route_resident_gpu(**spec) for spec in batch_specs]

        def _release_clones() -> None:
            for clone in clones:
                for name in ("dist_a", "dist_b", "h_pen", "v_pen", "_h_pen_dev", "_v_pen_dev",
                             "_changed", "_path_buf", "_path_len",
                             "_blk_a", "_blk_b", "_blk_list", "_blk_count",
                             "_batch_path_buf", "_batch_path_lens"):
                    if hasattr(clone, name):
                        delattr(clone, name)
            clones.clear()

        try:
            for _ in batch_specs:
                clone = FusedWavefrontSolver(
                    self.ctx, self.nl, self.ny, self.nx, self.pitch,
                )
                clone.h_pen = self.h_pen
                clone.v_pen = self.v_pen
                clone._h_pen_dev = self._h_pen_dev
                clone._v_pen_dev = self._v_pen_dev
                clones.append(clone)
        except Exception:
            # VRAM pressure: release any partially allocated clones before serial fallback.
            _release_clones()
            return [self.route_resident_gpu(**spec) for spec in batch_specs]

        def _run(pair: Tuple[FusedWavefrontSolver, Dict[str, Any]]):
            clone, spec = pair
            return clone.route_resident_gpu(**spec)

        try:
            workers = max(1, min(len(clones), int(max_workers or len(clones)), 4))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_run, zip(clones, batch_specs)))
        finally:
            _release_clones()

    def _route_resident_cpu(
        self,
        sources_arr_dev, targets_arr_dev,
        hard_perm_dev, hard_hole_dev, static_neck_dev, static_wide_dev, static_via_dev,
        demand_trk_dev, demand_via_dev, demand_drl_dev, term_open_dev, own_via_open_dev,
        history_dev, via_cost: float, p_fac: float, wide_pen: float, strict_hard: bool,
        roi: Tuple[int, int, int, int], max_iters: int, check_every: int,
    ) -> Optional[List[Tuple[int, int, int]]]:
        """NumPy twin of `wavefront_relax_resident` for offline / CI CPU runs."""
        rx0, ry0, rx1, ry1 = roi
        nx, ny, nl = self.nx, self.ny, self.nl
        src = np.asarray(sources_arr_dev, dtype=np.int32)
        tgt = np.asarray(targets_arr_dev, dtype=np.int32)
        dist = np.full((nl, ny, nx), INF_COST, dtype=np.float32)
        for l, gx, gy in src:
            if 0 <= l < nl and 0 <= gx < nx and 0 <= gy < ny:
                dist[l, gy, gx] = 0.0

        hp = self.h_pen[:, None, None]
        vp = self.v_pen[:, None, None]
        sh_base = self.pitch * hp
        sv_base = self.pitch * vp
        sd_base = self.pitch * 1.41421356 * 0.5 * (hp + vp)

        sl = slice(ry0, ry1 + 1)
        sx = slice(rx0, rx1 + 1)
        hp_arr = np.asarray(hard_perm_dev)[:, sl, sx]
        term = np.asarray(term_open_dev)[:, sl, sx].astype(bool)
        neck = np.asarray(static_neck_dev)[:, sl, sx]
        wide = np.asarray(static_wide_dev)[:, sl, sx]
        dt = np.asarray(demand_trk_dev)[:, sl, sx]
        hist = np.asarray(history_dev)[:, sl, sx]
        mult = hist.astype(np.float32)
        if not strict_hard:
            dv_2d = np.asarray(demand_via_dev)[ry0:ry1 + 1, rx0:rx1 + 1]
            dv = dv_2d[None, :, :]
            dtf = dt.astype(np.float32)
            dvf = dv.astype(np.float32)
            mult *= (1.0 + np.float32(p_fac) * (dtf + 0.5 * dvf))
        if wide_pen > 1.01:
            mult = np.where(wide > 0, mult * np.float32(wide_pen), mult)
        sh, sv, sd = sh_base * mult, sv_base * mult, sd_base * mult

        passable = term | ((hp_arr == 0) & (neck <= 0))
        if strict_hard:
            passable = passable & ~(dt > 0) | term

        hh = np.asarray(hard_hole_dev)[ry0:ry1 + 1, rx0:rx1 + 1]
        svia = np.asarray(static_via_dev)[ry0:ry1 + 1, rx0:rx1 + 1]
        dv2 = np.asarray(demand_via_dev)[ry0:ry1 + 1, rx0:rx1 + 1]
        drl = np.asarray(demand_drl_dev)[ry0:ry1 + 1, rx0:rx1 + 1]
        ovia = np.asarray(own_via_open_dev)[ry0:ry1 + 1, rx0:rx1 + 1].astype(bool)
        vok = ovia | ((hh == 0) & (svia <= 0) & (drl <= 0) & ((dv2 <= 0) if strict_hard else True))
        vcong = np.where(
            (not strict_hard) & (~ovia) & (dv2 > 0),
            np.float32(p_fac * 24.0) * dv2.astype(np.float32),
            np.float32(0.0),
        )

        # NumPy relaxation is far slower per sweep than the CUDA RawKernel;
        # cap sweeps for the offline fallback while keeping convergence checks.
        eff_max = min(max_iters, (rx1 - rx0) + (ry1 - ry0) + 180, 160)
        check_every = 4
        last_best, stable = _DIST_INF, 0
        for it in range(1, eff_max + 1):
            cur = dist[:, sl, sx]
            prev = cur.copy()
            cand = prev.copy()
            cand[:, :, 1:] = np.minimum(cand[:, :, 1:], prev[:, :, :-1] + sh[:, :, 1:])
            cand[:, :, :-1] = np.minimum(cand[:, :, :-1], prev[:, :, 1:] + sh[:, :, :-1])
            cand[:, 1:, :] = np.minimum(cand[:, 1:, :], prev[:, :-1, :] + sv[:, 1:, :])
            cand[:, :-1, :] = np.minimum(cand[:, :-1, :], prev[:, 1:, :] + sv[:, :-1, :])
            cand[:, 1:, 1:] = np.minimum(cand[:, 1:, 1:], prev[:, :-1, :-1] + sd[:, 1:, 1:])
            cand[:, 1:, :-1] = np.minimum(cand[:, 1:, :-1], prev[:, :-1, 1:] + sd[:, 1:, :-1])
            cand[:, :-1, 1:] = np.minimum(cand[:, :-1, 1:], prev[:, 1:, :-1] + sd[:, :-1, 1:])
            cand[:, :-1, :-1] = np.minimum(cand[:, :-1, :-1], prev[:, 1:, 1:] + sd[:, :-1, :-1])
            if np.any(vok):
                via_best = np.min(prev, axis=0) + np.float32(via_cost) + vcong
                cand = np.where(vok[None, :, :], np.minimum(cand, via_best), cand)
            cur[:] = np.where(passable, cand, prev)
            if it % check_every == 0 or it % 4 == 0:
                best_t = float(cur[tgt[:, 0], tgt[:, 2] - ry0, tgt[:, 1] - rx0].min())
                changed = bool(np.any(cur < prev - 1e-4))
                if best_t < _DIST_INF * 0.5:
                    stable = stable + 1 if best_t >= last_best - 1e-3 else 0
                    last_best = best_t
                    if stable >= 1:
                        break
                elif not changed:
                    break

        # Deterministic steepest-descent backtrack clamped to ROI (mirrors backtrack_batch_resident_kernel).
        best = None
        for l, gx, gy in tgt:
            if 0 <= l < nl and rx0 <= gx <= rx1 and ry0 <= gy <= ry1:
                v = float(dist[l, gy, gx])
                if v < 5.0e5 and (best is None or (v, l, gy, gx) < best):
                    best = (v, int(l), int(gy), int(gx))
        if best is None:
            return None
        cur_v, l, gy, gx = best
        path = [(l, gx, gy)]
        dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        for _ in range(16383):
            if cur_v <= 1e-4:
                path.reverse()
                return path
            next_v, next_kind = cur_v - 1e-4, 9
            nxt = None
            for dx, dy in dirs:
                xx, yy = gx + dx, gy + dy
                if rx0 <= xx <= rx1 and ry0 <= yy <= ry1:
                    nv = float(dist[l, yy, xx])
                    if nv < next_v or (nv <= next_v + 1e-6 and next_kind > 0):
                        next_v, next_kind, nxt = nv, 0, (l, xx, yy)
            if bool(vok[gy - ry0, gx - rx0]):
                for l2 in range(nl):
                    if l2 == l:
                        continue
                    nv = float(dist[l2, gy, gx])
                    if nv < next_v - 1e-6:
                        next_v, next_kind, nxt = nv, 1, (l2, gx, gy)
            if nxt is None:
                return None
            cur_v, l, gx, gy = next_v, nxt[0], nxt[1], nxt[2]
            path.append((l, gx, gy))
        return None

    def backtrack_deterministic(
        self,
        dist_cpu: np.ndarray,
        targets: Sequence[Tuple[int, int, int]],
        via_ok_cpu: Optional[np.ndarray] = None,
        max_steps: int = 30000,
    ) -> Optional[List[Tuple[int, int, int]]]:
        best_tgt = None
        for l, gx, gy in targets:
            if 0 <= l < self.nl and 0 <= gx < self.nx and 0 <= gy < self.ny:
                v = float(dist_cpu[l, gy, gx])
                key = (v, l, gy, gx)
                if v < _DIST_INF * 0.5 and (best_tgt is None or key < best_tgt):
                    best_tgt = key
        if best_tgt is None:
            return None

        cur_v, l, gy, gx = best_tgt
        path: List[Tuple[int, int, int]] = [(l, gx, gy)]
        dirs8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        for _ in range(max_steps):
            if cur_v <= 1e-5:
                path.reverse()
                return path
            best_next = None
            for dx, dy in dirs8:
                nxp, nyp = gx + dx, gy + dy
                if 0 <= nxp < self.nx and 0 <= nyp < self.ny:
                    nv = float(dist_cpu[l, nyp, nxp])
                    if nv < cur_v - 1e-4:
                        cand = (nv, 0, l, nyp, nxp)
                        if best_next is None or cand < best_next:
                            best_next = cand
            if via_ok_cpu is None or bool(via_ok_cpu[gy, gx]):
                for l2 in range(self.nl):
                    if l2 == l:
                        continue
                    nv = float(dist_cpu[l2, gy, gx])
                    if nv < cur_v - 1e-4:
                        cand = (nv, 1, l2, gy, gx)
                        if best_next is None or cand < best_next:
                            best_next = cand
            if best_next is None:
                return None
            cur_v, _, l, gy, gx = best_next
            path.append((l, gx, gy))
        return None
