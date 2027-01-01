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

__device__ __forceinline__ float v22_dir_turn_cost(int h_in, int d) {
    if (h_in >= 8) return 0.0f;
    int diff = h_in - d;
    if (diff < 0) diff += 8;
    if (diff == 4) return 1.0e6f;
    if (diff == 0) return 0.0f;
    if (diff == 1 || diff == 7) return 0.25f;
    if (diff == 2 || diff == 6) return 1.60f;
    return 6.00f;
}

extern "C" __global__
void wavefront_relax_resident_dir(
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
    const int nl, const int ny, const int nx,
    const float pitch, const float via_cost, const float p_fac, const float wide_pen,
    const int strict_hard,
    const int rx0, const int ry0, const int rx1, const int ry1,
    int* __restrict__ changed_flag,
    const unsigned char* __restrict__ blk_active_prev,
    unsigned char* __restrict__ blk_active_next,
    const int gd_x, const int gd_y,
    const int use_list, const int* __restrict__ blk_list, const int n_run
) {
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
    __shared__ int s_run;
    if (threadIdx.x == 0 && threadIdx.y == 0) s_run = 0;
    __syncthreads();
    {
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const int n_chk = nl * 9;
        if (tid < n_chk) {
            const int dz = tid / 9;
            const int d = tid - dz * 9;
            const int yy = by + d / 3 - 1;
            const int xx = bx + d - (d / 3) * 3 - 1;
            if (yy >= 0 && yy < gd_y && xx >= 0 && xx < gd_x) {
                if (blk_active_prev[(size_t)dz * blk_plane + (size_t)yy * gd_x + xx] != 0)
                    atomicMax(&s_run, 1);
            }
        }
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) blk_active_next[blk_idx] = 0;
    __syncthreads();
    if (!s_run) return;

    const int gx = rx0 + bx * blockDim.x + threadIdx.x;
    const int gy = ry0 + by * blockDim.y + threadIdx.y;
    const int l = bz;
    if (gx > rx1 || gy > ry1 || l >= nl) return;
    const size_t plane = (size_t)ny * (size_t)nx;
    const size_t xy_idx = (size_t)gy * (size_t)nx + (size_t)gx;
    const size_t base = (size_t)l * 9 * plane;

    const bool is_term = (term_open[(size_t)l * plane + xy_idx] != 0);
    bool pass = is_term || (hard_perm[(size_t)l * plane + xy_idx] == 0 &&
                            static_neck[(size_t)l * plane + xy_idx] <= 0);
    if (strict_hard && !is_term && demand_trk[(size_t)l * plane + xy_idx] > 0) pass = false;
    float mult = history_cost[(size_t)l * plane + xy_idx];
    if (!strict_hard) {
        float dt = demand_trk[(size_t)l * plane + xy_idx] > 0 ? (float)demand_trk[(size_t)l * plane + xy_idx] : 0.0f;
        float dv = demand_via[xy_idx] > 0 ? (float)demand_via[xy_idx] : 0.0f;
        mult *= (1.0f + p_fac * (dt + 0.5f * dv));
    }
    if (wide_pen > 1.01f && static_wide[(size_t)l * plane + xy_idx] > 0) mult *= wide_pen;
    const float step_h = pitch * h_pen[l] * mult;
    const float step_v = pitch * v_pen[l] * mult;
    const float step_d = pitch * 1.41421356f * 0.5f * (h_pen[l] + v_pen[l]) * mult;
    const float step[8] = {step_h, step_d, step_v, step_d, step_h, step_d, step_v, step_d};
    const int dxs[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    const int dys[8] = {0, 1, 1, 1, 0, -1, -1, -1};

    const bool vok = (own_via_open[xy_idx] != 0) ||
        (hard_hole[xy_idx] == 0 && static_via[xy_idx] <= 0 && demand_drl[xy_idx] <= 0 &&
         (!strict_hard || demand_via[xy_idx] <= 0));
    const float v_cong = (!strict_hard && own_via_open[xy_idx] == 0 && demand_via[xy_idx] > 0)
        ? (p_fac * 24.0f * (float)demand_via[xy_idx]) : 0.0f;

    bool changed = false;
    #pragma unroll
    for (int h = 0; h < 9; ++h) {
        const size_t idx = base + (size_t)h * plane + xy_idx;
        const float cur = w5_dist_in(dist_in, idx);
        if (!pass) { w5_dist_out(dist_out, idx, cur); continue; }
        float best = (cur < W5_FINITE_MAX) ? cur : 1.0e30f;
        if (h == 8) {
            #pragma unroll
            for (int d = 0; d < 8; ++d)
                if (pass) {
                    float c = w5_dist_in(dist_in, base + (size_t)d * plane + xy_idx);
                    if (c < best) best = c;
                }
            if (vok) {
                for (int l2 = 0; l2 < nl; ++l2) {
                    if (l2 == l) continue;
                    const size_t b2 = (size_t)l2 * 9 * plane;
                    float c = w5_dist_in(dist_in, b2 + (size_t)8 * plane + xy_idx) + via_cost + v_cong;
                    if (c < best) best = c;
                }
            }
        } else {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int px = gx - dxs[d];
                const int py = gy - dys[d];
                if (px >= rx0 && px <= rx1 && py >= ry0 && py <= ry1) {
                    float c = w5_dist_in(dist_in, base + (size_t)d * plane + (size_t)py * nx + px)
                            + step[d] + v22_dir_turn_cost(d, h);
                    if (c < best) best = c;
                }
            }
            if (vok) {
                for (int l2 = 0; l2 < nl; ++l2) {
                    if (l2 == l) continue;
                    const size_t b2 = (size_t)l2 * 9 * plane;
                    float c = w5_dist_in(dist_in, b2 + (size_t)8 * plane + xy_idx) + via_cost + v_cong;
                    if (c < best) best = c;
                }
            }
        }
        if (best < W5_FINITE_MAX) w5_dist_out(dist_out, idx, best);
        if (best < cur - 1e-4f) changed = true;
    }
    if (changed) {
        *changed_flag = 1;
        blk_active_next[blk_idx] = 1;
    }
}
