// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPURouter v2.4.2 directional wavefront with shared 2D guide field.
// Guide tensors are 2D (nx*ny), never replicated per net or per layer:
// on M4 (8L HDI) the entire guide footprint is < 4 MiB.

__device__ __forceinline__ float v24_dir_turn_cost(int h_in, int d) {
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
void v24_wavefront_relax_dir(
    const float* __restrict__ dist_in,
    float* __restrict__ dist_out,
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
    // ---- v2.4.2 shared 2D guide field & per-net scalar params ----
    const float* __restrict__ guide_sdf,      // 2D [ny*nx] signed distance (mil)
    const float* __restrict__ guide_s_param,  // 2D [ny*nx] arc parameter [0,1]
    const float* __restrict__ guide_tan_dir,  // 2D [ny*nx*2] unit tangent (tx, ty)
    const int guide_enabled,                  // 0 => original fast path (bit-identical)
    const float d_star,                       // target lane offset (mil)
    const float target_s,                     // destination arc parameter
    const float release_r,                    // corridor release radius (mil)
    const float alpha,                        // corridor soft cost cap
    const float beta,                         // tangential anisotropy penalty
    const int preferred_layer_mask            // bitmask of preferred copper layers
) {
    const int bz = (int)blockIdx.z;
    const int by = (int)blockIdx.y;
    const int bx = (int)blockIdx.x;
    const int blk_plane = gd_x * gd_y;
    const size_t blk_idx = (size_t)bz * blk_plane + (size_t)by * gd_x + (size_t)bx;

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

    // Shared 2D guide soft potential: non-negative, capped, decays near target.
    float guide_mult = 1.0f;
    float guide_aniso = 0.0f;
    if (guide_enabled != 0 && preferred_layer_mask != 0 && ((preferred_layer_mask >> l) & 1)) {
        float sd = guide_sdf[xy_idx];
        if (sd < 1.0e30f && release_r > 0.01f) {
            float eff = fabsf(sd - d_star);
            if (eff < release_r) {
                float s = guide_s_param[xy_idx];
                float target_decay = fminf(fabsf(s - target_s) / release_r, 1.0f);
                float shape = 1.0f - eff / release_r;
                guide_mult = 1.0f + alpha * shape * shape * target_decay;
                // Tangential penalty for 45-degree staircase jitter in oblique corridors.
                float tx = guide_tan_dir[xy_idx * 2];
                float ty = guide_tan_dir[xy_idx * 2 + 1];
                guide_aniso = beta * shape * shape * target_decay;
                guide_mult += guide_aniso * (1.0f - (tx * tx + ty * ty) * 0.5f);
            }
        }
    }
    mult *= guide_mult;

    const float step_h = pitch * h_pen[l] * mult;
    const float step_v = pitch * v_pen[l] * mult;
    const float step_d = pitch * 1.41421356f * 0.5f * (h_pen[l] + v_pen[l]) * mult;
    const int dxs[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    const int dys[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    float step[8];
    for (int h = 0; h < 8; ++h) {
        float base_step = (h == 0 || h == 4) ? step_h : ((h == 2 || h == 6) ? step_v : step_d);
        if (guide_enabled != 0 && guide_aniso > 0.0f) {
            float ex = (float)dxs[h] * 0.70710678f;
            float ey = (float)dys[h] * 0.70710678f;
            float tx = guide_tan_dir[xy_idx * 2];
            float ty = guide_tan_dir[xy_idx * 2 + 1];
            float dot = fabsf(ex * tx + ey * ty);
            base_step += pitch * guide_aniso * (1.0f - dot);
        }
        step[h] = base_step;
    }

    const bool vok = (own_via_open[xy_idx] != 0) ||
        (hard_hole[xy_idx] == 0 && static_via[xy_idx] <= 0 && demand_drl[xy_idx] <= 0 &&
         (!strict_hard || demand_via[xy_idx] <= 0));
    const float v_cong = (!strict_hard && own_via_open[xy_idx] == 0 && demand_via[xy_idx] > 0)
        ? (p_fac * 24.0f * (float)demand_via[xy_idx]) : 0.0f;

    bool changed = false;
    {
        const size_t idx8 = base + (size_t)8 * plane + xy_idx;
        const float cur8 = dist_in[idx8];
        if (!pass) {
            dist_out[idx8] = cur8;
        } else {
            float best8 = cur8;
            for (int d = 0; d < 8; ++d) {
                float c = dist_in[base + (size_t)d * plane + xy_idx];
                if (c < best8) best8 = c;
            }
            if (vok) {
                for (int l2 = 0; l2 < nl; ++l2) {
                    if (l2 == l) continue;
                    const size_t b2 = (size_t)l2 * 9 * plane;
                    float c = dist_in[b2 + (size_t)8 * plane + xy_idx] + via_cost + v_cong;
                    if (c < best8) best8 = c;
                }
            }
            dist_out[idx8] = best8;
            if (best8 < cur8 - 1e-4f) changed = true;
        }
    }
    for (int h = 0; h < 8; ++h) {
        const size_t idx = base + (size_t)h * plane + xy_idx;
        const float cur = dist_in[idx];
        if (!pass) {
            dist_out[idx] = cur;
            continue;
        }
        float best = cur;
        const int px = gx - dxs[h];
        const int py = gy - dys[h];
        if (px >= rx0 && px <= rx1 && py >= ry0 && py <= ry1) {
            const size_t pxy = (size_t)py * nx + (size_t)px;
            for (int d = 0; d < 8; ++d) {
                float tc = v24_dir_turn_cost(d, h);
                if (tc >= 1.0e5f) continue;
                float c = dist_in[base + (size_t)d * plane + pxy] + step[h] + tc;
                if (c < best) best = c;
            }
            {
                float c8 = dist_in[base + (size_t)8 * plane + pxy] + step[h];
                if (c8 < best) best = c8;
            }
        }
        dist_out[idx] = best;
        if (best < cur - 1e-4f) changed = true;
    }
    if (changed) {
        *changed_flag = 1;
        blk_active_next[blk_idx] = 1;
    }
}
