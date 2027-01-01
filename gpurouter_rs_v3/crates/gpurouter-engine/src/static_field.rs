// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Static obstacle, keepout, pad, clearance inflation, and preferred-direction grid rasterizer.

use std::collections::HashMap;

use crate::types::{EngineBoardInput, PreferredDir};

/// Grid-space disk offset list `(oy, ox)` covering Euclidean radius `<= radius_cells`.
#[derive(Debug, Clone)]
pub struct DiskOffsets {
    pub oy: Vec<i32>,
    pub ox: Vec<i32>,
}

impl DiskOffsets {
    pub fn for_radius_cells(radius_cells: f64) -> Self {
        let r_ceil = radius_cells.ceil().max(0.0) as i32;
        let r2 = radius_cells * radius_cells + 1e-6;
        let mut oy = Vec::new();
        let mut ox = Vec::new();
        for dy in -r_ceil..=r_ceil {
            for dx in -r_ceil..=r_ceil {
                if ((dy * dy + dx * dx) as f64) <= r2 {
                    oy.push(dy);
                    ox.push(dx);
                }
            }
        }
        Self { oy, ox }
    }

    pub fn len(&self) -> usize {
        self.oy.len()
    }

    pub fn is_empty(&self) -> bool {
        self.oy.is_empty()
    }
}

/// CPU-side multi-layer static field mirroring the VRAM-resident GPU tensors.
pub struct StaticField {
    pub nl: usize,
    pub ny: usize,
    pub nx: usize,
    pub origin_x: f64,
    pub origin_y: f64,
    pub pitch: f64,
    pub net_to_id: HashMap<String, i32>,
    pub h_pen: Vec<f32>,
    pub v_pen: Vec<f32>,
    /// Permanent unroutable track cells (board edge margin + keepouts). Shape: `(nl, ny, nx)`.
    pub hard_perm: Vec<u8>,
    /// Permanent unroutable via center cells (board edge + keepouts + pad drill holes). Shape: `(ny, nx)`.
    pub hard_hole: Vec<u8>,
    /// Per-layer pad copper cell masks indexed by `net_id` (excluding net 0).
    pub pad_cells_by_pad: HashMap<String, Vec<(usize, i32, i32)>>,
}

impl StaticField {
    pub fn build(board: &EngineBoardInput, pitch_mil: f64) -> Self {
        let pitch = pitch_mil.max(0.5);
        let [x0, y0, x1, y1] = board.bounds();
        let origin_x = x0.floor();
        let origin_y = y0.floor();
        let nx = (((x1 - origin_x) / pitch).ceil() as usize) + 1;
        let ny = (((y1 - origin_y) / pitch).ceil() as usize) + 1;
        let nl = board.num_layers().max(1);
        let plane = ny * nx;
        let total = nl * plane;

        let mut sorted_nets: Vec<String> = board
            .nets
            .iter()
            .map(|n| n.name.clone())
            .filter(|n| !n.is_empty())
            .collect();
        sorted_nets.sort();
        sorted_nets.dedup();
        let mut net_to_id = HashMap::new();
        for (idx, name) in sorted_nets.into_iter().enumerate() {
            net_to_id.insert(name, (idx + 1) as i32);
        }

        // Preferred layer direction penalties (clean orthogonal bias, light enough to allow detours).
        let mut h_pen = Vec::with_capacity(nl);
        let mut v_pen = Vec::with_capacity(nl);
        for li in 0..nl {
            let pref = board
                .layers
                .get(li)
                .map(|l| l.preferred_dir)
                .unwrap_or(PreferredDir::Any);
            match pref {
                PreferredDir::Horizontal => {
                    h_pen.push(1.0);
                    v_pen.push(1.35);
                }
                PreferredDir::Vertical => {
                    h_pen.push(1.35);
                    v_pen.push(1.0);
                }
                PreferredDir::Any => {
                    h_pen.push(1.0);
                    v_pen.push(1.0);
                }
            }
        }

        let r = &board.rules;
        let max_w = board
            .nets
            .iter()
            .map(|n| n.width_mil)
            .fold(r.default_track_width, f64::max);
        let chord_margin = 0.60 * pitch;
        let edge_margin_trk = r.clearance_copper_edge + 0.5 * max_w + chord_margin;
        let edge_margin_via = r.clearance_copper_edge + 0.5 * r.default_via_diameter + chord_margin;
        let ko_inflate_trk = r.clearance_keepout + 0.5 * max_w + 0.75 * pitch;
        let ko_inflate_via = r.clearance_keepout + 0.5 * r.default_via_diameter + 0.75 * pitch;
        let hole_inflate_via = r.clearance_hole_hole + r.default_via_drill + chord_margin;

        let mut hard_perm = vec![0u8; total];
        let mut hard_hole = vec![0u8; plane];

        // 1. Board outline safe margin
        let outline = if board.outline.len() > 1 && board.outline[0] == *board.outline.last().unwrap() {
            &board.outline[..board.outline.len() - 1]
        } else {
            &board.outline[..]
        };
        for gy in 0..ny {
            let y = origin_y + (gy as f64) * pitch;
            for gx in 0..nx {
                let x = origin_x + (gx as f64) * pitch;
                let inside = point_in_poly(x, y, outline);
                let edge_d = dist_point_to_poly_boundary(x, y, outline);
                let xy = gy * nx + gx;
                if !inside || edge_d < edge_margin_trk {
                    for l in 0..nl {
                        hard_perm[l * plane + xy] = 1;
                    }
                }
                if !inside || edge_d < edge_margin_via {
                    hard_hole[xy] = 1;
                }
            }
        }

        // 2. Keepouts (inflated for track and via clearances)
        for ko in &board.keepouts {
            if ko.polygon.len() < 3 {
                continue;
            }
            let [bx0, by0, bx1, by1] = poly_bbox(&ko.polygon);
            let pad_max = ko_inflate_trk.max(ko_inflate_via) + pitch;
            let gx0 = ((bx0 - pad_max - origin_x) / pitch).floor().max(0.0) as usize;
            let gy0 = ((by0 - pad_max - origin_y) / pitch).floor().max(0.0) as usize;
            let gx1 = ((bx1 + pad_max - origin_x) / pitch).ceil().min((nx - 1) as f64) as usize;
            let gy1 = ((by1 + pad_max - origin_y) / pitch).ceil().min((ny - 1) as f64) as usize;
            for gy in gy0..=gy1 {
                let y = origin_y + (gy as f64) * pitch;
                for gx in gx0..=gx1 {
                    let x = origin_x + (gx as f64) * pitch;
                    let d = signed_dist_to_poly(x, y, &ko.polygon); // <=0 inside
                    if d < ko_inflate_trk {
                        let xy = gy * nx + gx;
                        for &li in &ko.layers {
                            if li < nl {
                                hard_perm[li * plane + xy] = 1;
                            }
                        }
                    }
                    if d < ko_inflate_via {
                        hard_hole[gy * nx + gx] = 1;
                    }
                }
            }
        }

        // 3. Pad drill holes block unrelated vias at drill-to-drill distance
        for pad in &board.pads {
            if pad.drill_diameter > 0.0 {
                let rad = 0.5 * pad.drill_diameter + hole_inflate_via;
                mark_circle_2d(&mut hard_hole, ny, nx, origin_x, origin_y, pitch, pad.x, pad.y, rad);
            }
        }

        // 4. Pad exact cell lists (for `term_open`, foreign obstacle stamping, and multi-source seeding)
        let mut pad_cells_by_pad = HashMap::new();
        for pad in &board.pads {
            let ring = pad.copper_ring();
            let [bx0, by0, bx1, by1] = poly_bbox(&ring);
            let gx0 = ((bx0 - 0.5 * pitch - origin_x) / pitch).floor().max(0.0) as usize;
            let gy0 = ((by0 - 0.5 * pitch - origin_y) / pitch).floor().max(0.0) as usize;
            let gx1 = ((bx1 + 0.5 * pitch - origin_x) / pitch).ceil().min((nx - 1) as f64) as usize;
            let gy1 = ((by1 + 0.5 * pitch - origin_y) / pitch).ceil().min((ny - 1) as f64) as usize;
            let mut cells = Vec::new();
            for gy in gy0..=gy1 {
                let y = origin_y + (gy as f64) * pitch;
                for gx in gx0..=gx1 {
                    let x = origin_x + (gx as f64) * pitch;
                    if signed_dist_to_poly(x, y, &ring) <= 0.5 * pitch {
                        for &li in &pad.layers {
                            if li < nl {
                                cells.push((li, gx as i32, gy as i32));
                            }
                        }
                    }
                }
            }
            if cells.is_empty() {
                let (cx, cy) = world_to_grid_raw(pad.x, pad.y, origin_x, origin_y, pitch, nx, ny);
                for &li in &pad.layers {
                    if li < nl {
                        cells.push((li, cx as i32, cy as i32));
                    }
                }
            }
            pad_cells_by_pad.insert(pad.id.clone(), cells);
        }

        Self {
            nl,
            ny,
            nx,
            origin_x,
            origin_y,
            pitch,
            net_to_id,
            h_pen,
            v_pen,
            hard_perm,
            hard_hole,
            pad_cells_by_pad,
        }
    }

    pub fn xy_to_grid(&self, x: f64, y: f64) -> (i32, i32) {
        let (gx, gy) = world_to_grid_raw(x, y, self.origin_x, self.origin_y, self.pitch, self.nx, self.ny);
        (gx as i32, gy as i32)
    }

    pub fn grid_to_xy(&self, gx: i32, gy: i32) -> [f64; 2] {
        [
            self.origin_x + (gx as f64) * self.pitch,
            self.origin_y + (gy as f64) * self.pitch,
        ]
    }

    /// Rasterize a track segment polyline into deduplicated grid `(gx, gy)` cells via Bresenham/supercover.
    pub fn rasterize_track_cells(&self, points: &[[f64; 2]]) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        for w in points.windows(2) {
            let steps = (((w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])) / (self.pitch * 0.5))
                .ceil()
                .max(1.0) as usize;
            for s in 0..=steps {
                let t = (s as f64) / (steps as f64);
                let x = w[0][0] + (w[1][0] - w[0][0]) * t;
                let y = w[0][1] + (w[1][1] - w[0][1]) * t;
                out.push(self.xy_to_grid(x, y));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Collect all cells within `inflate_mil` of a polygon ring on a layer, clamped to grid bounds.
    pub fn inflated_poly_cells(&self, ring: &[[f64; 2]], inflate_mil: f64) -> Vec<(i32, i32)> {
        if ring.len() < 3 {
            return Vec::new();
        }
        let [bx0, by0, bx1, by1] = poly_bbox(ring);
        let gx0 = ((bx0 - inflate_mil - self.origin_x) / self.pitch).floor().max(0.0) as usize;
        let gy0 = ((by0 - inflate_mil - self.origin_y) / self.pitch).floor().max(0.0) as usize;
        let gx1 = ((bx1 + inflate_mil - self.origin_x) / self.pitch)
            .ceil()
            .min((self.nx - 1) as f64) as usize;
        let gy1 = ((by1 + inflate_mil - self.origin_y) / self.pitch)
            .ceil()
            .min((self.ny - 1) as f64) as usize;
        let mut out = Vec::new();
        for gy in gy0..=gy1 {
            let y = self.origin_y + (gy as f64) * self.pitch;
            for gx in gx0..=gx1 {
                let x = self.origin_x + (gx as f64) * self.pitch;
                if signed_dist_to_poly(x, y, ring) < inflate_mil {
                    out.push((gx as i32, gy as i32));
                }
            }
        }
        out
    }

    pub fn inflated_circle_cells(&self, cx: f64, cy: f64, radius_mil: f64) -> Vec<(i32, i32)> {
        let gx0 = ((cx - radius_mil - self.origin_x) / self.pitch).floor().max(0.0) as usize;
        let gy0 = ((cy - radius_mil - self.origin_y) / self.pitch).floor().max(0.0) as usize;
        let gx1 = ((cx + radius_mil - self.origin_x) / self.pitch)
            .ceil()
            .min((self.nx - 1) as f64) as usize;
        let gy1 = ((cy + radius_mil - self.origin_y) / self.pitch)
            .ceil()
            .min((self.ny - 1) as f64) as usize;
        let r2 = radius_mil * radius_mil;
        let mut out = Vec::new();
        for gy in gy0..=gy1 {
            let y = self.origin_y + (gy as f64) * self.pitch;
            for gx in gx0..=gx1 {
                let x = self.origin_x + (gx as f64) * self.pitch;
                let dx = x - cx;
                let dy = y - cy;
                if dx * dx + dy * dy < r2 {
                    out.push((gx as i32, gy as i32));
                }
            }
        }
        out
    }
}

fn world_to_grid_raw(
    x: f64,
    y: f64,
    ox: f64,
    oy: f64,
    pitch: f64,
    nx: usize,
    ny: usize,
) -> (usize, usize) {
    let gx = ((x - ox) / pitch).round().clamp(0.0, (nx - 1) as f64) as usize;
    let gy = ((y - oy) / pitch).round().clamp(0.0, (ny - 1) as f64) as usize;
    (gx, gy)
}

fn mark_circle_2d(
    mask: &mut [u8],
    ny: usize,
    nx: usize,
    ox: f64,
    oy: f64,
    pitch: f64,
    cx: f64,
    cy: f64,
    radius: f64,
) {
    let gx0 = ((cx - radius - ox) / pitch).floor().max(0.0) as usize;
    let gy0 = ((cy - radius - oy) / pitch).floor().max(0.0) as usize;
    let gx1 = ((cx + radius - ox) / pitch).ceil().min((nx - 1) as f64) as usize;
    let gy1 = ((cy + radius - oy) / pitch).ceil().min((ny - 1) as f64) as usize;
    let r2 = radius * radius;
    for gy in gy0..=gy1 {
        let y = oy + (gy as f64) * pitch;
        for gx in gx0..=gx1 {
            let x = ox + (gx as f64) * pitch;
            let dx = x - cx;
            let dy = y - cy;
            if dx * dx + dy * dy < r2 {
                mask[gy * nx + gx] = 1;
            }
        }
    }
}

fn poly_bbox(ring: &[[f64; 2]]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in ring {
        if p[0] < min_x { min_x = p[0]; }
        if p[1] < min_y { min_y = p[1]; }
        if p[0] > max_x { max_x = p[0]; }
        if p[1] > max_y { max_y = p[1]; }
    }
    [min_x, min_y, max_x, max_y]
}

fn dist_pt_to_seg(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-18 {
        return (px - ax).hypot(py - ay);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
    (px - (ax + t * dx)).hypot(py - (ay + t * dy))
}

fn dist_point_to_poly_boundary(px: f64, py: f64, ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n == 0 {
        return f64::INFINITY;
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let d = dist_pt_to_seg(px, py, a[0], a[1], b[0], b[1]);
        if d < best {
            best = d;
        }
    }
    best
}

fn point_in_poly(px: f64, py: f64, ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (ring[i][0], ring[i][1]);
        let (xj, yj) = (ring[j][0], ring[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn signed_dist_to_poly(px: f64, py: f64, ring: &[[f64; 2]]) -> f64 {
    let d = dist_point_to_poly_boundary(px, py, ring);
    if point_in_poly(px, py, ring) { -d } else { d }
}
