// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Guide soft-potential field rasterizer (`guide_field.rs`).
//!
//! Rasterizes hand-drawn guide polylines into 2D `sdf[y,x]`, `s_param[y,x]` and
//! `tan_dir[y,x]`; assigns parallel lanes by source-pad normal projection,
//! detects destination-end inversion and widens `release_radius`, and produces a
//! strictly non-negative, capped (`alpha * strength`) soft cost increment that
//! decays to zero near the target. Phase 1 injects this increment into the
//! existing wavefront per-cell cost channel (`history` multiplier) with **zero
//! PTX recompilation**.

use std::collections::BTreeMap;

use crate::guide::{
    auto_widen_release_radius, dist_to_polyline, polyline_normal, CorridorMatch, GuideCorridor,
    GuideDocument, GuideNetRef,
};

/// Default upper bound on the soft-guide cost increment (`alpha * strength`).
pub const DEFAULT_ALPHA: f64 = 1.8;

/// Rasterized 2D guide field on the routing grid (coordinates in mils).
#[derive(Debug, Clone)]
pub struct GuideField {
    pub nx: usize,
    pub ny: usize,
    pub origin_x: f64,
    pub origin_y: f64,
    pub pitch: f64,
    /// Corridor signed distance (mils) to the nearest corridor centerline.
    pub sdf: Vec<f32>,
    /// Normalised arc parameter `[0, 1]` along the nearest corridor.
    pub s_param: Vec<f32>,
    /// Unit tangent `(tx, ty)` of the nearest corridor at `s_param`.
    pub tan_dir: Vec<[f32; 2]>,
    /// Per-corridor lane offset (mils) assigned to each matched net.
    pub lane_offsets: BTreeMap<String, f64>,
    /// Effective release radius per corridor (mils, auto-widened on inversion).
    pub release_radius_mil: Vec<f64>,
    /// Destination inversion rate per corridor.
    pub inversion_rate: Vec<f64>,
    /// `alpha * strength` upper bound per corridor.
    pub cost_cap: Vec<f32>,
    /// Preferred copper layers per corridor (empty = all).
    pub preferred_layers: Vec<Vec<usize>>,
    /// Corridor polylines in mils.
    pub polylines_mil: Vec<Vec<(f64, f64)>>,
    /// Default soft avoidance coefficient for unguided nets in the first pass.
    pub unguided_corridor_reserve: f64,
    /// Set of nets matched to a guide corridor.
    pub guided_nets: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GuideFitness {
    pub matched_nets: usize,
    pub guided_cells: usize,
    pub corridor_cells: usize,
    pub auto_forked_nets: usize,
    pub corridor_ratio: f64,
}

impl GuideField {
    /// Rasterize all corridors in `doc` over the grid defined by `sfield` geometry.
    pub fn build(
        doc: &GuideDocument,
        matches: &[CorridorMatch],
        nets: &[GuideNetRef],
        origin_x: f64,
        origin_y: f64,
        pitch: f64,
        nx: usize,
        ny: usize,
    ) -> Self {
        let plane = nx * ny;
        let mut sdf = vec![f32::INFINITY; plane];
        let mut s_param = vec![0.0f32; plane];
        let mut tan_dir = vec![[0.0f32, 1.0f32]; plane];
        let mut lane_offsets = BTreeMap::new();
        let mut release_radius_mil = Vec::new();
        let mut inversion_rate = Vec::new();
        let mut cost_cap = Vec::new();
        let mut preferred_layers = Vec::new();
        let mut polylines_mil = Vec::new();

        for (ci, corridor) in doc.corridors.iter().enumerate() {
            let poly = corridor.polyline_mil();
            polylines_mil.push(poly.clone());
            preferred_layers.push(corridor.preferred_layers.clone());
            let corridor_matches: Vec<CorridorMatch> = matches
                .iter()
                .filter(|m| m.corridor_idx == ci)
                .cloned()
                .collect();
            let (radius, rate) = auto_widen_release_radius(corridor, &corridor_matches, nets);
            release_radius_mil.push(radius);
            inversion_rate.push(rate);
            cost_cap.push((DEFAULT_ALPHA * corridor.strength.max(0.0)) as f32);
            for m in corridor_matches {
                lane_offsets.insert(m.net.clone(), m.lane_offset_mil);
            }
            if poly.len() < 2 {
                continue;
            }
            // Bounding box of the corridor plus its release radius, clipped to the grid.
            let pad = radius + corridor.release_radius_mil() * 2.0 + 20.0;
            let mut x0 = f64::INFINITY;
            let mut y0 = f64::INFINITY;
            let mut x1 = f64::NEG_INFINITY;
            let mut y1 = f64::NEG_INFINITY;
            for &(px, py) in &poly {
                x0 = x0.min(px);
                y0 = y0.min(py);
                x1 = x1.max(px);
                y1 = y1.max(py);
            }
            let gx0 = (((x0 - pad - origin_x) / pitch).floor().max(0.0) as usize).min(nx.saturating_sub(1));
            let gy0 = (((y0 - pad - origin_y) / pitch).floor().max(0.0) as usize).min(ny.saturating_sub(1));
            let gx1 = (((x1 + pad - origin_x) / pitch).ceil().max(0.0) as usize).min(nx.saturating_sub(1));
            let gy1 = (((y1 + pad - origin_y) / pitch).ceil().max(0.0) as usize).min(ny.saturating_sub(1));

            for gy in gy0..=gy1 {
                let wy = origin_y + (gy as f64) * pitch;
                for gx in gx0..=gx1 {
                    let wx = origin_x + (gx as f64) * pitch;
                    let (dist, s) = dist_to_polyline(wx, wy, &poly);
                    let idx = gy * nx + gx;
                    if dist < (sdf[idx] as f64) {
                        sdf[idx] = dist as f32;
                        s_param[idx] = s as f32;
                        let (nx_v, ny_v) = polyline_normal(&poly, s);
                        // Unit tangent perpendicular to normal.
                        tan_dir[idx] = [ny_v as f32, -nx_v as f32];
                    }
                }
            }
        }

        let mut guided_nets: Vec<String> = matches.iter().map(|m| m.net.clone()).collect();
        guided_nets.sort();
        guided_nets.dedup();

        Self {
            nx,
            ny,
            origin_x,
            origin_y,
            pitch,
            sdf,
            s_param,
            tan_dir,
            lane_offsets,
            release_radius_mil,
            inversion_rate,
            cost_cap,
            preferred_layers,
            polylines_mil,
            unguided_corridor_reserve: doc.unguided_corridor_reserve.clamp(0.0, 4.0),
            guided_nets,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.polylines_mil.is_empty()
    }

    /// Corridor index that owns `net`, if any.
    pub fn corridor_for_net(&self, net: &str, matches: &[CorridorMatch]) -> Option<usize> {
        matches.iter().find(|m| m.net == net).map(|m| m.corridor_idx)
    }

    /// Strictly non-negative, capped (`alpha * strength`) soft cost increment at `(gx, gy)`.
    ///
    /// `reserve_scale`: `1.0` for the first unguided avoidance pass, linearly
    /// decaying to `0.0` in Pass B (0 for guided nets).
    pub fn cell_cost(
        &self,
        net: &str,
        corridor_idx: Option<usize>,
        gx: usize,
        gy: usize,
        target_xy: [f64; 2],
        reserve_scale: f64,
    ) -> f32 {
        if self.is_empty() || gx >= self.nx || gy >= self.ny {
            return 0.0;
        }
        let idx = gy * self.nx + gx;
        let d = self.sdf[idx];
        if !d.is_finite() {
            return 0.0;
        }
        let (radius, cap, lane_offset) = match corridor_idx {
            Some(ci) => {
                let r = self.release_radius_mil.get(ci).copied().unwrap_or(39.37);
                let cap = self.cost_cap.get(ci).copied().unwrap_or(DEFAULT_ALPHA as f32);
                let lane = self.lane_offsets.get(net).copied().unwrap_or(0.0);
                (r, cap, lane)
            }
            None => {
                let reserve = self.unguided_corridor_reserve * reserve_scale;
                if reserve <= 0.0 {
                    return 0.0;
                }
                let r = self.release_radius_mil.first().copied().unwrap_or(39.37);
                let cap = (self.cost_cap.first().copied().unwrap_or(DEFAULT_ALPHA as f32)
                    * reserve as f32)
                    .min(DEFAULT_ALPHA as f32);
                (r, cap, 0.0)
            }
        };
        let r = radius.max(1e-3);
        let eff_d = (d as f64 - lane_offset.abs()).abs();
        if eff_d >= r {
            return 0.0;
        }
        // Near-target decay: the corridor must not distort the final approach into a pad.
        let wx = self.origin_x + (gx as f64) * self.pitch;
        let wy = self.origin_y + (gy as f64) * self.pitch;
        let dt = (wx - target_xy[0]).hypot(wy - target_xy[1]);
        let target_decay = (dt / r).clamp(0.0, 1.0);
        let shape = (1.0 - eff_d / r).powi(2);
        (cap as f64 * shape * target_decay).clamp(0.0, cap as f64) as f32
    }

    /// Build a per-plane field of soft cost increments for one net.
    pub fn plane_costs(
        &self,
        net: &str,
        corridor_idx: Option<usize>,
        target_xy: [f64; 2],
        reserve_scale: f64,
    ) -> Vec<f32> {
        let plane = self.nx * self.ny;
        let mut out = vec![0.0f32; plane];
        if self.is_empty() {
            return out;
        }
        for gy in 0..self.ny {
            for gx in 0..self.nx {
                let c = self.cell_cost(net, corridor_idx, gx, gy, target_xy, reserve_scale);
                if c > 0.0 {
                    out[gy * self.nx + gx] = c;
                }
            }
        }
        out
    }

    /// Compose the host `history` multiplier vector with the guide soft-potential delta.
    /// Returns `None` (zero allocation, byte-identical v2.4.1 path) when no guide is active.
    pub fn compose_history(
        &self,
        history: &[f32],
        nl: usize,
        plane_delta: &[f32],
        allowed_layers: &[usize],
    ) -> Option<Vec<f32>> {
        if self.is_empty() || plane_delta.is_empty() {
            return None;
        }
        let plane = self.nx * self.ny;
        if history.len() != nl * plane || plane_delta.len() != plane {
            return None;
        }
        let mut composed = history.to_vec();
        for l in 0..nl {
            if !allowed_layers.is_empty() && !allowed_layers.contains(&l) {
                continue;
            }
            let base = l * plane;
            for xy in 0..plane {
                let d = plane_delta[xy];
                if d > 0.0 {
                    composed[base + xy] *= 1.0 + d;
                }
            }
        }
        Some(composed)
    }

    /// Quantify how closely routed tracks follow the guide corridors.
    pub fn fitness(&self, routed_points: &[[f64; 2]], net_corridor_map: &BTreeMap<String, usize>) -> GuideFitness {
        let mut guided_cells = 0usize;
        let mut corridor_cells = 0usize;
        for &[x, y] in routed_points {
            let (d, _) = {
                let mut best = (f64::INFINITY, 0.0);
                for poly in &self.polylines_mil {
                    let v = dist_to_polyline(x, y, poly);
                    if v.0 < best.0 {
                        best = v;
                    }
                }
                best
            };
            let r = self.release_radius_mil.first().copied().unwrap_or(39.37);
            if d.is_finite() {
                corridor_cells += 1;
                if d <= r {
                    guided_cells += 1;
                }
            }
        }
        let auto_forked_nets = self
            .inversion_rate
            .iter()
            .filter(|&&r| r > 0.25)
            .count()
            + net_corridor_map.len().saturating_sub(self.polylines_mil.len());
        GuideFitness {
            matched_nets: self.guided_nets.len(),
            guided_cells,
            corridor_cells,
            auto_forked_nets,
            corridor_ratio: if corridor_cells == 0 {
                0.0
            } else {
                (guided_cells as f64 / corridor_cells as f64) * 100.0
            },
        }
    }
}

/// Helper to convert a `GuideCorridor` + its matched nets into `GuideNetRef`s for reporting.
pub fn corridor_net_summary(corridor: &GuideCorridor, matches: &[CorridorMatch]) -> String {
    let hits: Vec<&str> = matches
        .iter()
        .filter(|m| m.corridor_idx == 0)
        .map(|m| m.net.as_str())
        .collect();
    format!(
        "{} [{}] strength={} radius_mm={} nets={}",
        corridor.id,
        corridor.source_refdes,
        corridor.strength,
        corridor.release_radius_mm,
        hits.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guide::GuideDocument;

    fn sample() -> (GuideDocument, Vec<CorridorMatch>, Vec<GuideNetRef>) {
        let doc = GuideDocument::parse_str(
            r#"{"unguided_corridor_reserve":0.35,"corridors":[
                {"id":"g1","net_filter":"N*","polyline_mm":[[0,0],[10,0]],"strength":1.0,"release_radius_mm":1.0}
            ]}"#,
        )
        .unwrap();
        let matches = vec![CorridorMatch {
            corridor_idx: 0,
            net: "N1".into(),
            score: 0.0,
            lane_offset_mil: 0.0,
            disambiguated: false,
        }];
        let nets = vec![GuideNetRef {
            name: "N1".into(),
            pads: vec![(0.0, 20.0, "U1.1".into()), (400.0, 20.0, "U2.1".into())],
        }];
        (doc, matches, nets)
    }

    #[test]
    fn sdf_and_soft_cost_are_nonnegative_capped_and_decay_near_target() {
        let (doc, matches, nets) = sample();
        let field = GuideField::build(&doc, &matches, &nets, 0.0, 0.0, 5.0, 100, 40);
        assert!(field.sdf[4 * 100 + 40].is_finite());
        let center = field.cell_cost("N1", Some(0), 40, 4, [400.0, 20.0], 0.0);
        assert!(center > 0.0 && center <= DEFAULT_ALPHA as f32, "center={center}");
        let at_target = field.cell_cost("N1", Some(0), 40, 4, [200.0, 20.0], 0.0);
        assert_eq!(at_target, 0.0, "cost must decay to zero near the target");
        let reserve = field.cell_cost("OTHER", None, 40, 4, [400.0, 20.0], 1.0);
        assert!(reserve > 0.0 && reserve <= center, "reserve={reserve} center={center}");
        let reserve_b = field.cell_cost("OTHER", None, 40, 4, [400.0, 20.0], 0.0);
        assert_eq!(reserve_b, 0.0, "Pass B decays reserve to zero");
    }

    #[test]
    fn compose_history_is_none_when_no_corridor() {
        let (_, _, _) = sample();
        let empty = GuideField {
            nx: 2,
            ny: 2,
            origin_x: 0.0,
            origin_y: 0.0,
            pitch: 1.0,
            sdf: vec![f32::INFINITY; 4],
            s_param: vec![0.0; 4],
            tan_dir: vec![[0.0, 1.0]; 4],
            lane_offsets: BTreeMap::new(),
            release_radius_mil: vec![],
            inversion_rate: vec![],
            cost_cap: vec![],
            preferred_layers: vec![],
            polylines_mil: vec![],
            unguided_corridor_reserve: 0.35,
            guided_nets: vec![],
        };
        assert!(empty.compose_history(&[1.0; 8], 2, &[0.0; 4], &[]).is_none());
    }
}
