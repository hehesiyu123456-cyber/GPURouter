// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Hand-drawn routing guide documents (`guide.rs`).
//!
//! Zero-dependency JSON model for user-drawn guide corridors plus deterministic
//! net auto-matching and multi-corridor disambiguation. All public coordinates
//! in the document are millimetres (`polyline_mm`); board geometry is in mils,
//! so `mm_to_mil` is applied when scoring against pads.

use std::collections::BTreeMap;

use crate::easyeda::{parse_json, Json};
use crate::ir::mm_to_mil;

/// How the router treats nets that have no matching guide corridor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuideScope {
    /// Route every net: guided nets first (Priority 0), unguided nets after (Priority 1).
    AllWithGuides,
    /// Route only nets that are matched by a guide corridor or explicitly selected.
    GuidedOnly,
}

impl GuideScope {
    pub fn as_str(&self) -> &'static str {
        match self {
            GuideScope::AllWithGuides => "all",
            GuideScope::GuidedOnly => "guided_only",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "all" | "all_with_guides" | "allwithguides" => Some(GuideScope::AllWithGuides),
            "guided_only" | "guidedonly" | "guided" | "only" => Some(GuideScope::GuidedOnly),
            _ => None,
        }
    }
}

/// One hand-drawn guide corridor.
#[derive(Debug, Clone, PartialEq)]
pub struct GuideCorridor {
    pub id: String,
    /// Component designator whose pad anchors the corridor source (e.g. `U1`).
    pub source_refdes: String,
    /// Net name filter: exact name, `*` wildcard pattern, or comma separated list.
    pub net_filter: String,
    pub exclude_nets: Vec<String>,
    /// Preferred copper layers (empty = any).
    pub preferred_layers: Vec<usize>,
    /// Corridor centerline polyline in millimetres.
    pub polyline_mm: Vec<(f64, f64)>,
    /// Soft-potential strength multiplier (`> 0`, default `1.0`).
    pub strength: f64,
    /// Parallel lane spacing multiplier relative to `track_width + clearance`.
    pub lane_spacing_mul: f64,
    /// Corridor half-width (release radius) in millimetres.
    pub release_radius_mm: f64,
    /// Maximum allowed angle (degrees) between pad-pair vector and corridor direction.
    pub auto_match_max_angle_deg: f64,
    /// Minimum Manhattan pad-to-pad distance (mm) for a net to be auto-matched.
    pub min_manhattan_mm: f64,
}

impl Default for GuideCorridor {
    fn default() -> Self {
        Self {
            id: "guide".to_string(),
            source_refdes: String::new(),
            net_filter: String::new(),
            exclude_nets: Vec::new(),
            preferred_layers: Vec::new(),
            polyline_mm: Vec::new(),
            strength: 1.0,
            lane_spacing_mul: 1.0,
            release_radius_mm: 1.0,
            auto_match_max_angle_deg: 45.0,
            min_manhattan_mm: 2.0,
        }
    }
}

/// Whole guide document (the `--guides <path>` JSON file).
#[derive(Debug, Clone, PartialEq)]
pub struct GuideDocument {
    pub version: String,
    pub scope: GuideScope,
    /// When true, old copper of guided target nets is stripped before routing.
    pub overwrite_guided_nets: bool,
    /// Soft avoidance coefficient applied to unguided nets in the first pass.
    pub unguided_corridor_reserve: f64,
    /// Explicit net selection (`--selected-nets` or `selected_nets` in the document).
    pub selected_nets: Vec<String>,
    pub corridors: Vec<GuideCorridor>,
}

impl Default for GuideDocument {
    fn default() -> Self {
        Self {
            version: "1.0".to_string(),
            scope: GuideScope::AllWithGuides,
            overwrite_guided_nets: false,
            unguided_corridor_reserve: 0.35,
            selected_nets: Vec::new(),
            corridors: Vec::new(),
        }
    }
}

/// Lightweight board net view consumed by the matcher (coordinates in mils).
#[derive(Debug, Clone)]
pub struct GuideNetRef {
    pub name: String,
    /// `(x, y, component_refdes)` of every pad on the net, in mils.
    pub pads: Vec<(f64, f64, String)>,
}

/// A resolved corridor -> net assignment.
#[derive(Debug, Clone, PartialEq)]
pub struct CorridorMatch {
    pub corridor_idx: usize,
    pub net: String,
    pub score: f64,
    /// Lane offset in mils assigned to this net inside a multi-net corridor.
    pub lane_offset_mil: f64,
    /// True when several corridors competed for the same net and only the best one kept it.
    pub disambiguated: bool,
}

fn json_f64(v: &Json, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Json::as_f64).filter(|n| n.is_finite()).unwrap_or(default)
}

fn json_string_list(v: &Json, key: &str) -> Vec<String> {
    match v.get(key) {
        Some(Json::Arr(items)) => items
            .iter()
            .filter_map(Json::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Json::Str(s)) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn json_usize_list(v: &Json, key: &str) -> Vec<usize> {
    match v.get(key) {
        Some(Json::Arr(items)) => items
            .iter()
            .filter_map(Json::as_f64)
            .filter(|n| *n >= 0.0 && n.is_finite())
            .map(|n| n as usize)
            .collect(),
        Some(Json::Num(n)) if *n >= 0.0 && n.is_finite() => vec![*n as usize],
        _ => Vec::new(),
    }
}

fn parse_polyline_mm(v: &Json) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    if let Some(arr) = v.get("polyline_mm").and_then(Json::as_arr) {
        for item in arr {
            if let Some(pair) = item.as_arr() {
                if pair.len() >= 2 {
                    if let (Some(x), Some(y)) = (pair[0].as_f64(), pair[1].as_f64()) {
                        if x.is_finite() && y.is_finite() {
                            out.push((x, y));
                        }
                    }
                }
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    // Fallback: `polyline` given as flat [x0, y0, x1, y1, ...] in mm.
    if let Some(flat) = v.get("polyline").and_then(Json::as_arr) {
        let nums: Vec<f64> = flat.iter().filter_map(Json::as_f64).collect();
        for pair in nums.chunks_exact(2) {
            out.push((pair[0], pair[1]));
        }
    }
    out
}

impl GuideCorridor {
    pub fn from_json(v: &Json) -> Self {
        let mut c = Self::default();
        if let Some(s) = v.get("id").and_then(Json::as_str) {
            c.id = s.to_string();
        }
        if let Some(s) = v.get("source_refdes").and_then(Json::as_str) {
            c.source_refdes = s.trim().to_string();
        }
        if let Some(s) = v.get("net_filter").and_then(Json::as_str) {
            c.net_filter = s.trim().to_string();
        } else if let Some(arr) = v.get("net_filter").and_then(Json::as_arr) {
            let joined: Vec<&str> = arr.iter().filter_map(Json::as_str).collect();
            c.net_filter = joined.join(",");
        } else if let Some(arr) = v.get("nets").and_then(Json::as_arr) {
            let joined: Vec<&str> = arr.iter().filter_map(Json::as_str).collect();
            c.net_filter = joined.join(",");
        }
        c.exclude_nets = json_string_list(v, "exclude_nets");
        c.preferred_layers = json_usize_list(v, "preferred_layers");
        c.polyline_mm = parse_polyline_mm(v);
        c.strength = json_f64(v, "strength", 1.0).max(0.0);
        c.lane_spacing_mul = json_f64(v, "lane_spacing_mul", 1.0).max(0.0);
        c.release_radius_mm = json_f64(v, "release_radius_mm", 1.0).max(0.05);
        c.auto_match_max_angle_deg = json_f64(v, "auto_match_max_angle_deg", 45.0).clamp(0.0, 180.0);
        c.min_manhattan_mm = json_f64(v, "min_manhattan_mm", 2.0).max(0.0);
        c
    }

    /// Corridor centerline in mils.
    pub fn polyline_mil(&self) -> Vec<(f64, f64)> {
        self.polyline_mm
            .iter()
            .map(|&(x, y)| (mm_to_mil(x), mm_to_mil(y)))
            .collect()
    }

    pub fn release_radius_mil(&self) -> f64 {
        mm_to_mil(self.release_radius_mm.max(0.05))
    }

    /// True when `net` passes the corridor's `net_filter` and is not excluded.
    pub fn accepts_net(&self, net: &str) -> bool {
        if self.exclude_nets.iter().any(|e| e == net) {
            return false;
        }
        let f = self.net_filter.trim();
        if f.is_empty() || f == "*" {
            return true;
        }
        f.split(',').map(|p| p.trim()).any(|pat| wildcard_match(pat, net))
    }

    /// True when the corridor source designator matches one of the net's pad refdes.
    pub fn anchors_to_net(&self, pads: &[(f64, f64, String)]) -> bool {
        let want = self.source_refdes.trim();
        if want.is_empty() {
            return true;
        }
        pads.iter().any(|(_, _, r)| refdes_matches(want, r))
    }
}

/// Case-insensitive `*` glob match.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_uppercase().chars().collect();
    let t: Vec<char> = text.to_ascii_uppercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// `U1` matches `U1`, `U1.3`, `U1-3`; `U1` also matches pad refdes starting with `U1.`.
fn refdes_matches(want: &str, pad_refdes: &str) -> bool {
    let w = want.to_ascii_uppercase();
    let r = pad_refdes.to_ascii_uppercase();
    if r == w {
        return true;
    }
    if let Some(rest) = r.strip_prefix(&w) {
        if rest.starts_with('.') || rest.starts_with('-') || rest.starts_with('_') {
            return true;
        }
    }
    false
}

fn dist_pt_seg(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64) {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-18 {
        return ((px - ax).hypot(py - ay), 0.0);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
    ((px - (ax + t * dx)).hypot(py - (ay + t * dy)), t)
}

/// Minimum distance (mil) from a point to a polyline plus the normalised arc parameter.
pub fn dist_to_polyline(px: f64, py: f64, poly: &[(f64, f64)]) -> (f64, f64) {
    if poly.is_empty() {
        return (f64::INFINITY, 0.0);
    }
    if poly.len() == 1 {
        return ((px - poly[0].0).hypot(py - poly[0].1), 0.0);
    }
    let mut total = 0.0f64;
    let mut seg_len = Vec::with_capacity(poly.len() - 1);
    for w in poly.windows(2) {
        let l = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        seg_len.push(l);
        total += l;
    }
    let total = total.max(1e-9);
    let mut best = (f64::INFINITY, 0.0);
    let mut acc = 0.0f64;
    for (i, w) in poly.windows(2).enumerate() {
        let (d, t) = dist_pt_seg(px, py, w[0].0, w[0].1, w[1].0, w[1].1);
        if d < best.0 {
            best = (d, (acc + t * seg_len[i]) / total);
        }
        acc += seg_len[i];
    }
    best
}

/// Normal unit vector at polyline parameter `s` (0..1), perpendicular to the tangent.
pub fn polyline_normal(poly: &[(f64, f64)], s: f64) -> (f64, f64) {
    if poly.len() < 2 {
        return (0.0, 1.0);
    }
    let mut total = 0.0f64;
    let mut seg_len = Vec::with_capacity(poly.len() - 1);
    for w in poly.windows(2) {
        let l = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        seg_len.push(l);
        total += l;
    }
    let total = total.max(1e-9);
    let target = s.clamp(0.0, 1.0) * total;
    let mut acc = 0.0f64;
    for (i, w) in poly.windows(2).enumerate() {
        if acc + seg_len[i] >= target || i + 1 == poly.len() - 1 {
            let dx = w[1].0 - w[0].0;
            let dy = w[1].1 - w[0].1;
            let l = dx.hypot(dy).max(1e-9);
            return (-dy / l, dx / l);
        }
        acc += seg_len[i];
    }
    (0.0, 1.0)
}

impl GuideDocument {
    /// Parse a guide document from JSON text.
    pub fn parse_str(text: &str) -> Result<Self, String> {
        let root = parse_json(text).map_err(|e| format!("guide JSON: {e}"))?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Json) -> Result<Self, String> {
        if root.as_obj().is_none() {
            return Err("guide document must be a JSON object".to_string());
        }
        let mut doc = Self::default();
        if let Some(v) = root.get("version") {
            doc.version = match v {
                Json::Str(s) => s.clone(),
                Json::Num(n) => format!("{}", n),
                _ => "1.0".to_string(),
            };
        }
        if let Some(s) = root.get("scope").and_then(Json::as_str) {
            doc.scope = GuideScope::parse(s).ok_or_else(|| {
                format!("invalid guide scope '{s}' (expected 'all' or 'guided_only')")
            })?;
        }
        doc.overwrite_guided_nets = root
            .get("overwrite_guided_nets")
            .map(|v| v.as_bool())
            .unwrap_or(false);
        doc.unguided_corridor_reserve = json_f64(root, "unguided_corridor_reserve", 0.35).clamp(0.0, 4.0);
        doc.selected_nets = json_string_list(root, "selected_nets");
        if let Some(arr) = root.get("corridors").and_then(Json::as_arr) {
            for (i, item) in arr.iter().enumerate() {
                let mut c = GuideCorridor::from_json(item);
                if c.id.trim().is_empty() || c.id == "guide" {
                    c.id = format!("corridor_{}", i + 1);
                }
                doc.corridors.push(c);
            }
        }
        Ok(doc)
    }

    /// Load a guide document from a UTF-8 file path.
    pub fn load_file(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read guide file '{}': {e}", path.display()))?;
        Self::parse_str(&text)
    }
}

/// Auto-match corridors to board nets with deterministic multi-corridor disambiguation.
///
/// For every corridor the candidate nets are filtered by `net_filter`, `exclude_nets`
/// and `source_refdes`; geometric fit (pad-pair direction vs. corridor direction and
/// mean pad distance to the corridor) selects the best net. When several corridors
/// compete for the same net, only the highest-scoring corridor keeps it.
pub fn match_guided_nets(doc: &GuideDocument, nets: &[GuideNetRef]) -> Vec<CorridorMatch> {
    let mut matches: Vec<CorridorMatch> = Vec::new();
    for (ci, corridor) in doc.corridors.iter().enumerate() {
        let poly = corridor.polyline_mil();
        if poly.len() < 2 {
            continue;
        }
        let (cx0, cy0) = poly[0];
        let (cx1, cy1) = *poly.last().unwrap();
        let corr_vec = (cx1 - cx0, cy1 - cy0);
        let corr_len = corr_vec.0.hypot(corr_vec.1).max(1e-9);
        let min_manhattan = mm_to_mil(corridor.min_manhattan_mm.max(0.0));
        let max_angle = corridor.auto_match_max_angle_deg;

        // Candidate nets that satisfy filter + refdes + geometry.
        let mut cands: Vec<(f64, String, f64, f64)> = Vec::new(); // (score, net, normal projection, manhattan)
        for n in nets {
            if n.pads.len() < 2 || !corridor.accepts_net(&n.name) {
                continue;
            }
            if !corridor.anchors_to_net(&n.pads) {
                continue;
            }
            // Pick the pad pair that best matches the corridor direction.
            let mut best_pair: Option<(f64, (f64, f64), (f64, f64))> = None;
            for i in 0..n.pads.len() {
                for j in 0..n.pads.len() {
                    if i == j {
                        continue;
                    }
                    let a = (n.pads[i].0, n.pads[i].1);
                    let b = (n.pads[j].0, n.pads[j].1);
                    let vx = b.0 - a.0;
                    let vy = b.1 - a.1;
                    let len = vx.hypot(vy);
                    if len < min_manhattan {
                        continue;
                    }
                    let cos = ((vx * corr_vec.0 + vy * corr_vec.1) / (len * corr_len)).clamp(-1.0, 1.0);
                    let ang = cos.acos().to_degrees();
                    let ang = ang.min(180.0 - ang);
                    if ang > max_angle {
                        continue;
                    }
                    // Prefer the pair that also has the highest directional alignment.
                    let key = -cos;
                    if best_pair.map(|(k, _, _)| key < k).unwrap_or(true) {
                        best_pair = Some((key, a, b));
                    }
                }
            }
            let Some((_, a, b)) = best_pair else {
                continue;
            };
            // Mean distance of the two anchor pads to the corridor polyline.
            let (da, sa) = dist_to_polyline(a.0, a.1, &poly);
            let (db, sb) = dist_to_polyline(b.0, b.1, &poly);
            let score = 0.5 * (da + db) + 0.25 * (sa + sb) * corridor.release_radius_mil();
            // Normal projection of the source pad (used for parallel lane ordering).
            let (nx, ny) = polyline_normal(&poly, sa);
            let proj = a.0 * nx + a.1 * ny;
            let manhattan = (b.0 - a.0).abs() + (b.1 - a.1).abs();
            cands.push((score, n.name.clone(), proj, manhattan));
        }
        cands.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
        // A corridor may carry several nets when `net_filter` is a wildcard: keep every
        // candidate that is close enough to the corridor (<= 2 * release radius) so they
        // can be laid out as parallel lanes.
        let band = corridor.release_radius_mil() * 2.5;
        let kept: Vec<(f64, String, f64, f64)> = cands
            .into_iter()
            .filter(|c| c.0 <= band)
            .collect();
        // Cap the number of parallel lanes a corridor can carry by physical
        // spacing (lane_spacing_mul * 10 mil track/clearance budget).
        let max_lanes = (corridor.release_radius_mm / (corridor.lane_spacing_mul.max(0.05) * 0.254))
            .floor()
            .clamp(1.0, 24.0) as usize;
        let mut picked = kept;
        if picked.len() > max_lanes {
            picked.truncate(max_lanes);
        }
        if picked.is_empty() {
            continue;
        }
        // Order picked nets by source-pad normal projection for lane assignment.
        let mut ordered = picked;
        ordered.sort_by(|x, y| x.2.total_cmp(&y.2).then_with(|| x.1.cmp(&y.1)));
        let n_lanes = ordered.len();
        let lane_spacing = corridor.lane_spacing_mul.max(0.0);
        for (rank, (score, net, _proj, _man)) in ordered.into_iter().enumerate() {
            let offset = if n_lanes <= 1 {
                0.0
            } else {
                (rank as f64 - 0.5 * (n_lanes as f64 - 1.0)) * lane_spacing
            };
            matches.push(CorridorMatch {
                corridor_idx: ci,
                net,
                score,
                lane_offset_mil: offset,
                disambiguated: false,
            });
        }
    }

    // Disambiguate: a net claimed by several corridors keeps only its best-scoring corridor.
    let mut claim_count: BTreeMap<String, usize> = BTreeMap::new();
    for m in &matches {
        *claim_count.entry(m.net.clone()).or_insert(0) += 1;
    }
    let mut best_by_net: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    for (mi, m) in matches.iter().enumerate() {
        let better = match best_by_net.get(&m.net) {
            Some((_, s)) => m.score < *s,
            None => true,
        };
        if better {
            best_by_net.insert(m.net.clone(), (mi, m.score));
        }
    }
    let mut out = Vec::with_capacity(matches.len());
    for (mi, mut m) in matches.into_iter().enumerate() {
        let winner = best_by_net.get(&m.net).map(|(w, _)| *w).unwrap_or(mi);
        if winner != mi {
            continue;
        }
        m.disambiguated = claim_count.get(&m.net).copied().unwrap_or(0) > 1;
        out.push(m);
    }
    out
}

/// Compute the destination-end inversion rate for a corridor's parallel lanes and
/// return an auto-widened release radius (mil) so crossed lanes can still be reached.
///
/// `matches` are the corridor's lane matches in source-normal order.
pub fn auto_widen_release_radius(
    corridor: &GuideCorridor,
    lane_matches: &[CorridorMatch],
    nets: &[GuideNetRef],
) -> (f64, f64) {
    let base = corridor.release_radius_mil();
    if lane_matches.len() < 2 {
        return (base, 0.0);
    }
    let poly = corridor.polyline_mil();
    let (nx, ny) = polyline_normal(&poly, 1.0);
    let mut dst_proj: Vec<f64> = Vec::with_capacity(lane_matches.len());
    for m in lane_matches {
        let Some(nr) = nets.iter().find(|n| n.name == m.net) else {
            return (base, 0.0);
        };
        let (_, s) = dist_to_polyline(nr.pads[0].0, nr.pads[0].1, &poly);
        let _ = s;
        // Destination pad = the pad farthest along the corridor direction.
        let mut best = f64::NEG_INFINITY;
        for (x, y, _) in &nr.pads {
            let p = x * nx + y * ny;
            if p > best {
                best = p;
            }
        }
        dst_proj.push(best);
    }
    let n = dst_proj.len();
    let mut inv = 0usize;
    let mut tot = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            tot += 1;
            if dst_proj[i] > dst_proj[j] {
                inv += 1;
            }
        }
    }
    let rate = if tot == 0 { 0.0 } else { inv as f64 / tot as f64 };
    // Inversion rate above 25% widens the release radius (up to 3x) so crossed lanes
    // can still enter the corridor near the destination.
    let widened = if rate > 0.25 {
        base * (1.0 + (rate - 0.25) * 4.0).clamp(1.0, 3.0)
    } else {
        base
    };
    (widened, rate)
}

/// Human-readable preview of the guide document and its net matches.
pub fn preview_json(doc: &GuideDocument, matches: &[CorridorMatch]) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"version\": \"{}\",\n", doc.version));
    out.push_str(&format!("  \"scope\": \"{}\",\n", doc.scope.as_str()));
    out.push_str(&format!("  \"overwrite_guided_nets\": {},\n", doc.overwrite_guided_nets));
    out.push_str(&format!(
        "  \"unguided_corridor_reserve\": {},\n",
        doc.unguided_corridor_reserve
    ));
    out.push_str("  \"corridors\": [\n");
    for (i, c) in doc.corridors.iter().enumerate() {
        let hits: Vec<&CorridorMatch> = matches.iter().filter(|m| m.corridor_idx == i).collect();
        out.push_str(&format!(
            "    {{\"id\": \"{}\", \"source_refdes\": \"{}\", \"net_filter\": \"{}\", \"points_mm\": {}, \"strength\": {}, \"release_radius_mm\": {}, \"matched_nets\": [{}]}}{}\n",
            c.id,
            c.source_refdes,
            c.net_filter,
            c.polyline_mm.len(),
            c.strength,
            c.release_radius_mm,
            hits.iter()
                .map(|m| format!(
                    "{{\"net\": \"{}\", \"score\": {:.3}, \"lane_offset_mil\": {:.2}}}",
                    m.net, m.score, m.lane_offset_mil
                ))
                .collect::<Vec<_>>()
                .join(", "),
            if i + 1 == doc.corridors.len() { "" } else { "," }
        ));
    }
    out.push_str("  ],\n");
    out.push_str(&format!("  \"matched_net_count\": {}\n", matches.len()));
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_doc() -> GuideDocument {
        GuideDocument::parse_str(
            r#"{
                "version": "1.0",
                "scope": "all",
                "overwrite_guided_nets": false,
                "unguided_corridor_reserve": 0.35,
                "corridors": [
                    {"id": "g1", "source_refdes": "U1", "net_filter": "DATA*",
                     "polyline_mm": [[0,0],[10,0],[20,0]], "strength": 1.2,
                     "release_radius_mm": 1.0, "auto_match_max_angle_deg": 45, "min_manhattan_mm": 2}
                ]
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn parse_guide_document_and_corridor() {
        let doc = sample_doc();
        assert_eq!(doc.scope, GuideScope::AllWithGuides);
        assert_eq!(doc.corridors.len(), 1);
        let c = &doc.corridors[0];
        assert_eq!(c.id, "g1");
        assert_eq!(c.source_refdes, "U1");
        assert_eq!(c.polyline_mm.len(), 3);
        assert!((c.strength - 1.2).abs() < 1e-9);
        assert!(c.accepts_net("DATA0"));
        assert!(!c.accepts_net("VCC"));
    }

    #[test]
    fn match_guided_nets_picks_best_geometric_fit() {
        let doc = sample_doc();
        // 10mm = 393.7mil; pads at y=0 near corridor y=0.
        let nets = vec![
            GuideNetRef {
                name: "DATA0".into(),
                pads: vec![(0.0, 10.0, "U1.1".into()), (787.0, 10.0, "U2.1".into())],
            },
            GuideNetRef {
                name: "DATA1".into(),
                pads: vec![(0.0, 400.0, "U1.2".into()), (787.0, 400.0, "U2.2".into())],
            },
        ];
        let m = match_guided_nets(&doc, &nets);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].net, "DATA0");
        assert_eq!(m[0].corridor_idx, 0);
    }

    #[test]
    fn match_guided_nets_disambiguates_duplicate_corridors() {
        let doc = GuideDocument::parse_str(
            r#"{"corridors":[
                {"id":"a","net_filter":"DATA0","polyline_mm":[[0,0],[20,0]]},
                {"id":"b","net_filter":"DATA0","polyline_mm":[[0,0.5],[20,0.5]]}
            ]}"#,
        )
        .unwrap();
        let nets = vec![GuideNetRef {
            name: "DATA0".into(),
            pads: vec![(0.0, 20.0, "U1.1".into()), (787.0, 20.0, "U2.1".into())],
        }];
        let m = match_guided_nets(&doc, &nets);
        assert_eq!(m.len(), 1, "only one corridor may own the net");
    }

    #[test]
    fn wildcard_and_refdes_matching() {
        assert!(wildcard_match("DATA*", "DATA7"));
        assert!(!wildcard_match("DATA*", "VCC"));
        assert!(refdes_matches("U1", "U1.3"));
        assert!(!refdes_matches("U1", "U10.3"));
    }

    #[test]
    fn auto_widen_detects_destination_inversion() {
        let c = GuideCorridor {
            release_radius_mm: 1.0,
            ..GuideCorridor::default()
        };
        let matches = vec![
            CorridorMatch { corridor_idx: 0, net: "A".into(), score: 0.0, lane_offset_mil: -10.0, disambiguated: false },
            CorridorMatch { corridor_idx: 0, net: "B".into(), score: 0.0, lane_offset_mil: 10.0, disambiguated: false },
        ];
        // Source A below B; destination A above B -> inversion.
        let nets = vec![
            GuideNetRef { name: "A".into(), pads: vec![(0.0, 0.0, "U1.1".into()), (787.0, 40.0, "U2.1".into())] },
            GuideNetRef { name: "B".into(), pads: vec![(0.0, 20.0, "U1.2".into()), (787.0, 0.0, "U2.2".into())] },
        ];
        let (radius, rate) = auto_widen_release_radius(&c, &matches, &nets);
        assert!(rate > 0.25, "rate={rate}");
        assert!(radius > c.release_radius_mil());
    }
}
