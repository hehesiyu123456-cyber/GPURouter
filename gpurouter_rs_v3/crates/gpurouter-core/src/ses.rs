// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Specctra SES exporter and round-trip reader, aligned to
// gpurouter_v24_unified/gpurouter/io/ses_io.py.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ir::{unit_to_mil_factor, Board, RouteResult, TrackSeg, ViaInst};
use crate::sexpr::{self, Node};

fn quote_atom(s: &str) -> String {
    sexpr::quote_atom(s)
}

fn fmt_g(v: f64) -> String {
    let mut s = String::new();
    let _ = write!(s, "{}", v);
    s
}

/// Remove redundant collinear interior points while keeping endpoints.
pub fn simplify_polyline(pts: &[(f64, f64)], eps_mil: f64) -> Vec<(f64, f64)> {
    let mut cleaned: Vec<(f64, f64)> = Vec::new();
    for p in pts {
        let xy = (p.0, p.1);
        if cleaned.is_empty()
            || ((xy.0 - cleaned.last().unwrap().0).powi(2)
                + (xy.1 - cleaned.last().unwrap().1).powi(2))
                .sqrt()
                > eps_mil
        {
            cleaned.push(xy);
        }
    }
    if cleaned.len() <= 2 {
        return cleaned;
    }
    let mut out = vec![cleaned[0]];
    for i in 1..cleaned.len() - 1 {
        let (x0, y0) = *out.last().unwrap();
        let (x1, y1) = cleaned[i];
        let (x2, y2) = cleaned[i + 1];
        let (dx1, dy1) = (x1 - x0, y1 - y0);
        let (dx2, dy2) = (x2 - x1, y2 - y1);
        let cross = (dx1 * dy2 - dy1 * dx2).abs();
        let dot = dx1 * dx2 + dy1 * dy2;
        let denom = ((dx1 * dx1 + dy1 * dy1).sqrt() + (dx2 * dx2 + dy2 * dy2).sqrt()).max(1e-12);
        if cross <= eps_mil * denom && dot >= 0.0 {
            continue;
        }
        out.push(cleaned[i]);
    }
    out.push(*cleaned.last().unwrap());
    out
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SesStats {
    pub nets: usize,
    pub wires: usize,
    pub vias: usize,
    pub bytes: usize,
}

/// Write `RouteResult` to Specctra `.ses` (resolution mil 1000).
pub fn export_ses(
    out_path: &str,
    board: &Board,
    result: &RouteResult,
    include_fixed: bool,
) -> Result<SesStats, String> {
    export_ses_with_via_mode(out_path, board, result, include_fixed, false)
}

/// Exact-via mode: encode ring/drill diameters in padstack names
/// (`{base}_l{lo}_{hi}_d{ring*1000}_h{drill*1000}`), mirroring
/// `GPUROUTER_SES_EXACT_VIA=1`.
pub fn export_ses_exact_via(
    out_path: &str,
    board: &Board,
    result: &RouteResult,
    include_fixed: bool,
) -> Result<SesStats, String> {
    export_ses_with_via_mode(out_path, board, result, include_fixed, true)
}

fn export_ses_with_via_mode(
    out_path: &str,
    board: &Board,
    result: &RouteResult,
    include_fixed: bool,
    exact_via: bool,
) -> Result<SesStats, String> {
    let sc = if board.resolution > 0 { board.resolution as f64 } else { 1000.0 };
    let design = quote_atom(if board.name.is_empty() { "board" } else { &board.name });
    let nl = board.num_layers();
    let base_via = board.rules.via_padstack_default.clone();

    let mut lines: Vec<String> = Vec::new();
    lines.push(format!("(session {}", design));
    lines.push(format!("  (base_design {})", design));
    lines.push("  (placement".to_string());
    lines.push(format!("    (resolution mil {})", board.resolution));
    let placements = if board.placement_meta.is_empty() {
        vec![("u1".to_string(), 0.0, 0.0, "front".to_string(), 0.0)]
    } else {
        board.placement_meta.clone()
    };
    for (cname, cx, cy, side, rot) in &placements {
        lines.push(format!("    (component {}", quote_atom(cname)));
        lines.push(format!(
            "      (place {} {} {} {} {})",
            quote_atom(cname),
            (cx * sc).round() as i64,
            (cy * sc).round() as i64,
            side,
            fmt_g(*rot)
        ));
        lines.push("    )".to_string());
    }
    lines.push("  )".to_string());
    lines.push("  (was_is".to_string());
    lines.push("  )".to_string());
    lines.push("  (routes ".to_string());
    lines.push(format!("    (resolution mil {})", board.resolution));
    lines.push("    (parser".to_string());
    lines.push(format!("      (host_cad \"{}\")", board.host_cad));
    lines.push(format!("      (host_version \"{}\")", board.host_version));
    lines.push("    )".to_string());

    let tracks = result.all_tracks(board, include_fixed);
    let vias = result.all_vias(board, include_fixed);

    // via_groups keyed by (base, lo, hi[, ring_int, drill_int]) -> max diameter
    let mut groups: BTreeMap<(String, usize, usize, i64, i64), f64> = BTreeMap::new();
    for v in &vias {
        let base = if v.padstack.is_empty() {
            base_via.clone()
        } else {
            v.padstack.clone()
        };
        let (lo, hi) = v.normalized_span(nl);
        let key = (
            base,
            lo,
            hi,
            (v.diameter * sc).round() as i64,
            (v.drill * sc).round() as i64,
        );
        let e = groups.entry(key).or_insert(0.0);
        *e = e.max(v.diameter);
    }
    if groups.is_empty() {
        let key = (
            base_via.clone(),
            0,
            nl.saturating_sub(1),
            (board.rules.via_diameter_default * sc).round() as i64,
            (board.rules.via_drill_default * sc).round() as i64,
        );
        groups.insert(key, board.rules.via_diameter_default);
    }

    let mut base_counts: BTreeMap<String, usize> = BTreeMap::new();
    for key in groups.keys() {
        *base_counts.entry(key.0.clone()).or_insert(0) += 1;
    }
    let mut ps_names: BTreeMap<(String, usize, usize, i64, i64), String> = BTreeMap::new();
    for key in groups.keys() {
        let (base, lo, hi, dia_i, drill_i) = key;
        let name = if exact_via {
            format!("{}_l{}_{}_d{}_h{}", base, lo, hi, dia_i, drill_i)
        } else if base_counts[base] == 1 {
            base.clone()
        } else {
            format!("{}_l{}_{}", base, lo, hi)
        };
        ps_names.insert(key.clone(), name);
    }

    lines.push("    (library_out ".to_string());
    for key in groups.keys() {
        let (_, lo, hi, _, _) = key;
        let ps_name = &ps_names[key];
        let dia_int = (groups[key] * sc).round() as i64;
        lines.push(format!("      (padstack {}", quote_atom(ps_name)));
        for lspec in &board.layers[*lo..=*hi] {
            lines.push("        (shape".to_string());
            lines.push(format!("          (circle {} {} 0 0)", lspec.name, dia_int));
            lines.push("        )".to_string());
        }
        lines.push("      )".to_string());
    }
    lines.push("    )".to_string());

    let mut by_net_tracks: BTreeMap<String, Vec<&TrackSeg>> = BTreeMap::new();
    let mut by_net_vias: BTreeMap<String, Vec<&ViaInst>> = BTreeMap::new();
    for seg in &tracks {
        if seg.net.is_empty() {
            continue;
        }
        by_net_tracks.entry(seg.net.clone()).or_default().push(seg);
    }
    for v in &vias {
        if v.net.is_empty() {
            continue;
        }
        by_net_vias.entry(v.net.clone()).or_default().push(v);
    }
    let all_nets: BTreeSet<String> = by_net_tracks
        .keys()
        .chain(by_net_vias.keys())
        .cloned()
        .collect();

    lines.push("    (network_out ".to_string());
    let mut emitted_wires = 0usize;
    let mut emitted_vias = 0usize;
    for net in &all_nets {
        lines.push(format!("      (net {}", quote_atom(net)));
        if let Some(segs) = by_net_tracks.get(net) {
            for seg in segs {
                let lname = match board.layers.get(seg.layer) {
                    Some(l) => &l.name,
                    None => continue,
                };
                let simp = simplify_polyline(&seg.pts, 1e-4);
                if simp.len() < 2 {
                    continue;
                }
                let w_int = (seg.width * sc).round() as i64;
                lines.push("        (wire".to_string());
                lines.push(format!("          (path {} {}", lname, w_int));
                for (x, y) in &simp {
                    lines.push(format!("            {} {}", (x * sc).round() as i64, (y * sc).round() as i64));
                }
                lines.push("          )".to_string());
                lines.push("        )".to_string());
                emitted_wires += 1;
            }
        }
        let mut seen_vias: BTreeSet<(String, i64, i64)> = BTreeSet::new();
        if let Some(vlist) = by_net_vias.get(net) {
            for v in vlist {
                let vx_i = (v.x * sc).round() as i64;
                let vy_i = (v.y * sc).round() as i64;
                let base = if v.padstack.is_empty() {
                    base_via.clone()
                } else {
                    v.padstack.clone()
                };
                let (lo, hi) = v.normalized_span(nl);
                let key = (
                    base,
                    lo,
                    hi,
                    (v.diameter * sc).round() as i64,
                    (v.drill * sc).round() as i64,
                );
                let ps = ps_names.get(&key).cloned().unwrap_or_else(|| base_via.clone());
                let vkey = (ps.clone(), vx_i, vy_i);
                if !seen_vias.insert(vkey) {
                    continue;
                }
                lines.push(format!("        (via {} {} {}", quote_atom(&ps), vx_i, vy_i));
                lines.push("        )".to_string());
                emitted_vias += 1;
            }
        }
        lines.push("      )".to_string());
    }
    lines.push("    )".to_string());
    lines.push("  )".to_string());
    lines.push(")".to_string());

    let text = lines.join("\n") + "\n";
    sexpr::write_file(out_path, &text)?;
    Ok(SesStats {
        nets: all_nets.len(),
        wires: emitted_wires,
        vias: emitted_vias,
        bytes: text.len(),
    })
}

fn parse_exact_padstack(name: &str) -> Option<(usize, usize, f64, f64)> {
    let idx = name.rfind("_l")?;
    let parts: Vec<&str> = name[idx + 2..].split('_').collect();
    if parts.len() != 4 {
        return None;
    }
    let lo: usize = parts[0].parse().ok()?;
    let hi: usize = parts[1].parse().ok()?;
    let dia_i: f64 = parts[2].strip_prefix('d')?.parse().ok()?;
    let drill_i: f64 = parts[3].strip_prefix('h')?.parse().ok()?;
    Some((lo.min(hi), lo.max(hi), dia_i, drill_i))
}

fn base_padstack(name: &str) -> String {
    let mut s = name.to_string();
    if let Some(idx) = s.rfind("_l") {
        let parts: Vec<&str> = s[idx + 2..].split('_').collect();
        if parts.len() == 2 && parts.iter().all(|p| p.parse::<usize>().is_ok()) {
            s.truncate(idx);
        } else if parts.len() == 4
            && parts[0].parse::<usize>().is_ok()
            && parts[1].parse::<usize>().is_ok()
            && parts[2].starts_with('d')
            && parts[3].starts_with('h')
        {
            s.truncate(idx);
        }
    }
    s
}

/// Parse a `.ses` file back into `RouteResult` and warnings.
pub fn load_ses(ses_path: &str, board: &Board) -> Result<(RouteResult, Vec<String>), String> {
    let text = sexpr::read_file(ses_path)?;
    let parsed = sexpr::parse(&text)?;
    let root = Node::List(parsed.as_list().to_vec());
    let routes = match root.child("routes") {
        Some(r) => r,
        None => return Err("SES missing (routes)".to_string()),
    };
    let mut unit = "mil".to_string();
    let mut res_div = 1000.0f64;
    if let Some(res_node) = routes.child("resolution") {
        let a = res_node.atom_strings();
        if a.len() >= 3 {
            unit = a[1].to_ascii_lowercase();
            res_div = sexpr::parse_f64(&a[2]).unwrap_or(1000.0);
        }
    }
    let unit_mul = unit_to_mil_factor(&unit);
    let scale = unit_mul / res_div;

    let layer_map: std::collections::HashMap<String, usize> = board
        .layers
        .iter()
        .map(|l| (l.name.clone(), l.index))
        .collect();
    let mut padstack_dias: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    let mut padstack_spans: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    if let Some(lib_out) = routes.child("library_out") {
        for ps in lib_out.children(Some("padstack")) {
            let ps_name = ps.atom_index(0).unwrap_or_default();
            let mut idxs = Vec::new();
            for shp in ps.children(Some("shape")) {
                if let Some(c) = shp.child("circle") {
                    let ca = c.atom_strings();
                    if ca.len() > 1 {
                        if let Some(d) = sexpr::parse_f64(&ca[1]) {
                            let e = padstack_dias.entry(ps_name.clone()).or_insert(0.0);
                            *e = e.max(d * scale);
                        }
                    }
                    if let Some(lname) = c.atom_index(0) {
                        if let Some(&li) = layer_map.get(&lname) {
                            idxs.push(li);
                        }
                    }
                }
            }
            if !idxs.is_empty() {
                let lo = *idxs.iter().min().unwrap();
                let hi = *idxs.iter().max().unwrap();
                padstack_spans.insert(ps_name, (lo, hi));
            }
        }
    }

    let mut res = RouteResult {
        board_name: board.name.clone(),
        tracks: Vec::new(),
        vias: Vec::new(),
    };
    let mut warnings = Vec::new();
    if let Some(net_out) = routes.child("network_out") {
        for net_node in net_out.children(Some("net")) {
            let net_name = net_node.atom_index(0).unwrap_or_default();
            for w in net_node.children(Some("wire")) {
                let pnode = w.child("path").or_else(|| w.child("polyline_path"));
                if let Some(pnode) = pnode {
                    let a = pnode.atom_strings();
                    if a.len() < 6 {
                        continue;
                    }
                    let lname = &a[0];
                    let li = match layer_map.get(lname) {
                        Some(&li) => li,
                        None => {
                            warnings.push(format!("Unknown layer '{}' on net '{}' (wire dropped)", lname, net_name));
                            continue;
                        }
                    };
                    let width = sexpr::parse_f64(&a[1]).unwrap_or(0.0) * scale;
                    let mut coords = Vec::new();
                    for s in &a[2..] {
                        if let Some(v) = sexpr::parse_f64(s) {
                            coords.push(v * scale);
                        }
                    }
                    let mut pts = Vec::new();
                    for k in (0..coords.len().saturating_sub(1)).step_by(2) {
                        pts.push((coords[k], coords[k + 1]));
                    }
                    if pts.len() >= 2 {
                        res.tracks.push(TrackSeg {
                            net: net_name.clone(),
                            layer: li,
                            pts,
                            width,
                            locked: false,
                            source_tag: "routed".to_string(),
                        });
                    }
                }
            }
            for v in net_node.children(Some("via")) {
                let a = v.atom_strings();
                if a.len() < 3 {
                    continue;
                }
                let ps_name = &a[0];
                let vx = sexpr::parse_f64(&a[1]).unwrap_or(0.0) * scale;
                let vy = sexpr::parse_f64(&a[2]).unwrap_or(0.0) * scale;
                let (dia, drill, lo, hi, base) = if let Some((lo, hi, dia_i, drill_i)) =
                    parse_exact_padstack(ps_name)
                {
                    (
                        dia_i * unit_mul / res_div,
                        drill_i * unit_mul / res_div,
                        lo,
                        hi,
                        base_padstack(ps_name),
                    )
                } else {
                    let dia = padstack_dias
                        .get(ps_name)
                        .copied()
                        .unwrap_or(board.rules.via_diameter_default);
                    let (lo, hi) = padstack_spans
                        .get(ps_name)
                        .copied()
                        .unwrap_or((0, board.num_layers().saturating_sub(1)));
                    (dia, board.rules.via_drill_default, lo, hi, base_padstack(ps_name))
                };
                res.vias.push(ViaInst {
                    net: net_name.clone(),
                    x: vx,
                    y: vy,
                    diameter: dia,
                    drill,
                    start_layer: lo,
                    end_layer: hi as i32,
                    padstack: base,
                    locked: false,
                    source_tag: "routed".to_string(),
                });
            }
        }
    }
    Ok((res, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{GlobalDesignRules, LayerSpec};

    fn sample_board() -> Board {
        let mut b = Board::new("T");
        b.layers = vec![
            LayerSpec { index: 0, name: "TopLayer".into(), easyeda_id: 1, kind: "signal".into(), copper_oz: 1.0, dielectric_mil: 4.5, er: 4.4 },
            LayerSpec { index: 1, name: "BottomLayer".into(), easyeda_id: 2, kind: "signal".into(), copper_oz: 1.0, dielectric_mil: 4.5, er: 4.4 },
        ];
        b.rules = GlobalDesignRules { via_padstack_default: "via0".into(), ..Default::default() };
        b
    }

    #[test]
    fn ses_roundtrip() {
        let b = sample_board();
        let r = RouteResult {
            board_name: "T".into(),
            tracks: vec![TrackSeg {
                net: "N1".into(), layer: 0, pts: vec![(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)],
                width: 10.0, locked: false, source_tag: "routed".into(),
            }],
            vias: vec![ViaInst {
                net: "N1".into(), x: 5.0, y: 6.0, diameter: 24.0, drill: 12.0,
                start_layer: 0, end_layer: 1, padstack: "via0".into(), locked: false,
                source_tag: "routed".into(),
            }],
        };
        let path = std::env::temp_dir().join("gpurouter_core_test.ses");
        let st = export_ses(path.to_str().unwrap(), &b, &r, false).unwrap();
        assert_eq!(st.wires, 1);
        assert_eq!(st.vias, 1);
        let (back, warns) = load_ses(path.to_str().unwrap(), &b).unwrap();
        assert!(warns.is_empty());
        assert_eq!(back.tracks.len(), 1);
        assert_eq!(back.vias.len(), 1);
        assert!((back.tracks[0].width - 10.0).abs() < 1e-6);
        assert!((back.vias[0].diameter - 24.0).abs() < 1e-6, "got {:?}", back.vias[0]);
        let _ = std::fs::remove_file(&path);
    }
}
