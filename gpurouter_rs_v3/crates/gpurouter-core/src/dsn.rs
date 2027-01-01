// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Specctra DSN loader -> canonical Board (mils), aligned to
// gpurouter_v24_unified/gpurouter/io/dsn_io.py::load_dsn.

use std::collections::HashMap;

use crate::ir::*;
use crate::sexpr::{self, Node};

/// Parsed shape record on one layer: (layer_index, kind, pts, half_width_in_mil, omitted_layer).
#[derive(Clone, Debug)]
struct ParsedShape {
    layer: usize,
    kind: &'static str,
    pts: Vec<(f64, f64)>,
    half_width: f64,
    omitted_layer: bool,
}

fn resolve_numeric_layer(raw: &str, all_layers: &[usize]) -> Option<usize> {
    let idx = sexpr::parse_f64(raw)?;
    if idx < 0.0 || idx.fract().abs() > 1e-6 || all_layers.is_empty() {
        return None;
    }
    let li = idx as usize;
    if li < all_layers.len() {
        Some(all_layers[li])
    } else {
        None
    }
}

fn parse_shape(
    node: &Node,
    layer_idx: &HashMap<String, usize>,
    all_layers: &[usize],
    scale: f64,
    out: &mut Vec<ParsedShape>,
) {
    let h = match node.head() {
        Some(s) => s,
        None => return,
    };
    let a = node.atom_strings();
    if a.is_empty() {
        return;
    }

    // Standard Specctra has an explicit layer token at a[0] ("signal", "pcb", or a named layer).
    // Some exporters omit the layer token or use a numeric layer index:
    //   - `(boundary (path 0 0 0 2177 0 2177 2531 0 2531 0 0))` -> omitted layer, aperture=a[0], coords=a[1..]
    //   - `(padstack pad100 (shape (circle 10 0 0)))`            -> omitted layer, dia=a[0], cx=a[1], cy=a[2]
    //   - `(path 0 10 x0 y0 x1 y1)`                             -> numeric layer=a[0], aperture=a[1], coords=a[2..]
    let (layers, idx_base, omitted_layer): (Vec<usize>, usize, bool) =
        if a[0] == "signal" || a[0] == "pcb" {
            (all_layers.to_vec(), 1, false)
        } else if let Some(&li) = layer_idx.get(&a[0]) {
            (vec![li], 1, false)
        } else if sexpr::parse_f64(&a[0]).is_some() {
            match h {
                "circle" => {
                    if a.len() == 4 {
                        if let Some(li) = resolve_numeric_layer(&a[0], all_layers) {
                            (vec![li], 1, false)
                        } else {
                            return;
                        }
                    } else if a.len() == 3 || a.len() == 1 {
                        let default_layer = all_layers.first().copied().unwrap_or(0);
                        (vec![default_layer], 0, true)
                    } else {
                        return;
                    }
                }
                "rect" => {
                    if a.len() >= 5 {
                        if let Some(li) = resolve_numeric_layer(&a[0], all_layers) {
                            (vec![li], 1, false)
                        } else {
                            return;
                        }
                    } else if a.len() == 4 {
                        (all_layers.to_vec(), 0, true)
                    } else {
                        return;
                    }
                }
                "polygon" | "path" | "polyline_path" => {
                    if a.len() >= 3 && a.len() % 2 == 1 {
                        // Omitted layer: a[0] is aperture width, a[1..] are (x, y) coordinate pairs.
                        (all_layers.to_vec(), 0, true)
                    } else if a.len() >= 4 && a.len() % 2 == 0 {
                        // Numeric layer index at a[0], aperture at a[1], coords at a[2..].
                        if let Some(li) = resolve_numeric_layer(&a[0], all_layers) {
                            (vec![li], 1, false)
                        } else {
                            return;
                        }
                    } else {
                        return;
                    }
                }
                _ => return,
            }
        } else {
            return;
        };

    macro_rules! f {
        ($i:expr) => {
            match sexpr::parse_f64(&a[$i]) {
                Some(v) => v * scale,
                None => return,
            }
        };
    }
    match h {
        "circle" => {
            if a.len() < idx_base + 1 {
                return;
            }
            let d = f!(idx_base);
            let (cx, cy) = if a.len() >= idx_base + 3 {
                (f!(idx_base + 1), f!(idx_base + 2))
            } else {
                (0.0, 0.0)
            };
            for li in layers {
                out.push(ParsedShape {
                    layer: li,
                    kind: "circle",
                    pts: vec![(cx, cy)],
                    half_width: d * 0.5,
                    omitted_layer,
                });
            }
        }
        "rect" => {
            if a.len() < idx_base + 4 {
                return;
            }
            let (x1, y1, x2, y2) = (
                f!(idx_base),
                f!(idx_base + 1),
                f!(idx_base + 2),
                f!(idx_base + 3),
            );
            let pts = vec![(x1, y1), (x2, y1), (x2, y2), (x1, y2)];
            for li in layers {
                out.push(ParsedShape {
                    layer: li,
                    kind: "poly",
                    pts: pts.clone(),
                    half_width: 0.0,
                    omitted_layer,
                });
            }
        }
        "polygon" | "path" | "polyline_path" => {
            if a.len() < idx_base + 2 {
                return;
            }
            let ap = f!(idx_base);
            let mut nums = Vec::with_capacity(a.len().saturating_sub(idx_base + 1));
            for s in &a[(idx_base + 1)..] {
                if let Some(v) = sexpr::parse_f64(s) {
                    nums.push(v * scale);
                }
            }
            let mut pts: Vec<(f64, f64)> = nums[..(nums.len() / 2) * 2]
                .chunks_exact(2)
                .map(|c| (c[0], c[1]))
                .collect();
            // Mirror dsn_io.py: drop duplicate consecutive vertices (keep[1:]).
            let mut keep = vec![true; pts.len()];
            for i in 1..pts.len() {
                keep[i] = (pts[i].0 - pts[i - 1].0).abs() > 1e-9
                    || (pts[i].1 - pts[i - 1].1).abs() > 1e-9;
            }
            let mut filtered = Vec::with_capacity(pts.len());
            for (i, p) in pts.drain(..).enumerate() {
                if keep[i] {
                    filtered.push(p);
                }
            }
            pts = filtered;
            let kind = if h == "polygon" { "poly" } else { "path" };
            for li in layers {
                out.push(ParsedShape {
                    layer: li,
                    kind,
                    pts: pts.clone(),
                    half_width: ap * 0.5,
                    omitted_layer,
                });
            }
        }
        _ => {}
    }
}

fn shape_to_ir(sh: &ParsedShape) -> Shape {
    match sh.kind {
        "circle" => {
            let (cx, cy) = sh.pts.first().copied().unwrap_or((0.0, 0.0));
            Shape::circle(cx, cy, sh.half_width * 2.0)
        }
        "poly" => Shape::polygon(sh.pts.clone()),
        _ => Shape::path(sh.pts.clone(), sh.half_width * 2.0),
    }
}

fn rotate_pts(pts: &[(f64, f64)], deg: f64) -> Vec<(f64, f64)> {
    if deg == 0.0 {
        return pts.to_vec();
    }
    let a = deg.to_radians();
    let (c, s) = (a.cos(), a.sin());
    pts.iter().map(|(x, y)| (x * c - y * s, x * s + y * c)).collect()
}

fn offset_pts(pts: &[(f64, f64)], dx: f64, dy: f64) -> Vec<(f64, f64)> {
    pts.iter().map(|(x, y)| (x + dx, y + dy)).collect()
}

fn flip_x(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    pts.iter().map(|(x, y)| (-x, *y)).collect()
}

/// Load a Specctra `.dsn` file into `Board` (all coordinates normalized to mil).
pub fn load_dsn(path: &str, keep_existing_wiring: bool) -> Result<Board, String> {
    let text = sexpr::read_file(path)?;
    // EasyEDA Pro DSN declares `(string_quote ")`, which Python's sexpr.tokenize
    // processes with a literal find('"'). Mirror that exact byte-level dialect.
    let root = if text.contains("(string_quote ") {
        sexpr::parse_with_quote(&text, Some('"'))?
    } else {
        sexpr::parse(&text)?
    };

    let at = root.atom_strings();
    let bname = at
        .first()
        .cloned()
        .unwrap_or_else(|| {
            std::path::Path::new(path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("board")
                .to_string()
        });

    let mut unit = "mil".to_string();
    let mut resolution = 1000;
    if let Some(res_node) = root.child("resolution") {
        let ra = res_node.atom_strings();
        if ra.len() >= 3 {
            unit = ra[1].clone();
            resolution = sexpr::parse_f64(&ra[2]).unwrap_or(1000.0) as i32;
        }
    }
    let scale = unit_to_mil_factor(&unit);

    let (mut host_cad, mut host_ver) = ("EasyEDA Pro".to_string(), "4.1.71".to_string());
    if let Some(parser_node) = root.child("parser") {
        if let Some(hc) = parser_node.child("host_cad") {
            if let Some(v) = hc.atom_index(0) {
                host_cad = v;
            }
        }
        if let Some(hv) = parser_node.child("host_version") {
            if let Some(v) = hv.atom_index(0) {
                host_ver = v;
            }
        }
    }

    let st = root.child("structure").ok_or("DSN missing (structure)")?;
    let mut raw_layers: Vec<(String, String)> = Vec::new();
    for ln in st.children(Some("layer")) {
        let lname = ln.atom_index(0).ok_or("layer without name")?;
        let lkind = ln
            .child("type")
            .and_then(|t| t.atom_index(0))
            .unwrap_or_else(|| "signal".to_string());
        raw_layers.push((lname, lkind));
    }
    let nl = raw_layers.len();
    let mut layers = Vec::with_capacity(nl);
    for (idx, (lname, lkind)) in raw_layers.iter().enumerate() {
        let eid = if idx == 0 {
            1
        } else if idx == nl - 1 {
            2
        } else {
            14 + idx as i32
        };
        layers.push(LayerSpec {
            index: idx,
            name: lname.clone(),
            easyeda_id: eid,
            kind: lkind.clone(),
            copper_oz: if idx == 0 || idx == nl - 1 { 1.0 } else { 0.5 },
            dielectric_mil: 4.5,
            er: 4.4,
        });
    }
    let layer_idx: HashMap<String, usize> = layers
        .iter()
        .map(|l| (l.name.clone(), l.index))
        .collect();
    let all_layers: Vec<usize> = (0..nl).collect();

    let mut outline: Option<Outline> = None;
    if let Some(bnd) = st.child("boundary") {
        for sh in bnd.children(None) {
            let mut parsed = Vec::new();
            parse_shape(sh, &layer_idx, &all_layers, scale, &mut parsed);
            if let Some(first) = parsed.first() {
                if first.pts.len() >= 3 {
                    outline = Some(Outline::from_points(first.pts.clone()));
                    break;
                }
            }
        }
    }

    let mut rules = GlobalDesignRules::default();
    let mut dsn_rules: Vec<String> = Vec::new();
    for r in st.children(Some("rule")) {
        for item in r.children(None) {
            let h = item.head().unwrap_or("");
            if h == "clear" {
                if let Some(val) = item.atom_f64(0) {
                    let val = val * scale;
                    dsn_rules.push(format!("{}:{}", h, val));
                    if item.atom_strings().len() == 1 {
                        rules.clearance_pad_track = val;
                        rules.clearance_track_track = val;
                        rules.clearance_via_track = val;
                        rules.clearance_via_via = val;
                        if val < 3.5 {
                            rules.clearance_hole_track = rules.clearance_hole_track.min(val);
                        }
                    }
                }
            } else if h == "clearance" {
                if let Some(val) = item.atom_f64(0) {
                    dsn_rules.push(format!("{}:{}", h, val * scale));
                }
            } else if h == "width" {
                if let Some(wval) = item.atom_f64(0) {
                    let wval = wval * scale;
                    dsn_rules.push(format!("width:{}", wval));
                    rules.track_width_default = wval;
                    if wval < 3.5 {
                        rules.track_width_min = rules.track_width_min.min(wval);
                    }
                }
            }
        }
    }

    if let Some(vnode) = st.child("via") {
        if let Some(v) = vnode.atom_index(0) {
            rules.via_padstack_default = v;
        }
    }
    let via_names: Vec<String> = st
        .child("via")
        .map(|v| v.atom_strings())
        .unwrap_or_default();

    let mut keepouts: Vec<Keepout> = Vec::new();
    for (kname, kkind) in [("keepout", "all"), ("via_keepout", "via"), ("wire_keepout", "wire")] {
        for ko in st.children(Some(kname)) {
            for sh in ko.children(None) {
                let mut parsed = Vec::new();
                parse_shape(sh, &layer_idx, &all_layers, scale, &mut parsed);
                for p in parsed {
                    keepouts.push(Keepout {
                        layers: vec![p.layer],
                        shape: shape_to_ir(&p),
                        net: String::new(),
                        kind: kkind.to_string(),
                        clearance_override: None,
                    });
                }
            }
        }
    }

    let lib = root.child("library");
    let mut padstacks: HashMap<String, Vec<ParsedShape>> = HashMap::new();
    let mut images: HashMap<String, Vec<(String, String, f64, f64, f64)>> = HashMap::new();
    if let Some(lib) = lib {
        for ps in lib.children(Some("padstack")) {
            let ps_name = match ps.atom_index(0) {
                Some(n) => n,
                None => continue,
            };
            let mut shapes = Vec::new();
            for shp in ps.children(Some("shape")) {
                for sub in shp.children(None) {
                    parse_shape(sub, &layer_idx, &all_layers, scale, &mut shapes);
                }
            }
            padstacks.insert(ps_name, shapes);
        }
        for im in lib.children(Some("image")) {
            let im_name = match im.atom_index(0) {
                Some(n) => n,
                None => continue,
            };
            let mut pins = Vec::new();
            for p in im.children(Some("pin")) {
                let a = p.atom_strings();
                if a.len() < 4 {
                    continue;
                }
                let rot = p
                    .child("rotate")
                    .and_then(|rn| rn.atom_f64(0))
                    .unwrap_or(0.0);
                let (px, py) = match (sexpr::parse_f64(&a[2]), sexpr::parse_f64(&a[3])) {
                    (Some(x), Some(y)) => (x * scale, y * scale),
                    _ => continue,
                };
                pins.push((a[0].clone(), a[1].clone(), px, py, rot));
            }
            images.insert(im_name, pins);
        }
    }

    let mut board = Board::new(&bname);
    board.source_path = std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string());
    board.source_format = "dsn".to_string();
    board.host_cad = host_cad;
    board.host_version = host_ver;
    board.resolution = resolution;
    board.outline = outline.unwrap_or_else(|| Outline::from_points(Vec::new()));
    board.layers = layers;
    board.rules = rules;
    board.keepouts = keepouts;
    board.dsn_rules = dsn_rules;
    board.via_names = via_names;

    if let Some(vshapes) = padstacks.get(&board.rules.via_padstack_default) {
        let circs: Vec<f64> = vshapes
            .iter()
            .filter(|p| p.kind == "circle")
            .map(|p| p.half_width * 2.0)
            .collect();
        if let Some(max_d) = circs.into_iter().fold(None::<f64>, |a, b| Some(a.map_or(b, |x| x.max(b)))) {
            board.rules.via_diameter_default = max_d;
            board.rules.via_drill_default = max_d * 0.5;
        }
    }

    let mut pad_by_ref: HashMap<String, usize> = HashMap::new();
    let mut pad_from_omitted_circle: Vec<bool> = Vec::new();
    let mut placement_meta: Vec<(String, f64, f64, String, f64)> = Vec::new();
    if let Some(pl) = root.child("placement") {
        for comp in pl.children(Some("component")) {
            let img_name = comp.atom_index(0).unwrap_or_default();
            let pins = images.get(&img_name).cloned().unwrap_or_default();
            for place in comp.children(Some("place")) {
                let a = place.atom_strings();
                if a.len() < 3 {
                    continue;
                }
                let cname = a[0].clone();
                let (cx, cy) = match (sexpr::parse_f64(&a[1]), sexpr::parse_f64(&a[2])) {
                    (Some(x), Some(y)) => (x * scale, y * scale),
                    _ => continue,
                };
                let side = a.get(3).cloned().unwrap_or_else(|| "front".to_string());
                let crot = a.get(4).and_then(|s| sexpr::parse_f64(s)).unwrap_or(0.0);
                placement_meta.push((cname.clone(), cx, cy, side.clone(), crot));

                for (ps_name, pin_id, px, py, prot) in &pins {
                    let local = vec![(*px, *py)];
                    let local = if side == "back" {
                        flip_x(&local)
                    } else {
                        local
                    };
                    let cpos = rotate_pts(&local, crot)[0];
                    let cpos = (cpos.0 + cx, cpos.1 + cy);
                    let mut p_layers: Vec<usize> = Vec::new();
                    let mut geoms: Vec<Shape> = Vec::new();
                    let mut all_omitted_circle = true;
                    if let Some(shapes) = padstacks.get(ps_name) {
                        if shapes.is_empty() {
                            all_omitted_circle = false;
                        }
                        for psh in shapes {
                            if !(psh.omitted_layer && psh.kind == "circle") {
                                all_omitted_circle = false;
                            }
                            let mut q = rotate_pts(&psh.pts, *prot);
                            q = offset_pts(&q, *px, *py);
                            let mut li = psh.layer;
                            if side == "back" {
                                q = flip_x(&q);
                                li = nl.saturating_sub(1).saturating_sub(li);
                            }
                            q = rotate_pts(&q, crot);
                            q = offset_pts(&q, cx, cy);
                            p_layers.push(li);
                            let sh = match psh.kind {
                                "circle" => {
                                    let (qx, qy) = q.first().copied().unwrap_or((0.0, 0.0));
                                    Shape::circle(qx, qy, psh.half_width * 2.0)
                                }
                                "poly" => Shape::polygon(q),
                                _ => Shape::path(q, psh.half_width * 2.0),
                            };
                            geoms.push(sh);
                        }
                    } else {
                        all_omitted_circle = false;
                    }
                    let mut uniq_layers: Vec<usize> = p_layers;
                    uniq_layers.sort_unstable();
                    uniq_layers.dedup();
                    if uniq_layers.is_empty() {
                        uniq_layers.push(0);
                    }
                    let u_geom = if geoms.is_empty() {
                        Shape::circle(cpos.0, cpos.1, 10.0)
                    } else if geoms.len() == 1 && matches!(geoms[0], Shape::Circle { .. }) {
                        geoms.into_iter().next().unwrap()
                    } else {
                        let mut bb = geoms[0].bbox();
                        for g in &geoms[1..] {
                            bb = bb.union(g.bbox());
                        }
                        Shape::rect(bb.x0, bb.y0, bb.x1, bb.y1)
                    };
                    let drill = if uniq_layers.len() > 1 {
                        let bb = u_geom.bbox();
                        (bb.width().min(bb.height()) * 0.5).max(0.0)
                    } else {
                        0.0
                    };
                    let pid = board.pads.len();
                    let ref_name = format!("{}-{}", cname, pin_id);
                    board.pads.push(Pad {
                        pad_id: pid,
                        ref_name: ref_name.clone(),
                        component: cname.clone(),
                        pin_number: pin_id.clone(),
                        net: String::new(),
                        x: cpos.0,
                        y: cpos.1,
                        layers: uniq_layers,
                        shape: u_geom,
                        drill_diameter: drill,
                        rotation_deg: crot + *prot,
                        padstack_name: ps_name.clone(),
                    });
                    pad_from_omitted_circle.push(all_omitted_circle);
                    pad_by_ref.insert(ref_name, pid);
                }
            }
        }
    }

    // Guard synthetic omitted-layer circular padstacks (e.g. legacy DSN exporters that emit
    // `(circle <long_dim> 0 0)` without layer token for rectangular connector/mounting pins).
    // When any omitted-layer circle pad overlaps a neighboring pad, the file is a legacy
    // omitted-layer export whose diameters were approximated from bounding extents; align
    // oversized omitted-layer pads with Python `dsn_io.py`'s 10-mil fallback so fake 70-142 mil
    // circles never choke adjacent connectors while preserving exact diameters on clean files.
    if pad_from_omitted_circle.iter().any(|&v| v) {
        let clr = board.rules.clearance_pad_track;
        let coords: Vec<(f64, f64, f64)> = board
            .pads
            .iter()
            .map(|p| {
                let r = match p.shape {
                    Shape::Circle { radius, .. } => radius,
                    _ => p.shape.bbox().width().max(p.shape.bbox().height()) * 0.5,
                };
                (p.x, p.y, r)
            })
            .collect();
        let mut any_legacy_overlap = false;
        for i in 0..board.pads.len() {
            if !pad_from_omitted_circle[i] {
                continue;
            }
            let (xi, yi, ri) = coords[i];
            for j in (i + 1)..board.pads.len() {
                let (xj, yj, rj) = coords[j];
                let d = (xi - xj).hypot(yi - yj);
                if d >= 1e-6 && ri + rj + clr > d {
                    any_legacy_overlap = true;
                    break;
                }
            }
            if any_legacy_overlap {
                break;
            }
        }
        if any_legacy_overlap {
            for i in 0..board.pads.len() {
                if !pad_from_omitted_circle[i] {
                    continue;
                }
                let (xi, yi, ri) = coords[i];
                if ri * 2.0 > 10.0 + 1e-6 {
                    board.pads[i].shape = Shape::circle(xi, yi, 10.0);
                }
            }
        }
    }

    if let Some(netw) = root.child("network") {
        for net in netw.children(Some("net")) {
            let nname = match net.atom_index(0) {
                Some(n) => n,
                None => continue,
            };
            if let Some(pins_node) = net.child("pins") {
                for ref_name in pins_node.atom_strings() {
                    if let Some(&pid) = pad_by_ref.get(&ref_name) {
                        board.pads[pid].net = nname.clone();
                        board.nets.entry(nname.clone()).or_default().push(pid);
                    }
                }
            }
        }
    }
    board.placement_meta = placement_meta;

    if keep_existing_wiring {
        let def_via_dia = board.rules.via_diameter_default;
        let def_via_drill = board.rules.via_drill_default;
        if let Some(wiring) = root.child("wiring") {
            for w in wiring.children(Some("wire")) {
                let nname = w
                    .child("net")
                    .and_then(|n| n.atom_index(0))
                    .unwrap_or_default();
                let locked = w
                    .child("type")
                    .and_then(|t| t.atom_index(0))
                    .map(|t| t == "protect" || t == "fix")
                    .unwrap_or(false);
                for sh in w.children(None) {
                    if matches!(sh.head(), Some("path") | Some("polyline_path")) {
                        let mut parsed = Vec::new();
                        parse_shape(sh, &layer_idx, &all_layers, scale, &mut parsed);
                        for p in parsed {
                            if p.pts.len() >= 2 {
                                board.fixed_tracks.push(TrackSeg {
                                    net: nname.clone(),
                                    layer: p.layer,
                                    pts: p.pts,
                                    width: p.half_width * 2.0,
                                    locked,
                                    source_tag: "fixed".to_string(),
                                });
                            }
                        }
                    }
                }
            }
            for v in wiring.children(Some("via")) {
                let a = v.atom_strings();
                if a.len() < 3 {
                    continue;
                }
                let (vx, vy) = match (sexpr::parse_f64(&a[1]), sexpr::parse_f64(&a[2])) {
                    (Some(x), Some(y)) => (x * scale, y * scale),
                    _ => continue,
                };
                let nname = v
                    .child("net")
                    .and_then(|n| n.atom_index(0))
                    .unwrap_or_default();
                let locked = v
                    .child("type")
                    .and_then(|t| t.atom_index(0))
                    .map(|t| t == "protect" || t == "fix")
                    .unwrap_or(false);
                board.fixed_vias.push(ViaInst {
                    net: nname,
                    x: vx,
                    y: vy,
                    diameter: def_via_dia,
                    drill: def_via_drill,
                    start_layer: 0,
                    end_layer: (nl as i32) - 1,
                    padstack: a[0].clone(),
                    locked,
                    source_tag: "fixed".to_string(),
                });
            }
        }
    }

    if board.outline.pts.is_empty() {
        if !board.pads.is_empty() {
            let mut x0 = f64::INFINITY;
            let mut y0 = f64::INFINITY;
            let mut x1 = f64::NEG_INFINITY;
            let mut y1 = f64::NEG_INFINITY;
            for p in &board.pads {
                x0 = x0.min(p.x);
                y0 = y0.min(p.y);
                x1 = x1.max(p.x);
                y1 = y1.max(p.y);
            }
            board.outline = Outline::from_rect(x0 - 100.0, y0 - 100.0, x1 + 100.0, y1 + 100.0);
        } else {
            board.outline = Outline::from_rect(0.0, 0.0, 1000.0, 1000.0);
        }
    }

    Ok(board)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_minimal_dsn() {
        let dsn = r#"(PCB "T"
  (parser (host_cad "EasyEDA Pro") (host_version "4.1.71"))
  (resolution mil 1000)
  (structure
    (layer TopLayer (type signal))
    (layer BottomLayer (type signal))
    (boundary (rect pcb 0 0 1000 1000))
    (rule (clear 6.03))
    (rule (width 10.05))
    (via via0)
  )
  (library
    (padstack via0 (shape (circle TopLayer 24 0 0)))
    (padstack p1 (shape (circle TopLayer 20 0 0)))
    (image u1 (pin p1 1 0 0))
  )
  (placement (component u1 (place u1 100 100 front 0)))
  (network (net N1 (pins u1-1)))
  (wiring (wire (path TopLayer 10 100 100 200 200) (net N1) (type protect)))
)
"#;
        let path = std::env::temp_dir().join("gpurouter_core_minimal.dsn");
        std::fs::write(&path, dsn).unwrap();
        let b = load_dsn(path.to_str().unwrap(), true).unwrap();
        assert_eq!(b.name, "T");
        assert_eq!(b.num_layers(), 2);
        assert_eq!(b.pads.len(), 1);
        assert_eq!(b.rules.clearance_track_track, 6.03);
        assert_eq!(b.rules.via_diameter_default, 24.0);
        assert_eq!(b.rules.via_drill_default, 12.0);
        assert_eq!(b.fixed_tracks.len(), 1);
        assert!(b.fixed_tracks[0].locked);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_omitted_and_numeric_layer_boundary_and_padstack() {
        let dsn = r#"(pcb M1_omitted
  (resolution mil 1000)
  (structure
    (layer TopLayer (type signal))
    (layer Inner1 (type plane))
    (layer Inner2 (type plane))
    (layer BottomLayer (type signal))
    (boundary (path 0 0 0 2177 0 2177 2531 0 2531 0 0))
    (rule (clear 4) (width 10))
    (via via0)
  )
  (library
    (padstack pad100 (shape (circle 10 0 0)))
    (padstack pad24_num (shape (circle 3 24 0 0)))
    (padstack via0 (shape (circle 24 0 0)))
    (image IMG_0
      (pin pad100 1 200 300)
      (pin pad24_num 2 400 300)
    )
  )
  (placement (component IMG_0 (place U1 0 0 front 0)))
  (network (net N1 (pins U1-1 U1-2)))
)
"#;
        let path = std::env::temp_dir().join("gpurouter_core_omitted_layer.dsn");
        std::fs::write(&path, dsn).unwrap();
        let b = load_dsn(path.to_str().unwrap(), false).unwrap();
        let bb = b.bounds();
        assert!((bb.width() - 2177.0).abs() < 1e-3, "got width {}", bb.width());
        assert!((bb.height() - 2531.0).abs() < 1e-3, "got height {}", bb.height());
        assert_eq!(b.rules.via_diameter_default, 24.0);
        assert_eq!(b.rules.via_drill_default, 12.0);
        assert_eq!(b.pads.len(), 2);
        assert_eq!(b.pads[0].layers, vec![0]);
        assert!((b.pads[0].shape.bbox().width() - 10.0).abs() < 1e-3);
        assert_eq!(b.pads[1].layers, vec![3]);
        assert!((b.pads[1].shape.bbox().width() - 24.0).abs() < 1e-3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_missing_boundary_falls_back_to_pad_bbox() {
        let dsn = r#"(pcb NoBnd
  (resolution mil 1000)
  (structure
    (layer TopLayer (type signal))
    (layer BottomLayer (type signal))
  )
  (library
    (padstack p1 (shape (circle TopLayer 20 0 0)))
    (image u1 (pin p1 1 200 300) (pin p1 2 2100 2400))
  )
  (placement (component u1 (place u1 0 0 front 0)))
  (network (net N1 (pins u1-1 u1-2)))
)
"#;
        let path = std::env::temp_dir().join("gpurouter_core_no_boundary.dsn");
        std::fs::write(&path, dsn).unwrap();
        let b = load_dsn(path.to_str().unwrap(), false).unwrap();
        let bb = b.bounds();
        assert!((bb.x0 - 100.0).abs() < 1e-3);
        assert!((bb.y0 - 200.0).abs() < 1e-3);
        assert!((bb.x1 - 2200.0).abs() < 1e-3);
        assert!((bb.y1 - 2500.0).abs() < 1e-3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_real_m1_board_dsn_if_present() {
        let p = r"PUBLIC_FIXTURE_PATHbenchmarks\out\humanlike_20261217\M1_board.dsn";
        if !std::path::Path::new(p).is_file() {
            return;
        }
        let b = load_dsn(p, false).unwrap();
        let bb = b.bounds();
        assert!((bb.width() - 2177.0).abs() < 5.0, "M1_board.dsn width={}", bb.width());
        assert!((bb.height() - 2531.0).abs() < 5.0, "M1_board.dsn height={}", bb.height());
        assert_eq!(b.num_layers(), 4);
        assert_eq!(b.pads.len(), 365);
        assert_eq!(b.nets.len(), 84);
    }
}
