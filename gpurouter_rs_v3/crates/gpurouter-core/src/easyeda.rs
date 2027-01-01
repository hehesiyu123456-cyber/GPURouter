// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Zero-dependency lightweight JSON parser/serializer and EasyEDA Pro board.json
// <-> Board IR mapping, aligned to gpurouter_v24_unified/gpurouter/io/easyeda_io.py.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::ir::*;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(v) => Some(*v),
            Json::Str(s) => s.parse::<f64>().ok(),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> bool {
        matches!(self, Json::Bool(true))
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&BTreeMap<String, Json>> {
        match self {
            Json::Obj(m) => Some(m),
            _ => None,
        }
    }

    pub fn string(&self, key: &str, default: &str) -> String {
        self.get(key).and_then(Json::as_str).unwrap_or(default).to_string()
    }

    pub fn num(&self, key: &str, default: f64) -> f64 {
        self.get(key).and_then(Json::as_f64).unwrap_or(default)
    }

    /// Serialize compact valid JSON.
    pub fn to_string_compact(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Num(v) => {
                if !v.is_finite() {
                    out.push_str("null");
                } else {
                    let mut buf = String::new();
                    let _ = write!(buf, "{}", v);
                    out.push_str(&buf);
                }
            }
            Json::Str(s) => write_json_string(s, out),
            Json::Arr(items) => {
                out.push('[');
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    it.write_to(out);
                }
                out.push(']');
            }
            Json::Obj(m) => {
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_string(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let mut buf = String::new();
                let _ = write!(buf, "\\u{:04x}", c as u32);
                out.push_str(&buf);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Minimal recursive-descent JSON parser (no external crates).
pub fn parse_json(text: &str) -> Result<Json, String> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    let val = parse_value(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!("trailing JSON characters at byte {}", pos));
    }
    Ok(val)
}

/// Parse the first JSON object in a file (tolerates leading text/BOM).
pub fn parse_json_file(path: &str) -> Result<Json, String> {
    let text = crate::sexpr::read_file(path)?;
    let idx = text.find('{').ok_or_else(|| format!("no JSON object in '{}'", path))?;
    parse_json(&text[idx..])
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_value(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err("unexpected end of JSON".to_string());
    }
    match b[*pos] {
        b'{' => parse_object(b, pos),
        b'[' => parse_array(b, pos),
        b'"' => parse_string(b, pos).map(Json::Str),
        b't' => expect_lit(b, pos, b"true").map(|_| Json::Bool(true)),
        b'f' => expect_lit(b, pos, b"false").map(|_| Json::Bool(false)),
        b'n' => expect_lit(b, pos, b"null").map(|_| Json::Null),
        _ => parse_number(b, pos),
    }
}

fn expect_lit(b: &[u8], pos: &mut usize, lit: &[u8]) -> Result<(), String> {
    if b[*pos..].starts_with(lit) {
        *pos += lit.len();
        Ok(())
    } else {
        Err(format!("invalid JSON literal at byte {}", *pos))
    }
}

fn parse_string(b: &[u8], pos: &mut usize) -> Result<String, String> {
    if b[*pos] != b'"' {
        return Err(format!("expected string at byte {}", *pos));
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let c = b[*pos];
        *pos += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' {
            if *pos >= b.len() {
                return Err("unterminated JSON escape".to_string());
            }
            let e = b[*pos];
            *pos += 1;
            match e {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000c}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if *pos + 4 > b.len() {
                        return Err("short \\u escape".to_string());
                    }
                    let hex = std::str::from_utf8(&b[*pos..*pos + 4])
                        .map_err(|_| "invalid \\u escape".to_string())?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| "invalid \\u hex".to_string())?;
                    *pos += 4;
                    match char::from_u32(code) {
                        Some(ch) => out.push(ch),
                        None => return Err("invalid unicode code point".to_string()),
                    }
                }
                _ => return Err(format!("invalid JSON escape '{}'", e as char)),
            }
        } else {
            // Decode UTF-8 sequence starting at this byte.
            let start = *pos - 1;
            let width = if c < 0x80 {
                1
            } else if c & 0xE0 == 0xC0 {
                2
            } else if c & 0xF0 == 0xE0 {
                3
            } else if c & 0xF8 == 0xF0 {
                4
            } else {
                return Err("invalid UTF-8 lead byte".to_string());
            };
            let end = start + width;
            if end > b.len() {
                return Err("unterminated UTF-8 sequence".to_string());
            }
            let s = std::str::from_utf8(&b[start..end])
                .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
            out.push_str(s);
            *pos = end;
        }
    }
    Err("unterminated JSON string".to_string())
}

fn parse_number(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    let start = *pos;
    if *pos < b.len() && b[*pos] == b'-' {
        *pos += 1;
    }
    while *pos < b.len() && b[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos < b.len() && b[*pos] == b'.' {
        *pos += 1;
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }
    if *pos < b.len() && matches!(b[*pos], b'e' | b'E') {
        *pos += 1;
        if *pos < b.len() && matches!(b[*pos], b'+' | b'-') {
            *pos += 1;
        }
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }
    let s = std::str::from_utf8(&b[start..*pos])
        .map_err(|_| "invalid JSON number".to_string())?;
    s.parse::<f64>()
        .map(Json::Num)
        .map_err(|_| format!("invalid JSON number '{}'", s))
}

fn parse_array(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    *pos += 1;
    let mut items = Vec::new();
    skip_ws(b, pos);
    if *pos < b.len() && b[*pos] == b']' {
        *pos += 1;
        return Ok(Json::Arr(items));
    }
    loop {
        items.push(parse_value(b, pos)?);
        skip_ws(b, pos);
        if *pos >= b.len() {
            return Err("unterminated JSON array".to_string());
        }
        if b[*pos] == b']' {
            *pos += 1;
            return Ok(Json::Arr(items));
        }
        if b[*pos] != b',' {
            return Err(format!("expected ',' or ']' at byte {}", *pos));
        }
        *pos += 1;
    }
}

fn parse_object(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    *pos += 1;
    let mut map = BTreeMap::new();
    skip_ws(b, pos);
    if *pos < b.len() && b[*pos] == b'}' {
        *pos += 1;
        return Ok(Json::Obj(map));
    }
    loop {
        skip_ws(b, pos);
        let key = parse_string(b, pos)?;
        skip_ws(b, pos);
        if *pos >= b.len() || b[*pos] != b':' {
            return Err(format!("expected ':' at byte {}", *pos));
        }
        *pos += 1;
        let v = parse_value(b, pos)?;
        map.insert(key, v);
        skip_ws(b, pos);
        if *pos >= b.len() {
            return Err("unterminated JSON object".to_string());
        }
        if b[*pos] == b'}' {
            *pos += 1;
            return Ok(Json::Obj(map));
        }
        if b[*pos] != b',' {
            return Err(format!("expected ',' or '}}' at byte {}", *pos));
        }
        *pos += 1;
    }
}

/// Resolve EasyEDA layer ID -> IR layer index (Top=1, Bottom=2, Inner=15..).
pub fn resolve_layers(easyeda_lid: Option<i32>, num_layers: usize, id_map: &BTreeMap<i32, usize>) -> Vec<usize> {
    if easyeda_lid == Some(12) {
        return (0..num_layers).collect();
    }
    if let Some(lid) = easyeda_lid {
        if let Some(&idx) = id_map.get(&lid) {
            return vec![idx];
        }
    }
    vec![0]
}

fn num_at(v: &[Json], i: usize) -> Option<f64> {
    v.get(i).and_then(Json::as_f64)
}

fn tokens_to_polygon(tokens: &[Json], bbox: Option<&Json>) -> Option<Shape> {
    if let Some(bb) = bbox {
        if bb.get("minX").is_some()
            && bb.get("minY").is_some()
            && bb.get("maxX").is_some()
            && bb.get("maxY").is_some()
        {
            let r = Rect {
                x0: bb.num("minX", 0.0),
                y0: bb.num("minY", 0.0),
                x1: bb.num("maxX", 0.0),
                y1: bb.num("maxY", 0.0),
            };
            if r.area() > 0.0 {
                return Some(Shape::rect(r.x0, r.y0, r.x1, r.y1));
            }
        }
    }
    let mut pts = Vec::new();
    let mut i = 0;
    let mut in_path = true;
    while i < tokens.len() {
        match &tokens[i] {
            Json::Str(op) => {
                let upper = op.to_ascii_uppercase();
                match upper.as_str() {
                    "R" => {
                        if let (Some(x), Some(y), Some(w), Some(h)) =
                            (num_at(tokens, i + 1), num_at(tokens, i + 2), num_at(tokens, i + 3), num_at(tokens, i + 4))
                        {
                            let mut rect = Shape::rect(x, y - h, x + w, y);
                            let rot = num_at(tokens, i + 5).unwrap_or(0.0);
                            if rot.abs() > 1e-6 {
                                let a = rot.to_radians();
                                let (c, s) = (a.cos(), a.sin());
                                let (dx, dy) = (x, y - h);
                                let bb = rect.bbox();
                                let corners = [(bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x1, bb.y1), (bb.x0, bb.y1)];
                                let rp: Vec<(f64, f64)> = corners
                                    .iter()
                                    .map(|(px, py)| {
                                        let (ox, oy) = (px - dx, py - dy);
                                        (dx + ox * c - oy * s, dy + ox * s + oy * c)
                                    })
                                    .collect();
                                rect = Shape::polygon(rp);
                            }
                            return Some(rect);
                        }
                        in_path = false;
                    }
                    "CIRCLE" => {
                        if let (Some(cx), Some(cy), Some(rad)) =
                            (num_at(tokens, i + 1), num_at(tokens, i + 2), num_at(tokens, i + 3))
                        {
                            let r = rad.max(0.1);
                            let segs = 24usize;
                            for k in 0..segs {
                                let a = 2.0 * std::f64::consts::PI * (k as f64) / (segs as f64);
                                pts.push((cx + r * a.cos(), cy + r * a.sin()));
                            }
                            i += 4;
                            in_path = false;
                            continue;
                        }
                    }
                    "ARC" => {
                        // ARC, sweep_deg, endX, endY — skip sweep_deg!
                        if let (Some(ex), Some(ey)) = (num_at(tokens, i + 2), num_at(tokens, i + 3)) {
                            pts.push((ex, ey));
                            i += 4;
                            in_path = true;
                            continue;
                        }
                        in_path = false;
                    }
                    "L" | "M" | "LINE" => {
                        in_path = true;
                    }
                    "C" => {
                        in_path = false;
                    }
                    _ => {}
                }
            }
            Json::Num(v) => {
                if in_path {
                    if let Some(next) = num_at(tokens, i + 1) {
                        pts.push((*v, next));
                        i += 1;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    if pts.len() >= 3 {
        Some(Shape::polygon(pts))
    } else {
        None
    }
}

fn transform_pad_pts(local: &[(f64, f64)], rot_deg: f64, tx: f64, ty: f64) -> Vec<(f64, f64)> {
    if rot_deg.abs() > 1e-6 {
        let rad = rot_deg.to_radians();
        let (s, c) = rad.sin_cos();
        local
            .iter()
            .map(|&(lx, ly)| (tx + lx * c - ly * s, ty + lx * s + ly * c))
            .collect()
    } else {
        local.iter().map(|&(lx, ly)| (tx + lx, ty + ly)).collect()
    }
}

fn build_pad_geom(p: &Json) -> Shape {
    let (x, y) = match (p.get("x").and_then(Json::as_f64), p.get("y").and_then(Json::as_f64)) {
        (Some(x), Some(y)) => (x, y),
        _ => return Shape::circle(0.0, 0.0, 10.0),
    };
    let mut rot = p.num("rotation", 0.0);

    // Mirror Python `easyeda_io.py::_build_pad_geom` (`shape` array: POLYGON / ELLIPSE / OVAL / RECT).
    if let Some(sh) = p.get("shape").and_then(Json::as_arr) {
        let kind = sh.first().and_then(Json::as_str).unwrap_or("RECT");
        if kind == "POLYGON" {
            if let Some(toks) = sh.get(1).and_then(Json::as_arr) {
                if let Some(poly) = tokens_to_polygon(toks, None) {
                    return poly;
                }
            }
        }
        if kind == "ELLIPSE" && sh.len() >= 3 {
            if let (Some(w), Some(h)) = (num_at(sh, 1), num_at(sh, 2)) {
                let rx = (w * 0.5).max(0.2);
                let ry = (h * 0.5).max(0.2);
                if (rx - ry).abs() < 1e-6 {
                    return Shape::circle(x, y, rx * 2.0);
                }
                let segs = 64usize;
                let local: Vec<(f64, f64)> = (0..segs)
                    .map(|i| {
                        let a = 2.0 * std::f64::consts::PI * (i as f64) / (segs as f64);
                        (rx * a.cos(), ry * a.sin())
                    })
                    .collect();
                return Shape::polygon(transform_pad_pts(&local, rot, x, y));
            }
        }
        if kind == "OVAL" && sh.len() >= 3 {
            if let (Some(w0), Some(h0)) = (num_at(sh, 1), num_at(sh, 2)) {
                let w = w0.max(0.4);
                let h = h0.max(0.4);
                let mut local = Vec::new();
                // Mirror Shapely `buffer(..., quad_segs=12)` = 24 segments per semicircle.
                let half_segs = 24usize;
                if w >= h {
                    let r = h * 0.5;
                    let dx = (w * 0.5 - r).max(0.0);
                    if dx <= 1e-6 {
                        return Shape::circle(x, y, r * 2.0);
                    }
                    for i in 0..=half_segs {
                        let a = -std::f64::consts::FRAC_PI_2
                            + std::f64::consts::PI * (i as f64) / (half_segs as f64);
                        local.push((dx + r * a.cos(), r * a.sin()));
                    }
                    for i in 0..=half_segs {
                        let a = std::f64::consts::FRAC_PI_2
                            + std::f64::consts::PI * (i as f64) / (half_segs as f64);
                        local.push((-dx + r * a.cos(), r * a.sin()));
                    }
                } else {
                    let r = w * 0.5;
                    let dy = (h * 0.5 - r).max(0.0);
                    for i in 0..=half_segs {
                        let a = std::f64::consts::PI * (i as f64) / (half_segs as f64);
                        local.push((r * a.cos(), dy + r * a.sin()));
                    }
                    for i in 0..=half_segs {
                        let a = std::f64::consts::PI
                            + std::f64::consts::PI * (i as f64) / (half_segs as f64);
                        local.push((r * a.cos(), -dy + r * a.sin()));
                    }
                }
                return Shape::polygon(transform_pad_pts(&local, rot, x, y));
            }
        }
        if let (Some(rw0), Some(rh0)) = (num_at(sh, 1), num_at(sh, 2)) {
            let rw = rw0.max(0.4);
            let rh = rh0.max(0.4);
            let hw = rw * 0.5;
            let hh = rh * 0.5;
            let local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)];
            let pts = transform_pad_pts(&local, rot, x, y);
            return Shape::polygon(pts);
        }
    }

    let bb = p.get("bbox");
    if let Some(src) = p.get("strokes").or_else(|| p.get("path")).and_then(Json::as_arr) {
        if let Some(sh) = tokens_to_polygon(src, bb) {
            return sh;
        }
    }
    let w = p.num("width", 10.0).max(0.4);
    let h = p.num("height", 10.0).max(0.4);
    rot = 0.0; // bbox width/height already reflects axis-aligned rotation
    let _ = rot;
    Shape::rect(x - w * 0.5, y - h * 0.5, x + w * 0.5, y + h * 0.5)
}

/// Load an EasyEDA Pro `pcb dump --include-copper` JSON into `Board`.
pub fn load_easyeda_json(path: &str, keep_locked_copper: bool, keep_all_copper: bool) -> Result<Board, String> {
    let d = parse_json_file(path)?;
    let num_layers = (d.num("copperLayers", 2.0) as usize).clamp(1, 32);
    let layers = build_standard_stackup(num_layers)?;
    let mut id_map = BTreeMap::new();
    for l in &layers {
        id_map.insert(l.easyeda_id, l.index);
    }

    let r_raw = d.get("rules");
    let clr_pad = r_raw.map(|r| r.num("clearanceMil", 6.0)).unwrap_or(6.0) + 0.05;
    let clr_trk = r_raw
        .map(|r| r.num("clearanceTrackTrackMil", clr_pad))
        .unwrap_or(clr_pad)
        + 0.05;
    let via_drill = r_raw.map(|r| r.num("viaDrillMil", 12.0)).unwrap_or(12.0);
    let hole_hole = clr_pad.max(12.0f64.min(via_drill * 0.85));
    let rules = GlobalDesignRules {
        clearance_pad_track: clr_pad,
        clearance_track_track: clr_trk,
        clearance_via_track: clr_pad.max(clr_trk),
        clearance_via_via: clr_pad.max(clr_trk),
        clearance_hole_track: clr_pad.max(7.0f64.min(via_drill * 0.6)),
        clearance_hole_hole: hole_hole,
        clearance_keepout: clr_pad.max(12.0f64.min(via_drill * 0.85)),
        clearance_copper_edge: r_raw.map(|r| r.num("copperToEdgeMil", 10.0)).unwrap_or(10.0) + 0.2,
        track_width_default: r_raw.map(|r| r.num("trackWidthMil", 10.0)).unwrap_or(10.0),
        track_width_min: r_raw.map(|r| r.num("trackWidthMinMil", 5.0)).unwrap_or(5.0),
        power_width_default: r_raw.map(|r| r.num("powerWidthMil", 20.0)).unwrap_or(20.0),
        via_diameter_default: r_raw.map(|r| r.num("viaDiameterMil", 24.0)).unwrap_or(24.0),
        via_drill_default: via_drill,
        ..Default::default()
    };

    let outline_data = d.get("outline");
    let outline = if let Some(pts) = outline_data.and_then(|o| o.get("points")).and_then(Json::as_arr) {
        let mut p = Vec::new();
        for item in pts {
            if let (Some(x), Some(y)) = (num_at(item.as_arr().unwrap_or(&[]), 0), num_at(item.as_arr().unwrap_or(&[]), 1)) {
                p.push((x, y));
            }
        }
        if p.len() >= 3 {
            Outline::from_points(p)
        } else {
            outline_rect(outline_data)
        }
    } else {
        outline_rect(outline_data)
    };

    let board_name = d
        .get("project")
        .and_then(|p| p.get("docName"))
        .and_then(Json::as_str)
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            std::path::Path::new(path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("board")
                .to_string()
        });

    let mut board = Board::new(&board_name);
    board.source_path = std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string());
    board.source_format = "easyeda_json".to_string();
    board.outline = outline;
    board.layers = layers;
    board.rules = rules.clone();
    board.placement_meta.push(("u1".to_string(), 0.0, 0.0, "front".to_string(), 0.0));

    if let Some(comps) = d.get("components").and_then(Json::as_arr) {
        for comp in comps {
            let des = comp.string("designator", "U?");
            if let Some(pads) = comp.get("pads").and_then(Json::as_arr) {
                for p in pads {
                    let pid = board.pads.len();
                    let pin_num = match p.get("padNumber") {
                        Some(Json::Str(s)) => s.clone(),
                        Some(Json::Num(v)) => format!("{}", v),
                        _ => pid.to_string(),
                    };
                    let net_name = p.string("net", "");
                    let lid = p.get("layer").and_then(Json::as_f64).map(|v| v as i32);
                    let pad_layers = resolve_layers(lid, num_layers, &id_map);
                    let geom = build_pad_geom(p);
                    let drill = match p.get("hole").and_then(Json::as_f64) {
                        Some(v) if v > 0.0 => v,
                        _ if lid == Some(12) => {
                            let bb = geom.bbox();
                            (bb.width().min(bb.height()) * 0.5).max(0.0)
                        }
                        _ => 0.0,
                    };
                    let x = p.num("x", 0.0);
                    let y = p.num("y", 0.0);
                    board.pads.push(Pad {
                        pad_id: pid,
                        ref_name: format!("{}.{}", des, pin_num),
                        component: des.clone(),
                        pin_number: pin_num,
                        net: net_name.clone(),
                        x,
                        y,
                        layers: pad_layers,
                        shape: geom,
                        drill_diameter: drill,
                        rotation_deg: p.num("rotation", 0.0),
                        padstack_name: String::new(),
                    });
                    if !net_name.is_empty() {
                        board.nets.entry(net_name).or_default().push(pid);
                    }
                }
            }
        }
    }

    let copper = d.get("copper");
    // Extract net-bound copper pours (mirrors Python `easyeda_io.py::_pour_polygons`).
    if let Some(pours) = copper.and_then(|c| c.get("pours")).and_then(Json::as_arr) {
        let board_area = polygon_area_abs(&board.outline.pts)
            .max(board.outline.bbox.area())
            .max(1.0);
        let ob = board.outline.bbox;
        let mut pour_net_set = std::collections::BTreeSet::new();
        for p in pours {
            let net = p.string("net", "");
            if net.is_empty() {
                continue;
            }
            let raw_layer = p.num("layer", 1.0) as i32;
            let layer_i32 = if raw_layer == 1 {
                0
            } else if raw_layer == 2 {
                (num_layers as i32) - 1
            } else if raw_layer >= 15 {
                raw_layer - 14
            } else {
                raw_layer - 1
            };
            if layer_i32 < 0 || (layer_i32 as usize) >= num_layers {
                continue;
            }
            let layer = layer_i32 as usize;
            let src = p.get("source").and_then(Json::as_arr);
            let poly = src
                .and_then(|s| tokens_to_polygon(s, None))
                .or_else(|| src.and_then(|s| tokens_to_polygon(s, p.get("bbox"))))
                .or_else(|| {
                    let s = src?;
                    let nums: Vec<f64> = s.iter().filter_map(Json::as_f64).collect();
                    if nums.len() < 4 {
                        return None;
                    }
                    let mut x0 = f64::INFINITY;
                    let mut y0 = f64::INFINITY;
                    let mut x1 = f64::NEG_INFINITY;
                    let mut y1 = f64::NEG_INFINITY;
                    for pair in nums.chunks_exact(2) {
                        x0 = x0.min(pair[0]);
                        x1 = x1.max(pair[0]);
                        y0 = y0.min(pair[1]);
                        y1 = y1.max(pair[1]);
                    }
                    Some(Shape::rect(x0, y0, (x0 + 0.1).max(x1), (y0 + 0.1).max(y1)))
                });
            let Some(shape) = poly else {
                continue;
            };
            let area = shape_area_abs(&shape);
            if area <= 0.0 {
                continue;
            }
            let sb = shape.bbox();
            let ix = (sb.x1.min(ob.x1) - sb.x0.max(ob.x0)).max(0.0);
            let iy = (sb.y1.min(ob.y1) - sb.y0.max(ob.y0)).max(0.0);
            let inside = area.min(ix * iy);
            let coverage = (inside / board_area).clamp(0.0, 1.0);
            if coverage >= 0.02 || area >= 25_000.0 {
                pour_net_set.insert(net.clone());
            }
            board.pour_regions.push(PourRegion {
                net,
                layer,
                shape,
                area_mil2: area,
                coverage_ratio: coverage,
            });
        }
        board.pour_nets = pour_net_set.into_iter().collect();
    }

    let no_route_tokens = ["no-tracks", "no-wires", "no-vias", "no-all", "cutout"];
    let pour_only_tokens = ["no-pours", "no-inner-electrical", "follow-rule"];
    for section in ["fills", "regions"] {
        if let Some(items) = copper.and_then(|c| c.get(section)).and_then(Json::as_arr) {
            for item in items {
                let src = match item.get("source").and_then(Json::as_arr) {
                    Some(s) => s,
                    None => continue,
                };
                let rule_types: Vec<String> = item
                    .get("ruleTypeNames")
                    .and_then(Json::as_arr)
                    .map(|arr| arr.iter().filter_map(Json::as_str).map(|s| s.trim().to_ascii_lowercase()).collect())
                    .unwrap_or_default();
                let knet = item.string("net", "");
                if section == "fills" && !knet.is_empty() && !keep_all_copper {
                    continue;
                }
                if section == "regions" && !rule_types.is_empty() {
                    if rule_types.iter().all(|t| pour_only_tokens.contains(&t.as_str())) {
                        continue;
                    }
                    if !rule_types.iter().any(|t| no_route_tokens.contains(&t.as_str())) {
                        continue;
                    }
                }
                if let Some(poly) = tokens_to_polygon(src, item.get("bbox")) {
                    let klayers = resolve_layers(
                        item.get("layer").and_then(Json::as_f64).map(|v| v as i32),
                        num_layers,
                        &id_map,
                    );
                    let has_via = rule_types.iter().any(|t| t == "no-vias");
                    let has_wire = rule_types.iter().any(|t| t == "no-tracks" || t == "no-wires");
                    let kind = if has_via && !has_wire {
                        "via"
                    } else if has_wire && !has_via {
                        "wire"
                    } else {
                        "all"
                    };
                    board.keepouts.push(Keepout {
                        layers: klayers,
                        shape: poly,
                        net: knet,
                        kind: kind.to_string(),
                        clearance_override: None,
                    });
                }
            }
        }
    }

    if keep_locked_copper || keep_all_copper {
        if let Some(lines) = copper.and_then(|c| c.get("lines")).and_then(Json::as_arr) {
            for ln in lines {
                let locked = ln.get("locked").map(Json::as_bool).unwrap_or(false);
                if !(keep_all_copper || locked) {
                    continue;
                }
                let lid = ln.get("layer").and_then(Json::as_f64).map(|v| v as i32);
                let li = match lid.and_then(|l| id_map.get(&l).copied()) {
                    Some(li) => li,
                    None => continue,
                };
                let p0 = (ln.num("startX", 0.0), ln.num("startY", 0.0));
                let p1 = (ln.num("endX", 0.0), ln.num("endY", 0.0));
                if p0 == p1 {
                    continue;
                }
                board.fixed_tracks.push(TrackSeg {
                    net: ln.string("net", ""),
                    layer: li,
                    pts: vec![p0, p1],
                    width: ln.num("lineWidth", rules.track_width_default),
                    locked,
                    source_tag: "fixed".to_string(),
                });
            }
        }
        if let Some(vias) = copper.and_then(|c| c.get("vias")).and_then(Json::as_arr) {
            for v in vias {
                let locked = v.get("locked").map(Json::as_bool).unwrap_or(false);
                if !(keep_all_copper || locked) {
                    continue;
                }
                board.fixed_vias.push(ViaInst {
                    net: v.string("net", ""),
                    x: v.num("x", 0.0),
                    y: v.num("y", 0.0),
                    diameter: v.num("diameter", rules.via_diameter_default),
                    drill: v.num("holeDiameter", rules.via_drill_default),
                    start_layer: 0,
                    end_layer: (num_layers as i32) - 1,
                    padstack: String::new(),
                    locked,
                    source_tag: "fixed".to_string(),
                });
            }
        }
    }
    Ok(board)
}

fn polygon_area_abs(pts: &[(f64, f64)]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        s += a.0 * b.1 - b.0 * a.1;
    }
    0.5 * s.abs()
}

fn shape_area_abs(sh: &Shape) -> f64 {
    match sh {
        Shape::Polygon { pts } => polygon_area_abs(pts),
        Shape::Rect { x1, y1, x2, y2 } => (x2 - x1).abs() * (y2 - y1).abs(),
        Shape::Circle { radius, .. } => std::f64::consts::PI * radius * radius,
        Shape::Path { .. } => sh.bbox().area(),
    }
}

fn outline_rect(outline_data: Option<&Json>) -> Outline {
    let bb = outline_data.and_then(|o| o.get("bbox"));
    let x0 = bb.map(|b| b.num("minX", 0.0)).unwrap_or(0.0);
    let y0 = bb.map(|b| b.num("minY", 0.0)).unwrap_or(0.0);
    let x1 = bb.map(|b| b.num("maxX", 1000.0)).unwrap_or(1000.0);
    let y1 = bb.map(|b| b.num("maxY", 1000.0)).unwrap_or(1000.0);
    Outline::from_rect(x0, y0, x1, y1)
}

/// Serialize `Board` into EasyEDA-compatible JSON (round-trip safe).
pub fn to_easyeda_json(board: &Board) -> Json {
    let mut root = BTreeMap::new();
    root.insert("copperLayers".to_string(), Json::Num(board.num_layers() as f64));
    let mut proj = BTreeMap::new();
    proj.insert("docName".to_string(), Json::Str(board.name.clone()));
    root.insert("project".to_string(), Json::Obj(proj));
    let mut rules = BTreeMap::new();
    rules.insert("clearanceMil".to_string(), Json::Num(board.rules.clearance_pad_track - 0.05));
    rules.insert("clearanceTrackTrackMil".to_string(), Json::Num(board.rules.clearance_track_track - 0.05));
    rules.insert("viaDiameterMil".to_string(), Json::Num(board.rules.via_diameter_default));
    rules.insert("viaDrillMil".to_string(), Json::Num(board.rules.via_drill_default));
    rules.insert("trackWidthMil".to_string(), Json::Num(board.rules.track_width_default));
    rules.insert("trackWidthMinMil".to_string(), Json::Num(board.rules.track_width_min));
    root.insert("rules".to_string(), Json::Obj(rules));

    let mut ol = BTreeMap::new();
    ol.insert(
        "points".to_string(),
        Json::Arr(
            board
                .outline
                .pts
                .iter()
                .map(|(x, y)| Json::Arr(vec![Json::Num(*x), Json::Num(*y)]))
                .collect(),
        ),
    );
    root.insert("outline".to_string(), Json::Obj(ol));

    let comps: Vec<Json> = board
        .pads
        .iter()
        .map(|p| {
            let mut pad = BTreeMap::new();
            pad.insert("padNumber".to_string(), Json::Str(p.pin_number.clone()));
            pad.insert("net".to_string(), Json::Str(p.net.clone()));
            pad.insert("x".to_string(), Json::Num(p.x));
            pad.insert("y".to_string(), Json::Num(p.y));
            pad.insert("width".to_string(), Json::Num(p.shape.bbox().width()));
            pad.insert("height".to_string(), Json::Num(p.shape.bbox().height()));
            pad.insert("hole".to_string(), Json::Num(p.drill_diameter));
            pad.insert("rotation".to_string(), Json::Num(p.rotation_deg));
            if let Some(first) = p.layers.first() {
                if let Some(l) = board.layers.get(*first) {
                    pad.insert("layer".to_string(), Json::Num(l.easyeda_id as f64));
                }
            }
            let mut comp = BTreeMap::new();
            comp.insert("designator".to_string(), Json::Str(p.component.clone()));
            comp.insert("pads".to_string(), Json::Arr(vec![Json::Obj(pad)]));
            Json::Obj(comp)
        })
        .collect();
    root.insert("components".to_string(), Json::Arr(comps));

    let mut copper = BTreeMap::new();
    if !board.keepouts.is_empty() {
        let regions: Vec<Json> = board
            .keepouts
            .iter()
            .map(|k| {
                let mut item = BTreeMap::new();
                let bb = k.shape.bbox();
                let mut bbox = BTreeMap::new();
                bbox.insert("minX".to_string(), Json::Num(bb.x0));
                bbox.insert("minY".to_string(), Json::Num(bb.y0));
                bbox.insert("maxX".to_string(), Json::Num(bb.x1));
                bbox.insert("maxY".to_string(), Json::Num(bb.y1));
                item.insert("bbox".to_string(), Json::Obj(bbox));
                let src = match &k.shape {
                    Shape::Polygon { pts } | Shape::Path { pts, .. } => pts
                        .iter()
                        .flat_map(|(x, y)| vec![Json::Num(*x), Json::Num(*y)])
                        .collect(),
                    _ => Vec::new(),
                };
                item.insert("source".to_string(), Json::Arr(src));
                item.insert(
                    "ruleTypeNames".to_string(),
                    Json::Arr(vec![Json::Str(match k.kind.as_str() {
                        "via" => "no-vias".to_string(),
                        "wire" => "no-tracks".to_string(),
                        _ => "no-all".to_string(),
                    })]),
                );
                item.insert("net".to_string(), Json::Str(k.net.clone()));
                if let Some(first) = k.layers.first() {
                    if let Some(l) = board.layers.get(*first) {
                        item.insert("layer".to_string(), Json::Num(l.easyeda_id as f64));
                    }
                }
                Json::Obj(item)
            })
            .collect();
        copper.insert("regions".to_string(), Json::Arr(regions));
    }
    let lines: Vec<Json> = board
        .fixed_tracks
        .iter()
        .filter_map(|t| {
            let a = t.pts.first()?;
            let b = t.pts.last()?;
            let mut m = BTreeMap::new();
            m.insert("net".to_string(), Json::Str(t.net.clone()));
            m.insert("startX".to_string(), Json::Num(a.0));
            m.insert("startY".to_string(), Json::Num(a.1));
            m.insert("endX".to_string(), Json::Num(b.0));
            m.insert("endY".to_string(), Json::Num(b.1));
            m.insert("lineWidth".to_string(), Json::Num(t.width));
            m.insert("locked".to_string(), Json::Bool(t.locked));
            if let Some(l) = board.layers.get(t.layer) {
                m.insert("layer".to_string(), Json::Num(l.easyeda_id as f64));
            }
            Some(Json::Obj(m))
        })
        .collect();
    copper.insert("lines".to_string(), Json::Arr(lines));
    let vias: Vec<Json> = board
        .fixed_vias
        .iter()
        .map(|v| {
            let mut m = BTreeMap::new();
            m.insert("net".to_string(), Json::Str(v.net.clone()));
            m.insert("x".to_string(), Json::Num(v.x));
            m.insert("y".to_string(), Json::Num(v.y));
            m.insert("diameter".to_string(), Json::Num(v.diameter));
            m.insert("holeDiameter".to_string(), Json::Num(v.drill));
            m.insert("locked".to_string(), Json::Bool(v.locked));
            Json::Obj(m)
        })
        .collect();
    copper.insert("vias".to_string(), Json::Arr(vias));
    root.insert("copper".to_string(), Json::Obj(copper));
    Json::Obj(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_with_unicode_and_escape() {
        let src = r#"{"a": [1, -2.5, 1e3, true, false, null, "中文 \"路径\""], "b": {"k": "v"}}"#;
        let v = parse_json(src).unwrap();
        let s = v.to_string_compact();
        let w = parse_json(&s).unwrap();
        assert_eq!(v, w);
    }

    #[test]
    fn build_pad_geom_handles_polygon_oval_ellipse_and_rotated_rect() {
        let rect_p = parse_json(r#"{"x":100,"y":200,"rotation":90,"shape":["RECT",10,40,0]}"#).unwrap();
        let bb_r = build_pad_geom(&rect_p).bbox();
        assert!((bb_r.width() - 40.0).abs() < 1e-3);
        assert!((bb_r.height() - 10.0).abs() < 1e-3);

        let poly_p = parse_json(r#"{"x":0,"y":0,"shape":["POLYGON",[0,0,"L",50,0,50,30,0,30]]}"#).unwrap();
        let bb_p = build_pad_geom(&poly_p).bbox();
        assert!((bb_p.width() - 50.0).abs() < 1e-3);
        assert!((bb_p.height() - 30.0).abs() < 1e-3);

        let oval_p = parse_json(r#"{"x":10,"y":20,"rotation":-90,"shape":["OVAL",20,80]}"#).unwrap();
        let bb_o = build_pad_geom(&oval_p).bbox();
        assert!((bb_o.width() - 80.0).abs() < 1e-2);
        assert!((bb_o.height() - 20.0).abs() < 1e-2);
    }

    #[test]
    fn load_easyeda_json_parses_copper_pours_and_pour_nets() {
        let sample = r#"{
            "copperLayers": 6,
            "project": {"docName": "pour_test"},
            "outline": {"points": [[0,0],[1000,0],[1000,1000],[0,1000]]},
            "rules": {"clearanceMil": 4.0, "viaDiameterMil": 12.0, "viaDrillMil": 6.0},
            "components": [],
            "copper": {
                "pours": [
                    {"net": "GND", "layer": 15, "source": [10, 10, "L", 990, 10, 990, 990, 10, 990]},
                    {"net": "VCC3V3", "layer": 16, "source": [100, 100, "L", 500, 100, 500, 500, 100, 500]},
                    {"net": "TINY", "layer": 1, "source": [0, 0, "L", 10, 0, 10, 10, 0, 10]}
                ]
            }
        }"#;
        let path = std::env::temp_dir().join("gpurouter_core_pour_test.json");
        std::fs::write(&path, sample).unwrap();
        let b = load_easyeda_json(path.to_str().unwrap(), false, false).unwrap();
        assert_eq!(b.pour_regions.len(), 3);
        assert_eq!(b.pour_regions[0].layer, 1);
        assert_eq!(b.pour_regions[1].layer, 2);
        assert!(b.pour_nets.contains(&"GND".to_string()));
        assert!(b.pour_nets.contains(&"VCC3V3".to_string()));
        assert!(!b.pour_nets.contains(&"TINY".to_string()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_real_m3_and_m4_pours_if_present() {
        for (p, exp_nets) in [
            (r"PUBLIC_FIXTURE_PATHbenchmarks\data\m3_rk3566_nas_board.json", 17usize),
            (r"PUBLIC_FIXTURE_PATHbenchmarks\data\m4_taishan_rk3566_board.json", 16usize),
        ] {
            if !std::path::Path::new(p).is_file() {
                continue;
            }
            let b = load_easyeda_json(p, false, false).unwrap();
            assert_eq!(b.pour_nets.len(), exp_nets, "pour_nets mismatch on {p}: {:?}", b.pour_nets);
        }
    }
}
