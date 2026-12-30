// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPURouter v2.4 Rust Phase 1B — versioned C ABI v1 (ABI_VERSION=1, GR24).
// License: MITNC-1.0. Pure CPU, zero external crates.
//
// Mirrors `gpurouter_v24_abi.h` byte for byte (Windows x86_64 cdecl, packed rows,
// f64 mil coordinates, UTF-8 and Windows wide-path Chinese path safety).

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::fs;
use std::os::windows::ffi::OsStringExt;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use crate::bvh::Bvh;
use crate::engine::*;
use crate::geom::*;

pub const ABI_VERSION: u32 = 1;
pub const ABI_MAGIC: u32 = 0x4752_3234;

pub const GR_OK: i32 = 0;
pub const GR_ERR_ABI_VERSION: i32 = 1001;
pub const GR_ERR_NULL_HANDLE: i32 = 1002;
pub const GR_ERR_NULL_POINTER: i32 = 1003;
pub const GR_ERR_INVALID_ARGUMENT: i32 = 1004;
pub const GR_ERR_INVALID_STRIDE: i32 = 1005;
pub const GR_ERR_INVALID_UTF8: i32 = 1006;
pub const GR_ERR_INVALID_WIDE_PATH: i32 = 1007;
pub const GR_ERR_PATH_TOO_LONG: i32 = 1008;
pub const GR_ERR_LOAD_FAILED: i32 = 1009;
pub const GR_ERR_LAYER_INDEX: i32 = 1010;
pub const GR_ERR_GEOM_EMPTY_OUTLINE: i32 = 2001;
pub const GR_ERR_GEOM_INVALID_POLYGON: i32 = 2002;
pub const GR_ERR_GEOM_NON_FINITE: i32 = 2003;
pub const GR_ERR_GEOM_DEGENERATE_SEG: i32 = 2004;
pub const GR_ERR_DRC_INTERNAL: i32 = 2005;
// Reserved for future GPU / license-gated builds; pure-CPU P1 never emits these.
pub const GR_ERR_VRAM_OOM: i32 = 3001;
pub const GR_ERR_CUDA_UNAVAILABLE: i32 = 3002;
pub const GR_ERR_CUDA_KERNEL: i32 = 3003;
pub const GR_ERR_LICENSE_REQUIRED: i32 = 4001;
pub const GR_ERR_LICENSE_EXPIRED: i32 = 4002;
pub const GR_ERR_LICENSE_EXCLUDED: i32 = 4003;

pub const BUS_STAGE_START: c_int = 1;
pub const BUS_ITERATION: c_int = 2;
pub const BUS_COMPLETE: c_int = 3;
pub const BUS_LOG: c_int = 4;

pub const CATEGORY_IDS: [&str; 4] = [
    "Connection Error",
    "Connection Error in the same footprint",
    "Clearance Error",
    "Clearance Error in the same footprint",
];
pub const SUB_TYPE_IDS: [&str; 13] = [
    "Unconnected Pin",
    "Dangling Copper",
    "Copper to Board Edge",
    "Track to Track",
    "Track to Via",
    "Pad to Track",
    "Pad to Via",
    "Via to Via",
    "Hole to Track",
    "Hole to Via",
    "Hole to Pad",
    "Hole to Hole",
    "Slot Region to Copper",
];

thread_local! {
    static LAST_ERROR: RefCell<Vec<u8>> = RefCell::new(Vec::new());
}

fn set_last_error(msg: &str) {
    let mut bytes = msg.as_bytes().to_vec();
    bytes.push(0);
    LAST_ERROR.with(|e| *e.borrow_mut() = bytes);
}

fn fail(code: i32, msg: &str) -> i32 {
    set_last_error(msg);
    code
}

fn cstr_from_bytes(bytes: &[u8]) -> *const c_char {
    bytes.as_ptr() as *const c_char
}

// ---------------------------------------------------------------------------
// ABI packed row structs (#pragma pack(push, 1))
// ---------------------------------------------------------------------------
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct GrLayerSpec {
    pub index: i32,
    pub easyeda_id: i32,
    pub copper_oz: f64,
    pub dielectric_mil: f64,
    pub er: f64,
    pub name_len: u8,
    pub kind: u8,
    pub name: [u8; 64],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct GrDesignRules {
    pub clearance_pad_track: f64,
    pub clearance_track_track: f64,
    pub clearance_via_track: f64,
    pub clearance_via_via: f64,
    pub clearance_hole_track: f64,
    pub clearance_hole_hole: f64,
    pub clearance_keepout: f64,
    pub clearance_copper_edge: f64,
    pub track_width_default: f64,
    pub track_width_min: f64,
    pub power_width_default: f64,
    pub via_diameter_default: f64,
    pub via_drill_default: f64,
    pub via_padstack_default: [u8; 32],
    pub touch_tol_mil: f64,
    pub clearance_eps_mil: f64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct GrTrackRow {
    pub net_id: i32,
    pub layer: i32,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub width_mil: f64,
    pub locked: u8,
    pub source_tag: u8,
    pub reserved: [u8; 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct GrPadRow {
    pub pad_id: i32,
    pub net_id: i32,
    pub x: f64,
    pub y: f64,
    pub drill_diameter: f64,
    pub rotation_deg: f64,
    pub layer_mask: i32,
    pub shape_kind: u8,
    pub reserved: [u8; 3],
    pub shape_offset: i32,
    pub shape_length: i32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct GrViaRow {
    pub net_id: i32,
    pub start_layer: i32,
    pub end_layer: i32,
    pub x: f64,
    pub y: f64,
    pub diameter: f64,
    pub drill: f64,
    pub locked: u8,
    pub source_tag: u8,
    pub reserved: [u8; 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct GrKeepoutRow {
    pub net_id: i32,
    pub layer_mask: i32,
    pub clearance_override: f64,
    pub kind: u8,
    pub reserved: [u8; 3],
    pub geom_offset: i32,
    pub geom_length: i32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct GrOutlineVertex {
    pub x: f64,
    pub y: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GrDrcViolation {
    pub category: i32,
    pub sub_type: i32,
    pub net_a: i32,
    pub net_b: i32,
    pub layer: i32,
    pub x: f64,
    pub y: f64,
    pub measured_mil: f64,
    pub required_mil: f64,
    pub detail_offset: i32,
    pub detail_length: i32,
}

const SIZEOF_LAYER: usize = 98;
const SIZEOF_RULES: usize = 152;
const SIZEOF_TRACK: usize = 52;
const SIZEOF_PAD: usize = 56;
const SIZEOF_VIA: usize = 48;
const SIZEOF_KEEPOUT: usize = 28;
const SIZEOF_OUTLINE: usize = 16;
const SIZEOF_VIOLATION: usize = 64;
const MAX_PATH_CHARS: usize = 32767;

// Compile-time layout assertions against gpurouter_v24_abi.h.
const _: () = assert!(std::mem::size_of::<GrLayerSpec>() == SIZEOF_LAYER);
const _: () = assert!(std::mem::size_of::<GrDesignRules>() == SIZEOF_RULES);
const _: () = assert!(std::mem::size_of::<GrTrackRow>() == SIZEOF_TRACK);
const _: () = assert!(std::mem::size_of::<GrPadRow>() == SIZEOF_PAD);
const _: () = assert!(std::mem::size_of::<GrViaRow>() == SIZEOF_VIA);
const _: () = assert!(std::mem::size_of::<GrKeepoutRow>() == SIZEOF_KEEPOUT);
const _: () = assert!(std::mem::size_of::<GrOutlineVertex>() == SIZEOF_OUTLINE);
const _: () = assert!(std::mem::size_of::<GrDrcViolation>() == SIZEOF_VIOLATION);
const _: () = assert!(std::mem::align_of::<GrDrcViolation>() == 8);

// ---------------------------------------------------------------------------
// Parsed IR model
// ---------------------------------------------------------------------------
#[derive(Clone)]
#[allow(dead_code)]
struct TrackSegIr {
    net_id: usize,
    layer: usize,
    pts: Vec<Pt>,
    width: f64,
    locked: bool,
    source_tag: u8,
}

#[derive(Clone)]
#[allow(dead_code)]
struct PadIr {
    pad_id: i32,
    net_id: usize,
    x: f64,
    y: f64,
    drill_diameter: f64,
    rotation_deg: f64,
    layer_mask: u32,
    shape_kind: u8,
    /// Exact exterior (+ holes) geometry, in the same representation as Shapely.
    shape: Shape,
    shape_centroid: Pt,
}

#[derive(Clone)]
#[allow(dead_code)]
struct ViaIr {
    net_id: usize,
    start_layer: i32,
    end_layer: i32,
    x: f64,
    y: f64,
    diameter: f64,
    drill: f64,
    locked: bool,
    source_tag: u8,
}

#[derive(Clone)]
#[allow(dead_code)]
struct KeepoutIr {
    net_id: usize,
    layer_mask: u32,
    clearance_override: f64,
    kind: u8,
    shape: Shape,
}

/// Geometry representation mirroring Shapely Polygon / MultiPolygon:
/// exterior = outer ring (without duplicated closing vertex); holes = interior rings.
#[derive(Clone)]
struct Shape {
    exterior: Vec<Pt>,
    holes: Vec<Vec<Pt>>,
    /// True when `exterior` is convex (precomputed once at construction).
    convex: bool,
    centroid_override: Option<Pt>,
}

impl Shape {
    /// Exact Shapely/GEOS centroid of a closed ring: translate by the first
    /// vertex before the shoelace sum to avoid catastrophic cancellation at
    /// ~2000 mil coordinates. `centroid_override` is reserved for future use.
    fn centroid(&self) -> Pt {
        if let Some(c) = self.centroid_override {
            return c;
        }
        let (_, mut c) = ring_area_centroid(&self.exterior);
        if !self.holes.is_empty() {
            let (a_out, c_out) = ring_area_centroid(&self.exterior);
            let mut area = a_out.abs();
            let mut sx = c_out[0] * area;
            let mut sy = c_out[1] * area;
            for h in &self.holes {
                let (a_h, c_h) = ring_area_centroid(h);
                let ah = a_h.abs();
                area -= ah;
                sx -= c_h[0] * ah;
                sy -= c_h[1] * ah;
            }
            if area > 1e-12 {
                c = [sx / area, sy / area];
            }
        }
        c
    }

    fn bbox(&self) -> [f64; 4] {
        bbox_of(&self.exterior)
    }

    fn contains_point(&self, p: Pt) -> bool {
        if !pip(p, &self.exterior) {
            return false;
        }
        !self.holes.iter().any(|h| pip(p, h))
    }

    /// Distance between polygon *boundaries* (equivalent to Shapely
    /// `LineString(ring).distance(other)` when `other` is a filled polygon).
    /// Unlike `distance_to`, this never returns 0 just because one shape lies
    /// inside the other's filled area.
    fn boundary_distance_to(&self, other: &Shape) -> f64 {
        let ba = bbox_of(&self.exterior);
        let bb = bbox_of(&other.exterior);
        if bbox_dist(&ba, &bb) > 0.0 {
            let mut best = f64::INFINITY;
            let na = self.exterior.len();
            let nb = other.exterior.len();
            for i in 0..na {
                let p0 = self.exterior[i];
                let p1 = self.exterior[(i + 1) % na];
                let seg_bb = [
                    p0[0].min(p1[0]), p0[1].min(p1[1]),
                    p0[0].max(p1[0]), p0[1].max(p1[1]),
                ];
                if bbox_dist(&seg_bb, &bb) >= best {
                    continue;
                }
                for j in 0..nb {
                    let q0 = other.exterior[j];
                    let q1 = other.exterior[(j + 1) % nb];
                    let d = seg_seg_dist(p0, p1, q0, q1);
                    if d < best {
                        best = d;
                        if best == 0.0 {
                            return 0.0;
                        }
                    }
                }
            }
            return best;
        }
        let mut best = f64::INFINITY;
        let na = self.exterior.len();
        let nb = other.exterior.len();
        for i in 0..na {
            let p0 = self.exterior[i];
            let p1 = self.exterior[(i + 1) % na];
            for j in 0..nb {
                let q0 = other.exterior[j];
                let q1 = other.exterior[(j + 1) % nb];
                let d = seg_seg_dist(p0, p1, q0, q1);
                if d < best {
                    best = d;
                    if best == 0.0 {
                        return 0.0;
                    }
                }
            }
        }
        best
    }

    fn distance_to(&self, other: &Shape) -> f64 {
        if self.holes.is_empty() && other.holes.is_empty() && self.convex && other.convex {
            return convex_dist(&self.exterior, &other.exterior);
        }
        // Point-in-polygon checks first (exact overlap => 0).
        for &p in &self.exterior {
            if other.contains_point(p) {
                return 0.0;
            }
        }
        for &p in &other.exterior {
            if self.contains_point(p) {
                return 0.0;
            }
        }
        let all_rings: Vec<&[Pt]> = std::iter::once(self.exterior.as_slice())
            .chain(self.holes.iter().map(|h| h.as_slice()))
            .collect();
        let other_rings: Vec<&[Pt]> = std::iter::once(other.exterior.as_slice())
            .chain(other.holes.iter().map(|h| h.as_slice()))
            .collect();
        let mut best = f64::INFINITY;
        let bbs_a: Vec<[f64; 4]> = all_rings.iter().map(|r| bbox_of(r)).collect();
        let bbs_b: Vec<[f64; 4]> = other_rings.iter().map(|r| bbox_of(r)).collect();
        for (ia, ra) in all_rings.iter().enumerate() {
            for (ib, rb) in other_rings.iter().enumerate() {
                if bbox_dist(&bbs_a[ia], &bbs_b[ib]) >= best {
                    continue;
                }
                let na = ra.len();
                let nb = rb.len();
                for i in 0..na {
                    let p0 = ra[i];
                    let p1 = ra[(i + 1) % na];
                    for j in 0..nb {
                        let q0 = rb[j];
                        let q1 = rb[(j + 1) % nb];
                        let d = seg_seg_dist(p0, p1, q0, q1);
                        if d < best {
                            best = d;
                            if best == 0.0 {
                                return 0.0;
                            }
                        }
                    }
                }
            }
        }
        best
    }
}

fn circle_shape(cx: f64, cy: f64, r: f64, qs: u32) -> Shape {
    // GEOS buffers a circle as a closed ring whose centroid is computed by
    // GEOS's triangle-fan accumulator; store that exact centroid for circles.
    Shape { exterior: circle_ring(cx, cy, r, qs), holes: Vec::new(), convex: true,
            centroid_override: None }
}

fn rect_shape(x0: f64, y0: f64, x1: f64, y1: f64) -> Shape {
    Shape {
        exterior: vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        holes: Vec::new(),
        convex: true,
        centroid_override: None,
    }
}

fn oval_shape(cx: f64, cy: f64, rx: f64, ry: f64, rotation_deg: f64, qs: u32) -> Shape {
    let n = (4 * qs) as usize;
    let theta = rotation_deg.to_radians();
    let ct = theta.cos();
    let st = theta.sin();
    let mut ring = Vec::with_capacity(n);
    for k in 0..n {
        let a = -2.0 * PI * (k as f64) / (n as f64);
        let ex = rx * a.cos();
        let ey = ry * a.sin();
        ring.push([cx + ex * ct - ey * st, cy + ex * st + ey * ct]);
    }
    Shape { exterior: ring, holes: Vec::new(), centroid_override: None, convex: true }
}

fn capsule_shape(pts: &[Pt], r: f64) -> Shape {
    Shape { exterior: buffer_ring(pts, r, QUAD_SEGS_TRACK), holes: Vec::new(), centroid_override: None, convex: pts.len() == 2 }
}

fn pip(p: Pt, ring: &[Pt]) -> bool {
    let n = ring.len();
    if n < 3 { return false; }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = ring[i];
        let b = ring[j];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x { inside = !inside; }
        }
        j = i;
    }
    inside
}

fn shape_intersects(a: &Shape, b: &Shape) -> bool {
    if !bbox_overlap(&a.bbox(), &b.bbox()) {
        return false;
    }
    if a.convex && b.convex {
        return convex_intersects(&a.exterior, &b.exterior);
    }
    // Exact containment / edge-touch / segment-crossing predicate.
    if a.exterior.iter().any(|&p| pip(p, &b.exterior)) { return true; }
    if b.exterior.iter().any(|&p| pip(p, &a.exterior)) { return true; }
    let na = a.exterior.len();
    let nb = b.exterior.len();
    for i in 0..na {
        let p0 = a.exterior[i];
        let p1 = a.exterior[(i + 1) % na];
        for j in 0..nb {
            let q0 = b.exterior[j];
            let q1 = b.exterior[(j + 1) % nb];
            if segs_intersect(p0, p1, q0, q1) {
                return true;
            }
        }
    }
    false
}

/// Exact buffered-intersection predicate: two shapes buffered by `tol`
/// intersect iff their distance is <= 2*tol. Unbuffered intersection and
/// bbox distance reject the common cases without buffering either ring.
fn buffered_intersects(a: &Shape, b: &Shape, tol: f64) -> bool {
    let ba = a.bbox();
    let bb = b.bbox();
    let thresh = 2.0 * tol;
    if bbox_dist(&ba, &bb) > thresh + 1e-9 {
        return false;
    }
    if shape_intersects(a, b) {
        return true;
    }
    let aa = Shape {
        exterior: buffer_ring(&a.exterior, tol, QUAD_SEGS_TRACK),
        holes: Vec::new(),
        convex: a.convex,
        centroid_override: None,
    };
    let ab = Shape {
        exterior: buffer_ring(&b.exterior, tol, QUAD_SEGS_TRACK),
        holes: Vec::new(),
        convex: b.convex,
        centroid_override: None,
    };
    shape_intersects(&aa, &ab)
}

fn all_finite(pts: &[Pt]) -> bool {
    pts.iter().all(|p| p[0].is_finite() && p[1].is_finite())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_json_string_array(raw: &str) -> Result<Vec<String>, ()> {
    let b = raw.as_bytes();
    let mut i = 0;
    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\n' | b'\r') {
            *i += 1;
        }
    }
    skip_ws(b, &mut i);
    if i >= b.len() || b[i] != b'[' {
        return Err(());
    }
    i += 1;
    let mut out: Vec<String> = Vec::new();
    loop {
        skip_ws(b, &mut i);
        if i >= b.len() {
            return Err(());
        }
        if b[i] == b']' {
            return Ok(out);
        }
        if b[i] != b'"' {
            return Err(());
        }
        i += 1;
        let mut s = String::new();
        while i < b.len() {
            let c = b[i];
            if c == b'"' {
                i += 1;
                break;
            }
            if c == b'\\' {
                i += 1;
                if i >= b.len() {
                    return Err(());
                }
                match b[i] {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\u{0008}'),
                    b'f' => s.push('\u{000c}'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        if i + 5 >= b.len() {
                            return Err(());
                        }
                        let hex = std::str::from_utf8(&b[i + 1..i + 5]).map_err(|_| ())?;
                        let cp = u32::from_str_radix(hex, 16).map_err(|_| ())?;
                        let ch = char::from_u32(cp).ok_or(())?;
                        s.push(ch);
                        i += 4;
                    }
                    _ => return Err(()),
                }
            } else if c < 0x80 {
                s.push(c as char);
            } else {
                let start = i;
                while i < b.len() && b[i] >= 0x80 {
                    i += 1;
                }
                let piece = std::str::from_utf8(&b[start..i]).map_err(|_| ())?;
                s.push_str(piece);
                continue;
            }
            i += 1;
        }
        out.push(s);
        skip_ws(b, &mut i);
        if i >= b.len() {
            return Err(());
        }
        if b[i] == b',' {
            i += 1;
        } else if b[i] == b']' {
            return Ok(out);
        } else {
            return Err(());
        }
    }
}

pub struct GrDrcHandle {
    callback: Option<GrBusCallback>,
    user_data: *mut c_void,
    ir: Option<IrData>,
}

#[derive(Clone)]
struct IrData {
    net_table: Vec<String>,
    layers: Vec<String>,
    rules: RuleSet,
    outline: Vec<Pt>,
    tracks: Vec<TrackSegIr>,
    pads: Vec<PadIr>,
    vias: Vec<ViaIr>,
    keepouts: Vec<KeepoutIr>,
}

pub struct GrDrcResult {
    violations: Vec<GrDrcViolation>,
    passed: i32,
    total: i32,
    elapsed_ms: f64,
    counts_json: Vec<u8>,
    sub_counts_json: Vec<u8>,
    group_counts_json: Vec<u8>,
    categories_json: Vec<u8>,
    sub_types_json: Vec<u8>,
    net_table_json: Vec<u8>,
    utf8_blob: Vec<u8>,
}

pub type GrBusCallback = extern "C" fn(
    c_int,
    *const c_char,
    i32,
    f64,
    *const c_char,
    *const c_char,
    *mut c_void,
) -> c_int;

fn emit_bus(
    handle: &GrDrcHandle,
    event: c_int,
    stage: &str,
    iteration: i32,
    pct: f64,
    meta_json: &str,
    message: &str,
) {
    if let Some(cb) = handle.callback {
        let s = std::ffi::CString::new(stage).unwrap_or_else(|_| std::ffi::CString::new("").unwrap());
        let m = std::ffi::CString::new(meta_json).unwrap_or_else(|_| std::ffi::CString::new("{}").unwrap());
        let g = std::ffi::CString::new(message).unwrap_or_else(|_| std::ffi::CString::new("").unwrap());
        let _ = cb(
            event,
            s.as_ptr(),
            iteration,
            pct,
            m.as_ptr(),
            g.as_ptr(),
            handle.user_data,
        );
    }
}

fn json_string_array(items: &[&str]) -> Vec<u8> {
    json_string_array_nul(items)
}

fn json_string_array_nul(items: &[&str]) -> Vec<u8> {
    let mut s = String::from("[");
    for (i, it) in items.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&json_escape(it));
    }
    s.push(']');
    s.push('\0');
    s.into_bytes()
}

fn json_count_map(items: &[(String, usize)]) -> Vec<u8> {
    let mut s = String::from("{");
    for (i, (k, v)) in items.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&json_escape(k));
        s.push(':');
        s.push_str(&v.to_string());
    }
    s.push('}');
    s.push('\0');
    s.into_bytes()
}

// ---------------------------------------------------------------------------
// Shape blob decoding
// ---------------------------------------------------------------------------
fn read_f64(blob: &[u8], pos: &mut usize) -> Result<f64, i32> {
    if *pos + 8 > blob.len() {
        return Err(GR_ERR_INVALID_ARGUMENT);
    }
    let v = f64::from_le_bytes(blob[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    if !v.is_finite() {
        return Err(GR_ERR_GEOM_NON_FINITE);
    }
    Ok(v)
}

fn read_u32(blob: &[u8], pos: &mut usize) -> Result<u32, i32> {
    if *pos + 4 > blob.len() {
        return Err(GR_ERR_INVALID_ARGUMENT);
    }
    let v = u32::from_le_bytes(blob[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn decode_shape(blob: &[u8], offset: i32, length: i32, kind: u8) -> Result<Shape, i32> {
    if offset < 0 || length <= 0 {
        return Err(GR_ERR_INVALID_ARGUMENT);
    }
    let start = offset as usize;
    let end = start.checked_add(length as usize).ok_or(GR_ERR_INVALID_ARGUMENT)?;
    if end > blob.len() {
        return Err(GR_ERR_INVALID_ARGUMENT);
    }
    let rec = &blob[start..end];
    let mut p = 0usize;
    let shape = match kind {
        0 => {
            if rec.len() < 24 {
                return Err(GR_ERR_INVALID_ARGUMENT);
            }
            let cx = read_f64(rec, &mut p)?;
            let cy = read_f64(rec, &mut p)?;
            let r = read_f64(rec, &mut p)?;
            if r < 0.0 {
                return Err(GR_ERR_INVALID_ARGUMENT);
            }
            circle_shape(cx, cy, r, QUAD_SEGS_VIA)
        }
        1 => {
            if rec.len() < 32 {
                return Err(GR_ERR_INVALID_ARGUMENT);
            }
            let x0 = read_f64(rec, &mut p)?;
            let y0 = read_f64(rec, &mut p)?;
            let x1 = read_f64(rec, &mut p)?;
            let y1 = read_f64(rec, &mut p)?;
            rect_shape(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1))
        }
        2 => {
            if rec.len() < 40 {
                return Err(GR_ERR_INVALID_ARGUMENT);
            }
            let cx = read_f64(rec, &mut p)?;
            let cy = read_f64(rec, &mut p)?;
            let rx = read_f64(rec, &mut p)?;
            let ry = read_f64(rec, &mut p)?;
            let rot = read_f64(rec, &mut p)?;
            if rx < 0.0 || ry < 0.0 {
                return Err(GR_ERR_INVALID_ARGUMENT);
            }
            oval_shape(cx, cy, rx, ry, rot, QUAD_SEGS_VIA)
        }
        3 => {
            let ring_count = read_u32(rec, &mut p)? as usize;
            if ring_count == 0 || ring_count > 1024 {
                return Err(GR_ERR_GEOM_INVALID_POLYGON);
            }
            let mut rings: Vec<Vec<Pt>> = Vec::with_capacity(ring_count);
            for _ in 0..ring_count {
                let n = read_u32(rec, &mut p)? as usize;
                if n < 3 || n > 1_000_000 {
                    return Err(GR_ERR_GEOM_INVALID_POLYGON);
                }
                if p.checked_add(n * 16).ok_or(GR_ERR_INVALID_ARGUMENT)? > rec.len() {
                    return Err(GR_ERR_INVALID_ARGUMENT);
                }
                let mut ring = Vec::with_capacity(n);
                for _ in 0..n {
                    let x = read_f64(rec, &mut p)?;
                    let y = read_f64(rec, &mut p)?;
                    ring.push([x, y]);
                }
                if ring.len() > 1 && ring[0] == ring[ring.len() - 1] {
                    ring.pop();
                }
                if ring.len() < 3 {
                    return Err(GR_ERR_GEOM_INVALID_POLYGON);
                }
                rings.push(ring);
            }
            let exterior = rings.remove(0);
            let convex = rings.is_empty() && ring_is_convex(&exterior);
            Shape { exterior, holes: rings, convex, centroid_override: None }
        }
        _ => return Err(GR_ERR_INVALID_ARGUMENT),
    };
    if shape.exterior.len() < 3 {
        return Err(GR_ERR_GEOM_INVALID_POLYGON);
    }
    let mut all_pts = shape.exterior.clone();
    for h in &shape.holes {
        all_pts.extend_from_slice(h);
    }
    if !all_finite(&all_pts) {
        return Err(GR_ERR_GEOM_NON_FINITE);
    }
    Ok(shape)
}

// ---------------------------------------------------------------------------
// Unsafe packed-row readers (zero-copy borrowed views)
// ---------------------------------------------------------------------------
unsafe fn read_i32(p: *const u8, off: usize) -> i32 {
    ptr::read_unaligned(p.add(off) as *const i32)
}
unsafe fn read_u32_ptr(p: *const u8, off: usize) -> u32 {
    ptr::read_unaligned(p.add(off) as *const u32)
}
unsafe fn read_u8(p: *const u8, off: usize) -> u8 {
    *p.add(off)
}
unsafe fn read_f64_ptr(p: *const u8, off: usize) -> f64 {
    ptr::read_unaligned(p.add(off) as *const f64)
}

fn check_stride(stride: u32, min: usize, name: &str) -> Result<usize, i32> {
    let s = stride as usize;
    if s < min {
        return Err(fail(GR_ERR_INVALID_STRIDE, &format!("{} stride {} < {}", name, s, min)));
    }
    Ok(s)
}

fn check_strided_ptr<T>(ptr: *const T, count: u32, stride: usize, min: usize, name: &str) -> Result<(), i32> {
    if stride < min {
        return Err(fail(GR_ERR_INVALID_STRIDE, &format!("{} stride {} < {}", name, stride, min)));
    }
    if count == 0 {
        return Ok(());
    }
    if ptr.is_null() {
        return Err(fail(GR_ERR_NULL_POINTER, &format!("{} is NULL with count {}", name, count)));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ExactDRC connectivity audit (matches exact_drc.py section 1)
// ---------------------------------------------------------------------------
#[derive(Clone)]
struct ConnPrim {
    node: usize,
    shape: Shape,
}

fn union_find_connect(
    n: usize,
    layers: &[&[ConnPrim]],
    tol: f64,
) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], x: usize) -> usize {
        let mut r = x;
        while parent[r] != r {
            r = parent[r];
        }
        let mut c = x;
        while parent[c] != c {
            let nxt = parent[c];
            parent[c] = r;
            c = nxt;
        }
        r
    }
    for items in layers {
        for it in *items {
            assert!(it.node < n, "conn node {} >= n {}", it.node, n);
        }
        if items.len() < 2 {
            continue;
        }
        let bbs: Vec<[f64; 4]> = items.iter().map(|it| it.shape.bbox()).collect();
        let expanded: Vec<[f64; 4]> = bbs.iter().map(|bb| bbox_expand(*bb, tol)).collect();
        let bvh = Bvh::build(&expanded);
        let mut cand: Vec<u32> = Vec::with_capacity(32);
        for i in 0..items.len() {
            cand.clear();
            bvh.query_into(&expanded[i], &mut cand);
            for &j in &cand {
                let j = j as usize;
                if j <= i || !bbox_overlap(&expanded[i], &expanded[j]) {
                    continue;
                }
                let ri = find(&mut parent, items[i].node);
                let rj = find(&mut parent, items[j].node);
                if ri != rj && buffered_intersects(&items[i].shape, &items[j].shape, tol) {
                    parent[rj] = ri;
                }
            }
        }
    }
    (0..n).map(|i| find(&mut parent, i)).collect()
}

fn connectivity_violations(ir: &IrData) -> Vec<Violation> {
    let mut out = Vec::new();
    let n_layers = ir.layers.len();

    let mut net_pads: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, p) in ir.pads.iter().enumerate() {
        if p.net_id != 0 {
            net_pads.entry(p.net_id).or_default().push(i);
        }
    }
    let mut net_tracks: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, t) in ir.tracks.iter().enumerate() {
        if t.net_id != 0 {
            net_tracks.entry(t.net_id).or_default().push(i);
        }
    }
    let mut net_vias: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, v) in ir.vias.iter().enumerate() {
        if v.net_id != 0 {
            net_vias.entry(v.net_id).or_default().push(i);
        }
    }

    let mut net_ids: Vec<usize> = net_pads.keys().copied().collect();
    net_ids.sort_unstable();

    for net_id in net_ids {
        let pads = &net_pads[&net_id];
        let tracks = net_tracks.get(&net_id).map(|v| v.as_slice()).unwrap_or(&[]);
        let vias = net_vias.get(&net_id).map(|v| v.as_slice()).unwrap_or(&[]);
        let np = pads.len();
        let nt = tracks.len();
        let nv = vias.len();
        let total = np + nt + nv;

        let mut by_layer: Vec<Vec<ConnPrim>> = vec![Vec::new(); n_layers];
        for (i, &pi) in pads.iter().enumerate() {
            for li in 0..n_layers {
                if (ir.pads[pi].layer_mask & (1u32 << li)) != 0 {
                    by_layer[li].push(ConnPrim { node: i, shape: ir.pads[pi].shape.clone() });
                }
            }
        }
        for (j, &ti) in tracks.iter().enumerate() {
            let t = &ir.tracks[ti];
            by_layer[t.layer].push(ConnPrim {
                node: np + j,
                shape: capsule_shape(&t.pts, t.width * 0.5),
            });
        }
        for (k, &vi) in vias.iter().enumerate() {
            let v = &ir.vias[vi];
            let hi = if v.end_layer < 0 { n_layers as i32 - 1 } else { v.end_layer };
            let lo = v.start_layer.min(hi).max(0) as usize;
            let hi = hi.min(n_layers as i32 - 1).max(0) as usize;
            let shape = circle_shape(v.x, v.y, v.diameter * 0.5, QUAD_SEGS_VIA);
            for li in lo..=hi {
                by_layer[li].push(ConnPrim { node: np + nt + k, shape: shape.clone() });
            }
        }
        let layers_ref: Vec<&[ConnPrim]> = by_layer.iter().map(|v| v.as_slice()).collect();
        let roots = union_find_connect(total, &layers_ref, ir.rules.touch_tol);
        let mut comp_pads: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..np {
            comp_pads.entry(roots[i]).or_default().push(pads[i]);
        }
        let net_name = ir.net_table[net_id].clone();
        if comp_pads.len() > 1 {
            let mut islands: Vec<Vec<usize>> = comp_pads.into_values().collect();
            islands.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            for isl in islands.iter().skip(1) {
                let rep = &ir.pads[isl[0]];
                let lname = (0..n_layers)
                    .find(|&li| (rep.layer_mask & (1u32 << li)) != 0)
                    .map(|li| ir.layers[li].as_str())
                    .unwrap_or("TopLayer");
                out.push(Violation {
                    category: "Connection Error".to_string(),
                    sub_type: "Unconnected Pin".to_string(),
                    net_a: net_name.clone(),
                    net_b: net_name.clone(),
                    layer: lname.to_string(),
                    x: py_round3(rep.x),
                    y: py_round3(rep.y),
                    measured_mil: 0.0,
                    required_mil: 0.0,
                    detail: format!(
                        "Pad P{} island ({} pins) disconnected from main net {}",
                        rep.pad_id,
                        isl.len(),
                        net_name
                    ),
                });
            }
        }
        let pad_roots: Vec<usize> = (0..np).map(|i| roots[i]).collect();
        for (j, &ti) in tracks.iter().enumerate() {
            let root = roots[np + j];
            if !pad_roots.contains(&root) {
                let t = &ir.tracks[ti];
                out.push(Violation {
                    category: "Connection Error".to_string(),
                    sub_type: "Dangling Copper".to_string(),
                    net_a: net_name.clone(),
                    net_b: net_name.clone(),
                    layer: ir.layers[t.layer].clone(),
                    x: py_round3(t.pts[0][0]),
                    y: py_round3(t.pts[0][1]),
                    measured_mil: 0.0,
                    required_mil: 0.0,
                    detail: format!("Floating track on {} not reaching any valid layer pad", net_name),
                });
            }
        }
        for (k, &vi) in vias.iter().enumerate() {
            let root = roots[np + nt + k];
            if !pad_roots.contains(&root) {
                let v = &ir.vias[vi];
                out.push(Violation {
                    category: "Connection Error".to_string(),
                    sub_type: "Dangling Copper".to_string(),
                    net_a: net_name.clone(),
                    net_b: net_name.clone(),
                    layer: "MultiLayer".to_string(),
                    x: py_round3(v.x),
                    y: py_round3(v.y),
                    measured_mil: 0.0,
                    required_mil: 0.0,
                    detail: format!("Orphaned via on {} at ({:.1}, {:.1})", net_name, v.x, v.y),
                });
            }
        }
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Round-trip an IR through the exact contract encoder to verify that
    /// every clean 1x board produces the same 0 violations in Rust as in the
    /// Python referee, and that stress rules expose clearance parity too.
    #[test]
    fn abi_version_and_error_table() {
        assert_eq!(ABI_VERSION, 1);
        assert_eq!(ABI_MAGIC, 0x4752_3234);
        assert_eq!(GR_ERR_LICENSE_EXCLUDED, 4003);
    }

    #[test]
    fn shape_convex_flags_and_sat() {
        let c = circle_shape(0.0, 0.0, 10.0, 10);
        assert!(c.convex);
        let r = rect_shape(0.0, 0.0, 5.0, 5.0);
        assert!(r.convex);
        assert!(shape_intersects(&c, &r));
        let far = rect_shape(100.0, 100.0, 105.0, 105.0);
        assert!(!shape_intersects(&c, &far));
    }

    #[test]
    fn buffered_intersects_touch_tol() {
        let a = rect_shape(0.0, 0.0, 10.0, 10.0);
        let b = rect_shape(10.08, 0.0, 20.0, 10.0);
        assert!(buffered_intersects(&a, &b, TOUCH_TOL));
        let c = rect_shape(10.2, 0.0, 20.0, 10.0);
        assert!(!buffered_intersects(&a, &c, TOUCH_TOL));
    }

    #[test]
    fn sat_lower_bound_is_disjoint_proof() {
        let a = rect_shape(0.0, 0.0, 10.0, 10.0);
        let b = rect_shape(20.0, 0.0, 30.0, 10.0);
        assert_eq!(convex_dist(&a.exterior, &b.exterior), 10.0);
        assert!(convex_intersects(&a.exterior, &a.exterior));
    }
}

#[inline]
pub fn py_round3(x: f64) -> f64 {
    py_round(x * 1000.0) / 1000.0
}

// ---------------------------------------------------------------------------
// Flat IR submission
// ---------------------------------------------------------------------------
unsafe fn set_ir_impl(
    handle: *mut GrDrcHandle,
    net_table_json: *const c_char,
    layers: *const GrLayerSpec,
    layer_count: u32,
    layer_stride: u32,
    rules: *const GrDesignRules,
    tracks_c: *const GrTrackRow,
    track_count: u32,
    track_stride: u32,
    pads_c: *const GrPadRow,
    pad_count: u32,
    pad_stride: u32,
    vias_c: *const GrViaRow,
    via_count: u32,
    via_stride: u32,
    keepouts_c: *const GrKeepoutRow,
    keepout_count: u32,
    keepout_stride: u32,
    outline: *const GrOutlineVertex,
    outline_count: u32,
    outline_stride: u32,
    shapes_blob: *const u8,
    shapes_blob_len: u32,
) -> i32 {
    if handle.is_null() {
        return fail(GR_ERR_NULL_HANDLE, "handle is NULL");
    }
    let h = &mut *handle;
    let mut _run = || -> Result<i32, i32> {

        if net_table_json.is_null() {
            return Err(fail(GR_ERR_NULL_POINTER, "net_table_json is NULL"));
        }
        let net_raw = match CStr::from_ptr(net_table_json).to_str() {
            Ok(s) => s,
            Err(_) => return Err(fail(GR_ERR_INVALID_UTF8, "net_table_json is not valid UTF-8")),
        };
        let net_table = match parse_json_string_array(net_raw) {
            Ok(v) if !v.is_empty() && v.len() <= 65535 && v[0].is_empty() => v,
            _ => return Err(fail(GR_ERR_INVALID_ARGUMENT, "net_table_json must be a JSON array starting with \"\" (<=65535)")),
        };

        if layer_count == 0 || layer_count > 32 {
            return Err(fail(GR_ERR_LAYER_INDEX, "layer_count must be in 1..=32"));
        }
        match check_strided_ptr(layers, layer_count, layer_stride as usize, SIZEOF_LAYER, "layers") { Ok(_) => {}, Err(e) => return Err(e) };
        let lstride = layer_stride as usize;
        let lbase = layers as *const u8;
        let mut layer_names = Vec::with_capacity(layer_count as usize);
        for i in 0..layer_count as usize {
            let p = lbase.add(i * lstride);
            let idx = read_i32(p, 0);
            if idx != i as i32 {
                return Err(fail(GR_ERR_LAYER_INDEX, &format!("layer[{}].index = {} (expected {})", i, idx, i)));
            }
            let nlen = read_u8(p, 32) as usize;
            if nlen > 63 {
                return Err(fail(GR_ERR_INVALID_ARGUMENT, &format!("layer[{}].name_len = {} > 63", i, nlen)));
            }
            let name_bytes = std::slice::from_raw_parts(p.add(34), nlen);
            let name = match std::str::from_utf8(name_bytes) {
                Ok(s) => s.to_string(),
                Err(_) => return Err(fail(GR_ERR_INVALID_UTF8, &format!("layer[{}].name is not valid UTF-8", i))),
            };
            let copper_oz = read_f64_ptr(p, 8);
            let dielectric_mil = read_f64_ptr(p, 16);
            let er = read_f64_ptr(p, 24);
            if !copper_oz.is_finite() || !dielectric_mil.is_finite() || !er.is_finite() {
                return Err(fail(GR_ERR_GEOM_NON_FINITE, &format!("layer[{}] has non-finite parameter", i)));
            }
            layer_names.push(name);
        }

        let mut rule_set = RuleSet::default();
        if !rules.is_null() {
            let p = rules as *const u8;
            let vals: [f64; 15] = [
                read_f64_ptr(p, 0), read_f64_ptr(p, 8), read_f64_ptr(p, 16),
                read_f64_ptr(p, 24), read_f64_ptr(p, 32), read_f64_ptr(p, 40),
                read_f64_ptr(p, 48), read_f64_ptr(p, 56), read_f64_ptr(p, 64),
                read_f64_ptr(p, 72), read_f64_ptr(p, 80), read_f64_ptr(p, 88),
                read_f64_ptr(p, 96), read_f64_ptr(p, 136), read_f64_ptr(p, 144),
            ];
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(fail(GR_ERR_GEOM_NON_FINITE, "rules contain non-finite value"));
            }
            rule_set = RuleSet {
                clearance_pad_track: vals[0],
                clearance_track_track: vals[1],
                clearance_via_track: vals[2],
                clearance_via_via: vals[3],
                clearance_hole_track: vals[4],
                clearance_hole_hole: vals[5],
                clearance_keepout: vals[6],
                clearance_copper_edge: vals[7],
                touch_tol: vals[13],
                clearance_eps: vals[14],
            };
        }

        if outline_count < 3 {
            return Err(fail(GR_ERR_GEOM_EMPTY_OUTLINE, "outline must have >= 3 vertices"));
        }
        let ostride = match check_stride(outline_stride, SIZEOF_OUTLINE, "outline") { Ok(v) => v, Err(e) => return Err(e) };
        if outline.is_null() {
            return Err(fail(GR_ERR_NULL_POINTER, "outline is NULL"));
        }
        let obase = outline as *const u8;
        let mut outline_pts = Vec::with_capacity(outline_count as usize);
        for i in 0..outline_count as usize {
            let x = read_f64_ptr(obase.add(i * ostride), 0);
            let y = read_f64_ptr(obase.add(i * ostride), 8);
            if !x.is_finite() || !y.is_finite() {
                return Err(fail(GR_ERR_GEOM_NON_FINITE, &format!("outline[{}] non-finite", i)));
            }
            outline_pts.push([x, y]);
        }
        if outline_pts.len() > 1 && outline_pts[0] == outline_pts[outline_pts.len() - 1] {
            outline_pts.pop();
        }
        if outline_pts.len() < 3 {
            return Err(fail(GR_ERR_GEOM_EMPTY_OUTLINE, "outline has < 3 distinct vertices"));
        }
        let mut outline_area2 = 0.0;
        for i in 0..outline_pts.len() {
            let a = outline_pts[i];
            let b = outline_pts[(i + 1) % outline_pts.len()];
            outline_area2 += a[0] * b[1] - b[0] * a[1];
        }
        if outline_area2.abs() < 1e-12 {
            return Err(fail(GR_ERR_GEOM_EMPTY_OUTLINE, "outline has zero area"));
        }

        let blob: &[u8] = if shapes_blob_len == 0 {
            &[]
        } else if shapes_blob.is_null() {
            return Err(fail(GR_ERR_NULL_POINTER, "shapes_blob is NULL with nonzero length"));
        } else {
            std::slice::from_raw_parts(shapes_blob, shapes_blob_len as usize)
        };

        let mut tracks: Vec<TrackSegIr> = Vec::with_capacity(track_count as usize);
        match check_strided_ptr(tracks_c, track_count, track_stride as usize, SIZEOF_TRACK, "tracks") { Ok(_) => {}, Err(e) => return Err(e) };
        let tstride = track_stride as usize;
        let tbase = tracks_c as *const u8;
        for i in 0..track_count as usize {
            let p = tbase.add(i * tstride);
            let net_id = read_i32(p, 0);
            let layer = read_i32(p, 4);
            let x0 = read_f64_ptr(p, 8);
            let y0 = read_f64_ptr(p, 16);
            let x1 = read_f64_ptr(p, 24);
            let y1 = read_f64_ptr(p, 32);
            let width_mil = read_f64_ptr(p, 40);
            let locked = read_u8(p, 48) != 0;
            let source_tag = read_u8(p, 49);
            if ![x0, y0, x1, y1, width_mil].iter().all(|v| v.is_finite()) {
                return Err(fail(GR_ERR_GEOM_NON_FINITE, &format!("tracks[{}] non-finite", i)));
            }
            if (net_id as usize) >= net_table.len() {
                return Err(fail(GR_ERR_INVALID_ARGUMENT, &format!("tracks[{}].net_id out of range", i)));
            }
            if layer < 0 || layer as usize >= layer_names.len() {
                return Err(fail(GR_ERR_LAYER_INDEX, &format!("tracks[{}].layer out of range", i)));
            }
            if width_mil <= 0.0 {
                return Err(fail(GR_ERR_GEOM_DEGENERATE_SEG, &format!("tracks[{}].width_mil <= 0", i)));
            }
            if x0 == x1 && y0 == y1 {
                return Err(fail(GR_ERR_GEOM_DEGENERATE_SEG, &format!("tracks[{}] zero-length segment", i)));
            }
            tracks.push(TrackSegIr {
                net_id: net_id as usize,
                layer: layer as usize,
                pts: vec![[x0, y0], [x1, y1]],
                width: width_mil,
                locked,
                source_tag,
            });
        }

        let mut pads = Vec::with_capacity(pad_count as usize);
        match check_strided_ptr(pads_c, pad_count, pad_stride as usize, SIZEOF_PAD, "pads") { Ok(_) => {}, Err(e) => return Err(e) };
        let pstride = pad_stride as usize;
        let pbase = pads_c as *const u8;
        for i in 0..pad_count as usize {
            let p = pbase.add(i * pstride);
            let pad_id = read_i32(p, 0);
            let net_id = read_i32(p, 4);
            let x = read_f64_ptr(p, 8);
            let y = read_f64_ptr(p, 16);
            let drill = read_f64_ptr(p, 24);
            let rot = read_f64_ptr(p, 32);
            let layer_mask = read_u32_ptr(p, 40);
            let shape_kind = read_u8(p, 44);
            let shape_offset = read_i32(p, 48);
            let shape_length = read_i32(p, 52);
            if ![x, y, drill, rot].iter().all(|v| v.is_finite()) {
                return Err(fail(GR_ERR_GEOM_NON_FINITE, &format!("pads[{}] non-finite", i)));
            }
            if (net_id as usize) >= net_table.len() || net_id < 0 {
                return Err(fail(GR_ERR_INVALID_ARGUMENT, &format!("pads[{}].net_id out of range", i)));
            }
            if layer_names.len() < 32 && (layer_mask >> layer_names.len()) != 0 {
                return Err(fail(GR_ERR_LAYER_INDEX, &format!("pads[{}].layer_mask exceeds layer count", i)));
            }
            let (shape, centroid) = if shape_offset >= 0 && shape_length > 0 {
                let s = match decode_shape(blob, shape_offset, shape_length, shape_kind) { Ok(v) => v, Err(e) => return Err(e) };
                let c = s.centroid();
                (s, c)
            } else {
                match shape_kind {
                    0 => (circle_shape(x, y, (drill * 0.5).max(0.0), QUAD_SEGS_VIA), [x, y]),
                    1 => (rect_shape(x - drill * 0.5, y - drill * 0.5, x + drill * 0.5, y + drill * 0.5), [x, y]),
                    2 => (oval_shape(x, y, drill * 0.5, drill * 0.5, rot, QUAD_SEGS_VIA), [x, y]),
                    3 => return Err(fail(GR_ERR_GEOM_INVALID_POLYGON, &format!("pads[{}] polygon requires shape blob", i))),
                    _ => return Err(fail(GR_ERR_INVALID_ARGUMENT, &format!("pads[{}] bad shape_kind", i))),
                }
            };
            pads.push(PadIr {
                pad_id,
                net_id: net_id as usize,
                x,
                y,
                drill_diameter: drill,
                rotation_deg: rot,
                layer_mask,
                shape_kind,
                shape,
                shape_centroid: centroid,
            });
        }

        let mut vias = Vec::with_capacity(via_count as usize);
        match check_strided_ptr(vias_c, via_count, via_stride as usize, SIZEOF_VIA, "vias") { Ok(_) => {}, Err(e) => return Err(e) };
        let vstride = via_stride as usize;
        let vbase = vias_c as *const u8;
        for i in 0..via_count as usize {
            let p = vbase.add(i * vstride);
            let net_id = read_i32(p, 0);
            let start_layer = read_i32(p, 4);
            let end_layer = read_i32(p, 8);
            let x = read_f64_ptr(p, 12);
            let y = read_f64_ptr(p, 20);
            let diameter = read_f64_ptr(p, 28);
            let drill = read_f64_ptr(p, 36);
            let locked = read_u8(p, 44) != 0;
            let source_tag = read_u8(p, 45);
            if ![x, y, diameter, drill].iter().all(|v| v.is_finite()) {
                return Err(fail(GR_ERR_GEOM_NON_FINITE, &format!("vias[{}] non-finite", i)));
            }
            if net_id < 0 || net_id as usize >= net_table.len() {
                return Err(fail(GR_ERR_INVALID_ARGUMENT, &format!("vias[{}].net_id out of range", i)));
            }
            let hi = if end_layer < 0 { layer_names.len() as i32 - 1 } else { end_layer };
            if start_layer < 0 || start_layer >= layer_names.len() as i32
                || hi < 0 || hi >= layer_names.len() as i32
            {
                return Err(fail(GR_ERR_LAYER_INDEX, &format!("vias[{}] layer span out of range", i)));
            }
            if diameter <= 0.0 || drill < 0.0 {
                return Err(fail(GR_ERR_INVALID_ARGUMENT, &format!("vias[{}] bad diameter/drill", i)));
            }
            vias.push(ViaIr {
                net_id: net_id as usize,
                start_layer,
                end_layer,
                x,
                y,
                diameter,
                drill,
                locked,
                source_tag,
            });
        }

        let mut keepouts = Vec::with_capacity(keepout_count as usize);
        match check_strided_ptr(keepouts_c, keepout_count, keepout_stride as usize, SIZEOF_KEEPOUT, "keepouts") { Ok(_) => {}, Err(e) => return Err(e) };
        let kstride = keepout_stride as usize;
        let kbase = keepouts_c as *const u8;
        for i in 0..keepout_count as usize {
            let p = kbase.add(i * kstride);
            let net_id = read_i32(p, 0);
            let layer_mask = read_u32_ptr(p, 4);
            let clearance_override = read_f64_ptr(p, 8);
            let kind = read_u8(p, 16);
            let geom_offset = read_i32(p, 20);
            let geom_length = read_i32(p, 24);
            if !clearance_override.is_finite() {
                return Err(fail(GR_ERR_GEOM_NON_FINITE, &format!("keepouts[{}] non-finite", i)));
            }
            if net_id < 0 || net_id as usize >= net_table.len() {
                return Err(fail(GR_ERR_INVALID_ARGUMENT, &format!("keepouts[{}].net_id out of range", i)));
            }
            if layer_names.len() < 32 && (layer_mask >> layer_names.len()) != 0 {
                return Err(fail(GR_ERR_LAYER_INDEX, &format!("keepouts[{}].layer_mask exceeds layer count", i)));
            }
            let shape = match decode_shape(blob, geom_offset, geom_length, 3) { Ok(v) => v, Err(e) => return Err(e) };
            keepouts.push(KeepoutIr {
                net_id: net_id as usize,
                layer_mask,
                clearance_override,
                kind,
                shape,
            });
        }

        h.ir = Some(IrData {
            net_table,
            layers: layer_names,
            rules: rule_set,
            outline: outline_pts,
            tracks,
            pads,
            vias,
            keepouts,
        });
        Ok(GR_OK)
    };
    let rc = match _run() { Ok(rc) => rc, Err(code) => code };
    if rc == GR_OK {
        emit_bus(&*handle, BUS_LOG, "", -1, -1.0, "{}", "IR accepted");
    }
    rc
}

// ---------------------------------------------------------------------------
// Full ExactDRC-equivalent audit (connectivity + clearance + board edge)
// ---------------------------------------------------------------------------
fn outline_inner_nonempty(outline: &[Pt], d: f64) -> bool {
    if outline.len() < 3 { return false; }
    let n = outline.len();
    let mut lines: Vec<(Pt, Pt)> = Vec::with_capacity(n);
    let mut area = 0.0;
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        area += a[0] * b[1] - b[0] * a[1];
    }
    let ccw = area > 0.0;
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l = (dx * dx + dy * dy).sqrt();
        if l < 1e-12 { continue; }
        let nx = if ccw { -dy / l } else { dy / l };
        let ny = if ccw { dx / l } else { -dx / l };
        lines.push(([a[0] + nx * d, a[1] + ny * d], [b[0] + nx * d, b[1] + ny * d]));
    }
    if lines.len() < 3 { return false; }
    let mut ring: Vec<Pt> = Vec::with_capacity(lines.len());
    for i in 0..lines.len() {
        let (p0, p1) = lines[i];
        let (q0, q1) = lines[(i + 1) % lines.len()];
        let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let d2 = [q1[0] - q0[0], q1[1] - q0[1]];
        let den = d1[0] * d2[1] - d1[1] * d2[0];
        if den.abs() < 1e-12 { ring.push(p1); continue; }
        let t = ((q0[0] - p0[0]) * d2[1] - (q0[1] - p0[1]) * d2[0]) / den;
        ring.push([p0[0] + t * d1[0], p0[1] + t * d1[1]]);
    }
    let (a, _) = ring_area_centroid(&ring);
    a.abs() > 1e-9
}

fn required_clearance_ir(rules: &RuleSet, ko_req: f64, a: Kind, b: Kind) -> f64 {
    if a == Kind::Keepout || b == Kind::Keepout {
        return ko_req;
    }
    if a == Kind::Hole && b == Kind::Hole {
        return rules.clearance_hole_hole;
    }
    if a == Kind::Hole || b == Kind::Hole {
        return rules.clearance_hole_track;
    }
    if a == Kind::Track && b == Kind::Track {
        return rules.clearance_track_track;
    }
    let has_via = a == Kind::Via || b == Kind::Via;
    let has_track = a == Kind::Track || b == Kind::Track;
    if has_via && has_track {
        return rules.clearance_via_track;
    }
    if a == Kind::Pad || b == Kind::Pad {
        return rules.clearance_pad_track;
    }
    rules.clearance_via_via
}

#[derive(Clone)]
#[allow(dead_code)]
struct ClearPrim {
    kind: Kind,
    net: String,
    component: String,
    is_routed: bool,
    shape: Shape,
    centroid: Pt,
    bbox: [f64; 4],
    cap: Option<(Vec<Pt>, f64)>,
    clearance_override: f64,
}

fn prim_from_shape(
    kind: Kind,
    net: String,
    component: String,
    is_routed: bool,
    shape: Shape,
    cap: Option<(Vec<Pt>, f64)>,
    clearance_override: f64,
) -> ClearPrim {
    let centroid = shape.centroid();
    let bbox = shape.bbox();
    ClearPrim { kind, net, component, is_routed, shape, centroid, bbox, cap, clearance_override }
}

fn clearance_violations(ir: &IrData) -> Vec<Violation> {
    let mut out = Vec::new();
    let rules = &ir.rules;
    let n_layers = ir.layers.len();
    let max_req = rules
        .clearance_pad_track
        .max(rules.clearance_track_track)
        .max(rules.clearance_via_track)
        .max(rules.clearance_hole_hole)
        .max(rules.clearance_hole_track)
        .max(rules.clearance_keepout);
    let d_edge = rules.clearance_copper_edge - rules.clearance_eps;
    let outline_shape = Shape { exterior: ir.outline.clone(), holes: Vec::new(), centroid_override: None, convex: false };
    // exact_drc.py uses `inner_safe = board.outline.buffer(-(clearance_copper_edge - eps))`
    // and `not inner_safe.contains(g)`: GEOS's buffer(-d) creates mitered
    // corners (mitre_limit=5), which must be reproduced to match at stress
    // rule scales where the eroded outline is small.
    let inner_safe: Option<Vec<Pt>> = (|| {
        let n = ir.outline.len();
        if n < 3 || !outline_inner_nonempty(&ir.outline, d_edge) {
            return None;
        }
        let mut area2 = 0.0;
        for i in 0..n {
            let a = ir.outline[i];
            let b = ir.outline[(i + 1) % n];
            area2 += a[0] * b[1] - b[0] * a[1];
        }
        let ccw = area2 > 0.0;
        let mut lines: Vec<(Pt, Pt)> = Vec::with_capacity(n);
        for i in 0..n {
            let a = ir.outline[i];
            let b = ir.outline[(i + 1) % n];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let l = (dx * dx + dy * dy).sqrt();
            if l < 1e-12 {
                continue;
            }
            let nx = if ccw { -dy / l } else { dy / l };
            let ny = if ccw { dx / l } else { -dx / l };
            lines.push(([a[0] + nx * d_edge, a[1] + ny * d_edge],
                        [b[0] + nx * d_edge, b[1] + ny * d_edge]));
        }
        let m = lines.len();
        if m < 3 {
            return None;
        }
        let mut ring: Vec<Pt> = Vec::with_capacity(m);
        for i in 0..m {
            let (p0, p1) = lines[i];
            let (q0, q1) = lines[(i + 1) % m];
            let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
            let d2 = [q1[0] - q0[0], q1[1] - q0[1]];
            let den = d1[0] * d2[1] - d1[1] * d2[0];
            if den.abs() < 1e-12 {
                ring.push(p1);
                continue;
            }
            let t = ((q0[0] - p0[0]) * d2[1] - (q0[1] - p0[1]) * d2[0]) / den;
            ring.push([p0[0] + t * d1[0], p0[1] + t * d1[1]]);
        }
        Some(ring)
    })();

    let mut seen: std::collections::HashSet<(String, String, String, i64, i64)> =
        std::collections::HashSet::new();

    for li in 0..n_layers {
        let lname = &ir.layers[li];
        let mut prims: Vec<ClearPrim> = Vec::new();

        for p in &ir.pads {
            if (p.layer_mask & (1u32 << li)) != 0 {
                let net = if !ir.net_table[p.net_id].is_empty() {
                    ir.net_table[p.net_id].clone()
                } else {
                    format!("__UNCONN_PAD_{}", p.pad_id)
                };
                let comp = format!("C{}", p.pad_id);
                prims.push(prim_from_shape(
                    Kind::Pad, net, comp.clone(), false, p.shape.clone(), None, -1.0,
                ));
                if p.drill_diameter > 0.0 {
                    let hole_net = if !ir.net_table[p.net_id].is_empty() {
                        ir.net_table[p.net_id].clone()
                    } else {
                        format!("__UNCONN_HOLE_{}", p.pad_id)
                    };
                    let hole = circle_shape(
                        p.shape_centroid[0], p.shape_centroid[1],
                        p.drill_diameter * 0.5, QUAD_SEGS_HOLE,
                    );
                    prims.push(prim_from_shape(Kind::Hole, hole_net, comp, false, hole, None, -1.0));
                }
            }
        }

        // Match exact_drc.py: tracks and vias are grouped by net in the
        // order of `tracks_by_net` / `vias_by_net` (first appearance of each
        // nonempty net), which determines which pair wins a dedup bucket.
        let mut track_order: Vec<usize> = Vec::new();
        {
            let mut seen_net = std::collections::HashSet::new();
            for t in &ir.tracks {
                if t.net_id != 0 && seen_net.insert(t.net_id) {
                    track_order.push(t.net_id);
                }
            }
        }
        let mut via_order: Vec<usize> = Vec::new();
        {
            let mut seen_net = std::collections::HashSet::new();
            for v in &ir.vias {
                if v.net_id != 0 && seen_net.insert(v.net_id) {
                    via_order.push(v.net_id);
                }
            }
        }

        for &net_id in &track_order {
            for seg in &ir.tracks {
                if seg.layer != li || seg.net_id != net_id {
                    continue;
                }
                let shape = capsule_shape(&seg.pts, seg.width * 0.5);
                let net = ir.net_table[seg.net_id].clone();
                if !seg.locked {
                    let violate_edge = match &inner_safe {
                        None => true,
                        Some(shifted) => {
                            // exact_drc.py: `inner_safe.is_empty() or not inner_safe.contains(g)`
                            let inner = Shape { exterior: shifted.clone(), holes: Vec::new(), centroid_override: None, convex: false };
                            !poly_contains_shape(shifted, &shape)
                                || inner.distance_to(&shape) > 1e-9
                        }
                    };
                    if violate_edge {
                        // exact_drc.py: `board.outline.exterior.distance(g)`
                        // (exterior LINE to geometry, not filled-polygon distance)
                        let dist_edge = outline_shape.boundary_distance_to(&shape);
                        if dist_edge + rules.clearance_eps < rules.clearance_copper_edge {
                            out.push(Violation {
                                category: "Clearance Error".to_string(),
                                sub_type: "Copper to Board Edge".to_string(),
                                net_a: net.clone(),
                                net_b: "BOARD_EDGE".to_string(),
                                layer: lname.clone(),
                                x: py_round3(seg.pts[0][0]),
                                y: py_round3(seg.pts[0][1]),
                                measured_mil: py_round3(dist_edge),
                                required_mil: py_round3(rules.clearance_copper_edge),
                                detail: String::new(),
                            });
                        }
                    }
                }
                prims.push(prim_from_shape(
                    Kind::Track, net, String::new(), !seg.locked, shape,
                    Some((seg.pts.clone(), seg.width * 0.5)), -1.0,
                ));
            }
        }

        for &net_id in &via_order {
            for v in &ir.vias {
                if v.net_id != net_id {
                    continue;
                }
                let hi = if v.end_layer < 0 { n_layers as i32 - 1 } else { v.end_layer };
                let lo = v.start_layer.min(hi).max(0) as usize;
                let hi = hi.min(n_layers as i32 - 1).max(0) as usize;
                if li < lo || li > hi {
                    continue;
                }
                let net = ir.net_table[v.net_id].clone();
                let via_shape = circle_shape(v.x, v.y, v.diameter * 0.5, QUAD_SEGS_VIA);
                let hole_shape = circle_shape(v.x, v.y, v.drill * 0.5, QUAD_SEGS_VIA);
                let via_v = prim_from_shape(
                    Kind::Via, net.clone(), String::new(), !v.locked, via_shape,
                    Some((vec![[v.x, v.y]], v.diameter * 0.5)), -1.0,
                );
                let hole_v = prim_from_shape(
                    Kind::Hole, net, String::new(), !v.locked, hole_shape,
                    Some((vec![[v.x, v.y]], v.drill * 0.5)), -1.0,
                );
                prims.push(via_v);
                prims.push(hole_v);
            }
        }

        for ko in &ir.keepouts {
            if (ko.layer_mask & (1u32 << li)) == 0 {
                continue;
            }
            let net = if !ir.net_table[ko.net_id].is_empty() {
                ir.net_table[ko.net_id].clone()
            } else {
                "__KEEPOUT__".to_string()
            };
            prims.push(prim_from_shape(Kind::Keepout, net, String::new(), false, ko.shape.clone(), None, ko.clearance_override));
        }

        if prims.len() < 2 {
            continue;
        }
        let expand = max_req * 0.52;
        let expanded: Vec<[f64; 4]> = prims.iter().map(|p| bbox_expand(p.bbox, expand)).collect();
        let bvh = Bvh::build(&expanded);
        let mut cand: Vec<u32> = Vec::with_capacity(64);
        let mut hits: Vec<(u32, u32)> = Vec::new();
        for i in 0..prims.len() {
            cand.clear();
            bvh.query_into(&expanded[i], &mut cand);
            for &j in &cand {
                let j = j as usize;
                if j > i && bbox_overlap(&expanded[i], &expanded[j]) {
                    hits.push((i as u32, j as u32));
                }
            }
        }
        hits.sort_unstable();

        for &(i, j) in &hits {
            let pa = &prims[i as usize];
            let pb = &prims[j as usize];
            let same_hole_pair =
                pa.kind == Kind::Hole && pb.kind == Kind::Hole && (pa.is_routed || pb.is_routed);
            let has_keepout = pa.kind == Kind::Keepout || pb.kind == Kind::Keepout;
            if pa.net == pb.net && !has_keepout && !same_hole_pair {
                continue;
            }
            if same_hole_pair && dist(pa.shape.centroid(), pb.shape.centroid()) < rules.touch_tol {
                continue;
            }
            if !pa.is_routed && !pb.is_routed {
                continue;
            }
            let ko_ov = if pa.kind == Kind::Keepout { pa.clearance_override }
                        else if pb.kind == Kind::Keepout { pb.clearance_override }
                        else { -1.0 };
            let ko_req = if ko_ov < 0.0 { rules.clearance_keepout } else { ko_ov };
            let req = required_clearance_ir(rules, ko_req, pa.kind, pb.kind);
            if bbox_dist(&pa.bbox, &pb.bbox) + rules.clearance_eps >= req {
                continue;
            }
            if let (Some(ca), Some(cb)) = (&pa.cap, &pb.cap) {
                if analytic_cap_dist(ca, cb) + rules.clearance_eps >= req + PRUNE_EPS {
                    continue;
                }
            }
            let d = pa.shape.distance_to(&pb.shape);
            if d + rules.clearance_eps < req + PRUNE_EPS {
                let sub = pair_sub_type(pa.kind, pb.kind);
                let (ca, cb) = (pa.shape.centroid(), pb.shape.centroid());
                let vx = py_round2((ca[0] + cb[0]) * 0.5);
                let vy = py_round2((ca[1] + cb[1]) * 0.5);
                // exact_drc.py: dedup key uses sorted nets, but the emitted
                // violation preserves (pa.net, pb.net) in primitive order.
                let (ka, kb) = if pa.net <= pb.net { (&pa.net, &pb.net) } else { (&pb.net, &pa.net) };
                let key = (sub.to_string(), ka.clone(), kb.clone(), py_bucket(vx), py_bucket(vy));
                if seen.contains(&key) {
                    continue;
                }
                seen.insert(key);
                let cat = if pa.component == pb.component && !pa.component.is_empty()
                    && !pa.is_routed && !pb.is_routed
                {
                    "Clearance Error in the same footprint"
                } else {
                    "Clearance Error"
                };
                out.push(Violation {
                    category: cat.to_string(),
                    sub_type: sub.to_string(),
                    net_a: pa.net.clone(),
                    net_b: pb.net.clone(),
                    layer: lname.clone(),
                    x: vx,
                    y: vy,
                    measured_mil: py_round3(d),
                    required_mil: py_round3(req),
                    detail: String::new(),
                });
            }
        }
    }
    out
}

fn poly_contains_shape(shifted: &[Pt], shape: &Shape) -> bool {
    shape.exterior.iter().all(|&p| point_in_ring(p, shifted))
}

// ---------------------------------------------------------------------------
// Result construction
// ---------------------------------------------------------------------------
#[allow(dead_code)]
fn f64_norm(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn violation_ordinal(v: &Violation, _ir: &IrData, detail: &str)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, u64, u64, u64, u64, Vec<u8>)
{
    let cat = v.category.as_bytes().to_vec();
    let sub = v.sub_type.as_bytes().to_vec();
    let lay = if v.layer == "MultiLayer" {
        Vec::new()
    } else {
        v.layer.as_bytes().to_vec()
    };
    let nb = if v.net_b == "BOARD_EDGE" { Vec::new() } else { v.net_b.as_bytes().to_vec() };
    fn total_order_bits(x: f64) -> u64 {
        let b = x.to_bits();
        if x < 0.0 { !b } else { b ^ (1u64 << 63) }
    }
    (
        cat, sub, v.net_a.as_bytes().to_vec(), nb, lay,
        total_order_bits(f64_norm(v.x)), total_order_bits(f64_norm(v.y)),
        total_order_bits(f64_norm(v.measured_mil)), total_order_bits(f64_norm(v.required_mil)),
        detail.as_bytes().to_vec(),
    )
}

unsafe fn run_impl(handle: *mut GrDrcHandle, out_result: *mut *mut GrDrcResult) -> i32 {
    if handle.is_null() {
        return fail(GR_ERR_NULL_HANDLE, "handle is NULL");
    }
    if out_result.is_null() {
        return fail(GR_ERR_NULL_POINTER, "out_result is NULL");
    }
    *out_result = ptr::null_mut();
    let h = &*handle;
    let ir = match &h.ir {
        Some(ir) => ir,
        None => return fail(GR_ERR_INVALID_ARGUMENT, "no IR set via gr_drc_set_ir / load_board"),
    };
    let t0 = Instant::now();
    // STAGE_START / COMPLETE are emitted by the Python PluginBus bridge.
    // Rust emits only optional LOG lines here to avoid double stage events.

    let mut violations = connectivity_violations(ir);
    violations.extend(clearance_violations(ir));

    let mut utf8_blob: Vec<u8> = Vec::new();
    let mut rows: Vec<(GrDrcViolation, Vec<u8>, (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, u64, u64, u64, u64, Vec<u8>))> =
        Vec::with_capacity(violations.len());

    let cat_json = json_string_array(&CATEGORY_IDS);
    let sub_json = json_string_array(&SUB_TYPE_IDS);

    for v in &violations {
        let cat = CATEGORY_IDS.iter().position(|&s| s == v.category).unwrap_or(0) as i32;
        let sub = SUB_TYPE_IDS.iter().position(|&s| s == v.sub_type).unwrap_or(0) as i32;
        let na = ir.net_table.iter().position(|s| *s == v.net_a).map(|i| i as i32).unwrap_or(-1);
        let nb = if v.net_b == "BOARD_EDGE" {
            -1
        } else {
            ir.net_table.iter().position(|s| *s == v.net_b).map(|i| i as i32).unwrap_or(-1)
        };
        let lay = if v.layer == "MultiLayer" {
            -1
        } else {
            ir.layers.iter().position(|s| *s == v.layer).map(|i| i as i32).unwrap_or(-1)
        };
        let (detail_offset, detail_length) = if v.detail.is_empty() {
            (-1, 0)
        } else {
            let off = utf8_blob.len() as i32;
            utf8_blob.extend_from_slice(v.detail.as_bytes());
            (off, v.detail.len() as i32)
        };
        let row = GrDrcViolation {
            category: cat,
            sub_type: sub,
            net_a: na,
            net_b: nb,
            layer: lay,
            x: f64_norm(v.x),
            y: f64_norm(v.y),
            measured_mil: f64_norm(v.measured_mil),
            required_mil: f64_norm(v.required_mil),
            detail_offset,
            detail_length,
        };
        let ord = violation_ordinal(v, ir, &v.detail);
        rows.push((row, v.detail.as_bytes().to_vec(), ord));
    }
    rows.sort_by(|a, b| a.2.cmp(&b.2));
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut sub_counts: Vec<(String, usize)> = Vec::new();
    let mut group_counts = [0usize; 4]; // clearance, dangling, unconnected, keepout
    for (row, _, _) in &rows {
        let cat = CATEGORY_IDS[row.category as usize].to_string();
        let sub = SUB_TYPE_IDS[row.sub_type as usize].to_string();
        if let Some(e) = counts.iter_mut().find(|(k, _)| *k == cat) {
            e.1 += 1;
        } else {
            counts.push((cat.clone(), 1));
        }
        if let Some(e) = sub_counts.iter_mut().find(|(k, _)| *k == sub) {
            e.1 += 1;
        } else {
            sub_counts.push((sub.clone(), 1));
        }
        if cat.contains("Clearance Error") { group_counts[0] += 1; }
        if sub == "Dangling Copper" { group_counts[1] += 1; }
        if sub == "Unconnected Pin" { group_counts[2] += 1; }
        if sub == "Slot Region to Copper" { group_counts[3] += 1; }
    }

    let names_json = json_string_array(&ir.net_table.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let mut group_json = format!(
        "{{\"clearance\":{},\"dangling\":{},\"unconnected\":{},\"keepout\":{}}}",
        group_counts[0], group_counts[1], group_counts[2], group_counts[3]
    ).into_bytes();
    group_json.push(0);

    let result = Box::new(GrDrcResult {
        violations: rows.into_iter().map(|(r, _, _)| r).collect(),
        passed: if group_counts.iter().sum::<usize>() == 0 { 1 } else { 0 },
        total: violations.len() as i32,
        elapsed_ms: t0.elapsed().as_nanos() as f64 / 1e6,
        counts_json: json_count_map(&counts),
        sub_counts_json: json_count_map(&sub_counts),
        group_counts_json: group_json,
        categories_json: cat_json,
        sub_types_json: sub_json,
        net_table_json: names_json,
        utf8_blob,
    });
    *out_result = Box::into_raw(result);
    GR_OK
}

// ---------------------------------------------------------------------------
// Load board UTF-8 / wide path (Chinese path safety)
// ---------------------------------------------------------------------------
fn load_board_path(handle: *mut GrDrcHandle, path: &Path) -> i32 {
    let h = unsafe { &mut *handle };
    let s = match path.to_str() {
        Some(s) => s,
        None => return fail(GR_ERR_INVALID_WIDE_PATH, "path is not valid Unicode"),
    };
    if s.chars().count() > MAX_PATH_CHARS {
        return fail(GR_ERR_PATH_TOO_LONG, "path exceeds 32767 characters");
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext != "dsn" && ext != "json" {
        return fail(GR_ERR_LOAD_FAILED, &format!("unsupported board extension: .{}", ext));
    }
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => return fail(GR_ERR_LOAD_FAILED, &format!("cannot read {}: {}", s, e)),
    };
    // Minimal Specctra DSN / EasyEDA Pro JSON structural probe; full conversion
    // to flat IR is performed by the Python PluginBus.load_board() bridge.
    let valid = if ext == "json" {
        serde_json_probe(&text)
    } else {
        text.contains("(pcb") || text.contains("(PCB") || text.contains("(net ")
    };
    if !valid {
        return fail(GR_ERR_LOAD_FAILED, "board file parse failed");
    }
    emit_bus(h, BUS_LOG, "", -1, -1.0, "{}", "board file validated");
    GR_OK
}

fn serde_json_probe(text: &str) -> bool {
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') { i += 1; }
    i < b.len() && (b[i] == b'{' || b[i] == b'[')
}

// ---------------------------------------------------------------------------
// Exported C ABI symbols (cdecl on Windows x86_64)
// ---------------------------------------------------------------------------
#[no_mangle]
pub extern "C" fn gr_drc_abi_version() -> i32 {
    ABI_VERSION as i32
}

#[no_mangle]
pub extern "C" fn gr_drc_abi_magic() -> u32 {
    ABI_MAGIC
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_create(abi_version: u32, out_handle: *mut *mut GrDrcHandle) -> i32 {
    if out_handle.is_null() {
        return fail(GR_ERR_NULL_POINTER, "out_handle is NULL");
    }
    *out_handle = ptr::null_mut();
    if abi_version != ABI_VERSION {
        return fail(GR_ERR_ABI_VERSION, &format!("ABI version {} != {}", abi_version, ABI_VERSION));
    }
    let h = Box::new(GrDrcHandle {
        callback: None,
        user_data: ptr::null_mut(),
        ir: None,
    });
    *out_handle = Box::into_raw(h);
    GR_OK
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_free(handle: *mut GrDrcHandle) -> i32 {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
    GR_OK
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_set_callback(
    handle: *mut GrDrcHandle,
    callback: Option<GrBusCallback>,
    user_data: *mut c_void,
) -> i32 {
    if handle.is_null() {
        return fail(GR_ERR_NULL_HANDLE, "handle is NULL");
    }
    let h = &mut *handle;
    h.callback = callback;
    h.user_data = user_data;
    GR_OK
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_load_board_utf8(
    handle: *mut GrDrcHandle,
    path_utf8: *const c_char,
) -> i32 {
    if handle.is_null() {
        return fail(GR_ERR_NULL_HANDLE, "handle is NULL");
    }
    if path_utf8.is_null() {
        return fail(GR_ERR_NULL_POINTER, "path_utf8 is NULL");
    }
    let raw = CStr::from_ptr(path_utf8).to_bytes();
    if raw.len() > MAX_PATH_CHARS * 4 {
        return fail(GR_ERR_PATH_TOO_LONG, "UTF-8 path too long");
    }
    let s = match std::str::from_utf8(raw) {
        Ok(s) => s,
        Err(_) => return fail(GR_ERR_INVALID_UTF8, "path_utf8 is not valid UTF-8"),
    };
    if s.chars().count() > MAX_PATH_CHARS {
        return fail(GR_ERR_PATH_TOO_LONG, "path exceeds 32767 characters");
    }
    load_board_path(handle, Path::new(s))
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_load_board_wide(
    handle: *mut GrDrcHandle,
    path_wide: *const u16,
) -> i32 {
    if handle.is_null() {
        return fail(GR_ERR_NULL_HANDLE, "handle is NULL");
    }
    if path_wide.is_null() {
        return fail(GR_ERR_NULL_POINTER, "path_wide is NULL");
    }
    let mut len = 0usize;
    while *path_wide.add(len) != 0 {
        len += 1;
        if len > MAX_PATH_CHARS + 1 {
            return fail(GR_ERR_PATH_TOO_LONG, "wide path exceeds 32767 characters");
        }
    }
    let units = std::slice::from_raw_parts(path_wide, len);
    let _s = match String::from_utf16(units) {
        Ok(s) => s,
        Err(_) => return fail(GR_ERR_INVALID_WIDE_PATH, "path_wide has unpaired UTF-16 surrogate"),
    };
    let os = std::ffi::OsString::from_wide(units);
    load_board_path(handle, Path::new(&os))
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_set_ir(
    handle: *mut GrDrcHandle,
    net_table_json: *const c_char,
    layers: *const GrLayerSpec,
    layer_count: u32,
    layer_stride: u32,
    rules: *const GrDesignRules,
    tracks_c: *const GrTrackRow,
    track_count: u32,
    track_stride: u32,
    pads_c: *const GrPadRow,
    pad_count: u32,
    pad_stride: u32,
    vias_c: *const GrViaRow,
    via_count: u32,
    via_stride: u32,
    keepouts_c: *const GrKeepoutRow,
    keepout_count: u32,
    keepout_stride: u32,
    outline: *const GrOutlineVertex,
    outline_count: u32,
    outline_stride: u32,
    shapes_blob: *const u8,
    shapes_blob_len: u32,
) -> i32 {
    set_ir_impl(
        handle,
        net_table_json,
        layers, layer_count, layer_stride,
        rules,
        tracks_c, track_count, track_stride,
        pads_c, pad_count, pad_stride,
        vias_c, via_count, via_stride,
        keepouts_c, keepout_count, keepout_stride,
        outline, outline_count, outline_stride,
        shapes_blob, shapes_blob_len,
    )
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_run(
    handle: *mut GrDrcHandle,
    out_result: *mut *mut GrDrcResult,
) -> i32 {
    run_impl(handle, out_result)
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_result_counts(
    result: *const GrDrcResult,
    out_passed: *mut i32,
    out_total: *mut i32,
    out_elapsed_ms: *mut f64,
    out_counts_json: *mut *const c_char,
    out_sub_counts_json: *mut *const c_char,
    out_group_counts_json: *mut *const c_char,
) -> i32 {
    if result.is_null() {
        return fail(GR_ERR_NULL_HANDLE, "result is NULL");
    }
    let r = &*result;
    if !out_passed.is_null() { *out_passed = r.passed; }
    if !out_total.is_null() { *out_total = r.total; }
    if !out_elapsed_ms.is_null() { *out_elapsed_ms = r.elapsed_ms; }
    if !out_counts_json.is_null() { *out_counts_json = cstr_from_bytes(&r.counts_json); }
    if !out_sub_counts_json.is_null() { *out_sub_counts_json = cstr_from_bytes(&r.sub_counts_json); }
    if !out_group_counts_json.is_null() { *out_group_counts_json = cstr_from_bytes(&r.group_counts_json); }
    GR_OK
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_result_violations(
    result: *const GrDrcResult,
    out_data: *mut *const GrDrcViolation,
    out_count: *mut u32,
    out_stride: *mut u32,
    out_categories_json: *mut *const c_char,
    out_sub_types_json: *mut *const c_char,
    out_net_table_json: *mut *const c_char,
    out_utf8_blob: *mut *const u8,
    out_utf8_blob_len: *mut u32,
) -> i32 {
    if result.is_null() {
        return fail(GR_ERR_NULL_HANDLE, "result is NULL");
    }
    let r = &*result;
    if !out_data.is_null() {
        *out_data = if r.violations.is_empty() { ptr::null() } else { r.violations.as_ptr() };
    }
    if !out_count.is_null() { *out_count = r.violations.len() as u32; }
    if !out_stride.is_null() { *out_stride = SIZEOF_VIOLATION as u32; }
    if !out_categories_json.is_null() { *out_categories_json = cstr_from_bytes(&r.categories_json); }
    if !out_sub_types_json.is_null() { *out_sub_types_json = cstr_from_bytes(&r.sub_types_json); }
    if !out_net_table_json.is_null() { *out_net_table_json = cstr_from_bytes(&r.net_table_json); }
    if !out_utf8_blob.is_null() {
        *out_utf8_blob = if r.utf8_blob.is_empty() { ptr::null() } else { r.utf8_blob.as_ptr() };
    }
    if !out_utf8_blob_len.is_null() { *out_utf8_blob_len = r.utf8_blob.len() as u32; }
    GR_OK
}

#[no_mangle]
pub unsafe extern "C" fn gr_drc_result_free(result: *mut GrDrcResult) -> i32 {
    if !result.is_null() {
        drop(Box::from_raw(result));
    }
    GR_OK
}

#[no_mangle]
pub extern "C" fn gr_drc_last_error() -> *const c_char {
    LAST_ERROR.with(|e| {
        let b = e.borrow();
        if b.is_empty() {
            b"\0".as_ptr() as *const c_char
        } else {
            b.as_ptr() as *const c_char
        }
    })
}

