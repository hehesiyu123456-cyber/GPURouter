// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Manufacturing floor DFM-Safe audit (`2L` / `4-8L` / `8L+` mil floors)
//! matching `gpurouter/dfm_rules.py`.

use gpurouter_core::Board;

use crate::json::JsonValue;

fn floor_for_layers(layer_count: usize) -> (&'static str, f64, f64, f64, f64, f64) {
    // (tier, track_width_min, clearance, annular_ring, hole_to_copper, copper_to_edge)
    if layer_count <= 2 {
        ("2L", 5.0, 5.0, 4.0, 6.0, 10.0)
    } else if layer_count <= 8 {
        ("4-8L", 3.5, 3.5, 3.0, 6.0, 10.0)
    } else {
        ("8L+", 3.5, 3.5, 3.0, 6.0, 10.0)
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Audit `board.rules` against standard PCB fabrication floor limits (mil).
pub fn audit_board_json(board: &Board, copper_oz: f64, temp_rise_c: f64) -> (JsonValue, JsonValue) {
    let lc = board.num_layers();
    let (tier, w_floor, clr_floor, ring_floor, hole_floor, edge_floor) = floor_for_layers(lc);
    let r = &board.rules;
    let ring = (0.5 * (r.via_diameter_default - r.via_drill_default)).max(0.0);

    let checks: [(&str, f64, f64, &str); 6] = [
        ("track_width_min", r.track_width_min, w_floor, "track_width_min"),
        ("track_width_default", r.track_width_default, w_floor, "track_width_min"),
        ("clearance_pad_track", r.clearance_pad_track, clr_floor, "clearance"),
        ("clearance_track_track", r.clearance_track_track, clr_floor, "clearance"),
        ("clearance_hole_track", r.clearance_hole_track, hole_floor, "hole_to_copper"),
        ("clearance_copper_edge", r.clearance_copper_edge, edge_floor, "copper_to_edge"),
    ];

    let mut violations = Vec::new();
    let mut rec_pairs: Vec<(String, JsonValue)> = Vec::new();
    for (rule, cur, need, floor_key) in checks {
        if cur + 1e-6 < need {
            violations.push(JsonValue::from_pairs([
                ("rule", JsonValue::str(rule)),
                ("current_mil", JsonValue::Number(round3(cur))),
                ("floor_mil", JsonValue::Number(round3(need))),
                ("shortfall_mil", JsonValue::Number(round3(need - cur))),
                ("floor_key", JsonValue::str(floor_key)),
            ]));
            rec_pairs.push((rule.to_string(), JsonValue::Number(round3(need))));
        }
    }
    if ring + 1e-6 < ring_floor {
        let need_dia = r.via_drill_default + 2.0 * ring_floor;
        violations.push(JsonValue::from_pairs([
            ("rule", JsonValue::str("via_diameter_default")),
            ("current_mil", JsonValue::Number(round3(r.via_diameter_default))),
            ("floor_mil", JsonValue::Number(round3(need_dia))),
            ("shortfall_mil", JsonValue::Number(round3(need_dia - r.via_diameter_default))),
            ("floor_key", JsonValue::str("annular_ring")),
        ]));
        rec_pairs.push(("via_diameter_default".to_string(), JsonValue::Number(round3(need_dia))));
    }

    let ok = violations.is_empty();
    let vcount = violations.len();
    let dfm = JsonValue::from_pairs([
        ("layer_count", JsonValue::uint(lc as u64)),
        ("tier", JsonValue::str(tier)),
        (
            "floor",
            JsonValue::from_pairs([
                ("track_width_min", JsonValue::Number(w_floor)),
                ("clearance", JsonValue::Number(clr_floor)),
                ("annular_ring", JsonValue::Number(ring_floor)),
                ("hole_to_copper", JsonValue::Number(hole_floor)),
                ("copper_to_edge", JsonValue::Number(edge_floor)),
            ]),
        ),
        ("ok", JsonValue::Bool(ok)),
        ("violation_count", JsonValue::uint(vcount as u64)),
        ("violations", JsonValue::Array(violations)),
        (
            "measured",
            JsonValue::from_pairs([
                ("track_width_min", JsonValue::Number(round3(r.track_width_min))),
                ("track_width_default", JsonValue::Number(round3(r.track_width_default))),
                ("clearance_pad_track", JsonValue::Number(round3(r.clearance_pad_track))),
                ("clearance_track_track", JsonValue::Number(round3(r.clearance_track_track))),
                ("clearance_hole_track", JsonValue::Number(round3(r.clearance_hole_track))),
                ("annular_ring", JsonValue::Number(round3(ring))),
            ]),
        ),
        ("recommendations", JsonValue::from_pairs(rec_pairs)),
    ]);

    let ipc_rules = JsonValue::from_pairs([
        ("copper_oz", JsonValue::Number(copper_oz)),
        ("temp_rise_c", JsonValue::Number(temp_rise_c)),
        ("min_signal_width_mil", JsonValue::Number(w_floor)),
        ("recommended_power_width_mil", JsonValue::Number((w_floor * 2.0).max(10.0))),
    ]);

    (dfm, ipc_rules)
}
