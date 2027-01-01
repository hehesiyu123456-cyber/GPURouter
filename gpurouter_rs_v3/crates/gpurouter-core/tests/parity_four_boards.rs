// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Integration parity test: 4 real boards vs Python gpurouter.io.dsn_io.load_dsn.
// Pure CPU, no external crates; JSON reference produced by tools/compare_dsn_py.py.

use gpurouter_core::{export_ses, load_dsn, load_ses, parse_json, Json, RouteResult};

const BOARDS: [&str; 4] = ["M2", "T6", "M10", "M4"];

fn num(v: &Json, key: &str) -> f64 {
    v.get(key).and_then(Json::as_f64).unwrap_or(0.0)
}

#[test]
fn four_board_parity_and_ses_roundtrip() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let ref_path = root.join("target/reference_stats.json");
    let text = std::fs::read_to_string(&ref_path)
        .expect("missing target/reference_stats.json; run tools/compare_dsn_py.py first");
    let ref_root = parse_json(&text).expect("parse reference stats");
    let ses_dir = root.join("target/ses");
    std::fs::create_dir_all(&ses_dir).unwrap();

    let mut verified_count = 0usize;
    for tag in BOARDS {
        let r = ref_root.get(tag).unwrap_or_else(|| panic!("missing {}", tag));
        let orig_dsn = r.string("path", "");
        let dsn = if std::path::Path::new(&orig_dsn).is_file() {
            orig_dsn
        } else {
            let fallback: &[&str] = match tag {
                "T6" => &[
                    r"PUBLIC_FIXTURE_PATHsac1\dsn_all\20261205-195758-pcb_dsn-7603638f.dsn",
                    r"PUBLIC_FIXTURE_PATHsac1\dsn_all\20261205-195758-pcb_dsn-7603638f.dsn",
                ],
                "M10" => &[
                    r"PUBLIC_FIXTURE_PATH20261103-142814-pcb_dsn-91037d76.dsn",
                ],
                _ => &[],
            };
            match fallback.iter().find(|p| std::path::Path::new(p).is_file()) {
                Some(p) => (*p).to_string(),
                None => {
                    eprintln!("[parity_four_boards] skipping {} (fixture absent on host: {})", tag, orig_dsn);
                    continue;
                }
            }
        };
        verified_count += 1;
        let board = load_dsn(&dsn, true).unwrap_or_else(|e| panic!("{}: {}", tag, e));
        let s = board.summary();
        assert_eq!(s.name, r.string("name", ""), "{} name", tag);
        assert_eq!(s.pads_total, num(r, "pads_total") as usize, "{} pads", tag);
        assert_eq!(s.pads_smd, num(r, "pads_smd") as usize, "{} smd", tag);
        assert_eq!(s.pads_th, num(r, "pads_th") as usize, "{} th", tag);
        assert_eq!(s.nets_routable, num(r, "nets_routable") as usize, "{} nets", tag);
        assert_eq!(s.connections, num(r, "connections") as usize, "{} conns", tag);
        assert_eq!(s.keepouts, num(r, "keepouts") as usize, "{} keepouts", tag);
        assert_eq!(s.fixed_tracks, num(r, "fixed_tracks") as usize, "{} fixed tracks", tag);
        assert_eq!(s.fixed_vias, num(r, "fixed_vias") as usize, "{} fixed vias", tag);
        assert_eq!(board.resolution, num(r, "resolution") as i32, "{} resolution", tag);
        let layers: Vec<String> = r
            .get("layers")
            .and_then(Json::as_arr)
            .map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect())
            .unwrap_or_default();
        assert_eq!(s.layers, layers, "{} layers", tag);
        let size = r.get("size_mil").and_then(Json::as_arr).unwrap();
        assert!((s.size_mil.0 - size[0].as_f64().unwrap()).abs() < 0.02, "{} width", tag);
        assert!((s.size_mil.1 - size[1].as_f64().unwrap()).abs() < 0.02, "{} height", tag);

        let pr = r.get("rules").unwrap();
        for (k, v) in [
            ("clearance_pad_track", board.rules.clearance_pad_track),
            ("clearance_track_track", board.rules.clearance_track_track),
            ("clearance_via_track", board.rules.clearance_via_track),
            ("clearance_via_via", board.rules.clearance_via_via),
            ("clearance_hole_track", board.rules.clearance_hole_track),
            ("clearance_hole_hole", board.rules.clearance_hole_hole),
            ("clearance_keepout", board.rules.clearance_keepout),
            ("clearance_copper_edge", board.rules.clearance_copper_edge),
            ("track_width_default", board.rules.track_width_default),
            ("track_width_min", board.rules.track_width_min),
            ("power_width_default", board.rules.power_width_default),
            ("via_diameter_default", board.rules.via_diameter_default),
            ("via_drill_default", board.rules.via_drill_default),
        ] {
            assert!((v - num(pr, k)).abs() < 1e-6, "{} rule {}: {} vs {}", tag, k, v, num(pr, k));
        }
        assert_eq!(board.rules.via_padstack_default, pr.string("via_padstack_default", ""));

        // SES export + sexpr/ses.rs round-trip self-check.
        let ses_path = ses_dir.join(format!("{}_roundtrip.ses", tag));
        let empty = RouteResult { board_name: board.name.clone(), tracks: vec![], vias: vec![] };
        let st = export_ses(ses_path.to_str().unwrap(), &board, &empty, true).unwrap();
        let (back, warns) = load_ses(ses_path.to_str().unwrap(), &board).unwrap();
        assert!(warns.is_empty(), "{} SES warnings: {:?}", tag, warns);
        assert_eq!(back.tracks.len(), board.fixed_tracks.len(), "{} SES tracks", tag);
        // ses.rs de-duplicates identical (padstack, x, y) vias per net, matching
        // Python ses_io.export_ses (`seen_vias`); M4 has 2 exact duplicate wiring vias.
        let mut unique_vias = std::collections::BTreeSet::new();
        for v in &board.fixed_vias {
            let sc = board.resolution as f64;
            unique_vias.insert((v.net.clone(), (v.x * sc).round() as i64, (v.y * sc).round() as i64));
        }
        assert_eq!(back.vias.len(), unique_vias.len(), "{} SES vias", tag);
        assert!(st.bytes > 0);
    }
    assert!(verified_count > 0, "expected at least one real DSN board fixture to be verified");
}
