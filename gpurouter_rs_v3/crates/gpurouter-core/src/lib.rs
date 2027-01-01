// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// gpurouter-core v3.0 — pure-CPU, zero-dependency Rust core for GPURouter.
// Modules: S-Expressions, IR, Specctra DSN/SES, EasyEDA JSON, constraints, MITNC-1.0 guard.

pub mod constraints;
pub mod dsn;
pub mod easyeda;
pub mod guide;
pub mod guide_field;
pub mod ir;
pub mod license_guard;
pub mod ses;
pub mod sexpr;

pub use constraints::{
    apply_ipc_widths, ipc2152_trace_width_mil, microstrip_width_for_z0, parallel_vias_for_current,
    single_via_current_amp, voltage_drop_width_mil, LayerMask, NetConstraint, NetRole, RuleSet,
};
pub use dsn::load_dsn;
pub use easyeda::{load_easyeda_json, parse_json, to_easyeda_json, Json};
pub use guide::{
    auto_widen_release_radius, dist_to_polyline, match_guided_nets, polyline_normal, preview_json,
    CorridorMatch, GuideCorridor, GuideDocument, GuideNetRef, GuideScope,
};
pub use guide_field::{GuideField, GuideFitness, DEFAULT_ALPHA};
pub use ir::{
    build_standard_stackup, mil_to_mm, mm_to_mil, unit_to_mil_factor, Board, BoardSummary, DiffPair,
    GlobalDesignRules, Keepout, LayerSpec, Outline, Pad, PourRegion, Rect, RouteResult, Shape,
    TrackSeg, ViaInst,
};
pub use license_guard::{
    check_client, check_clients, DevUnrestrictedPolicy, LicenseError, TierCapabilities, TieredPolicy,
};
pub use ses::{export_ses, export_ses_exact_via, load_ses, simplify_polyline, SesStats};
pub use sexpr::{parse as parse_sexpr, Node as SExprNode, Sym};
