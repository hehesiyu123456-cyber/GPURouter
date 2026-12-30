"""arena_sdk — read-only board snapshot + constraint oracle + ExactDRC JSON + scaffold.

Open-framework SDK surface (deliverables 1, 2, 3 & 4): a frozen plain-data
``BoardSnapshot`` projection of the public ``BoardIR`` / ``ConstraintsSet``
contracts, a ``BoardOracle`` answering fixed read-only clearance /
obstacle / rule queries, a structured ExactDRC JSON report mapper (the
frozen referee is called read-only through ``gpurouter.drc.check_board_drc``),
a one-command algorithm scaffold (``gpurouter arena init``) and the
machine-readable JSON Schema contracts (``schemas/*.schema.json``).
Everything here is pure CPU, offline and language-neutral (flat JSON, mil
units, deterministic key order).

Nothing in this package imports closed engine modules; boards come in through
the existing open loaders in ``gpurouter.io``.
"""
from .contract import (
    ALGORITHM_CONTRACT_SCHEMA,
    SCHEMA_FILES,
    algorithm_descriptor,
    load_all_schemas,
    load_schema,
    schema_dir,
    schema_path,
    validate_schema_documents,
)
from .drc_report import (
    DRC_REPORT_SCHEMA,
    SAME_NET_SEMANTICS,
    drc_report_to_json,
    exact_drc_report,
    map_drc_report,
)
from .oracle import BoardOracle
from .scaffold import (
    SCAFFOLD_SCHEMA,
    default_engine_id,
    render_engine_source,
    render_readme,
    scaffold_algorithm,
    validate_engine_id,
)
from .snapshot import (
    SNAPSHOT_SCHEMA,
    UNITS,
    BoardSnapshot,
    FlightLineSnapshot,
    KeepoutSnapshot,
    LayerSnapshot,
    NetRulesSnapshot,
    PadSnapshot,
    PourSnapshot,
    RulesSnapshot,
    TrackSnapshot,
    ViaSnapshot,
)

__all__ = [
    "ALGORITHM_CONTRACT_SCHEMA",
    "DRC_REPORT_SCHEMA",
    "SAME_NET_SEMANTICS",
    "SCAFFOLD_SCHEMA",
    "SCHEMA_FILES",
    "SNAPSHOT_SCHEMA",
    "UNITS",
    "BoardOracle",
    "BoardSnapshot",
    "FlightLineSnapshot",
    "KeepoutSnapshot",
    "LayerSnapshot",
    "NetRulesSnapshot",
    "PadSnapshot",
    "PourSnapshot",
    "RulesSnapshot",
    "TrackSnapshot",
    "ViaSnapshot",
    "algorithm_descriptor",
    "default_engine_id",
    "drc_report_to_json",
    "exact_drc_report",
    "load_all_schemas",
    "load_schema",
    "map_drc_report",
    "render_engine_source",
    "render_readme",
    "scaffold_algorithm",
    "schema_dir",
    "schema_path",
    "validate_engine_id",
    "validate_schema_documents",
]
