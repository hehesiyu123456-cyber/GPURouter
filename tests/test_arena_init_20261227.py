"""Phase 4: `gpurouter arena init` scaffold + machine-readable JSON Schema + docs.

Pure CPU, fully offline.  Covers:
1. scaffold render: deterministic engine.py / README.md, engine-id validation,
   default id derivation, overwrite refusal and --force;
2. the generated template is a valid RoutingEnginePlugin (validate_engine_plugin);
3. end-to-end: scaffold -> GPURouter_ENGINES_DIR -> arena bench --suite smoke
   --json passes all five smoke scenarios (ExactDRC 0/0/0, 100% completion,
   exit code 0);
4. CLI wiring: `arena init` (text + --json), `arena bench --suite` alias;
5. JSON Schema documents: load, Draft 2020-12 validity, and real instances
   validate (BoardSnapshot / ExactDRC report / scorecard / algorithm contract);
6. docs: llms.txt + docs/AI_ALGORITHM_GUIDE.md list the public contracts and
   stay free of closed-engine internals.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpurouter.arena_sdk import (
    ALGORITHM_CONTRACT_SCHEMA,
    SCHEMA_FILES,
    BoardSnapshot,
    algorithm_descriptor,
    default_engine_id,
    exact_drc_report,
    load_all_schemas,
    load_schema,
    render_engine_source,
    render_readme,
    scaffold_algorithm,
    schema_dir,
    schema_path,
    validate_engine_id,
    validate_schema_documents,
)

REPO = Path(__file__).resolve().parents[1]
BOARD_RP2040 = REPO / "benchmarks" / "arena" / "boards" / "RP2040_4L_MIT.board.json"
BOARD_M2 = REPO / "benchmarks" / "data" / "m2_cyberduck_board.json"


# --------------------------------------------------------------------------- #
# 1. scaffold rendering
# --------------------------------------------------------------------------- #

def test_render_engine_source_is_deterministic_and_valid() -> None:
    src1 = render_engine_source("my-algo")
    src2 = render_engine_source("my-algo")
    assert src1 == src2
    assert 'ENGINE_ID = "my-algo"' in src1
    assert "PLUGIN = AlgorithmEngine()" in src1
    assert "from gpurouter.arena_sdk import BoardOracle, BoardSnapshot" in src1
    assert "RouteResult" in src1 and "TrackSeg" in src1 and "ViaInst" in src1
    assert "emit_iteration" in src1
    for banned in ("gpurouter.engine", "gpurouter.gpu", "kernels", "import socket",
                   "import requests", "urllib.request"):
        assert banned not in src1, banned
    # Two different ids -> different sources.
    assert render_engine_source("other-algo") != src1


@pytest.mark.parametrize("bad", ["", "  ", "has space", "bad/name", "-leading",
                                 "a" * 65, "semi;colon", "quote\"x"])
def test_validate_engine_id_rejects_bad_names(bad) -> None:
    with pytest.raises(ValueError):
        validate_engine_id(bad)


@pytest.mark.parametrize("good", ["my-algo", "team_algo.v2", "A1", "x" * 64])
def test_validate_engine_id_accepts_good_names(good) -> None:
    assert validate_engine_id(good) == good


def test_default_engine_id_derivation() -> None:
    assert default_engine_id(Path("/tmp/My Algo v2")) == "My-Algo-v2"
    assert default_engine_id(Path("/tmp/---")) == "my-algo"
    assert len(default_engine_id(Path("/tmp/" + "x" * 80))) <= 64


def test_scaffold_writes_files_and_refuses_overwrite(tmp_path) -> None:
    target = tmp_path / "algo_one"
    result = scaffold_algorithm(target, name="algo-one")
    assert result["engine_id"] == "algo-one"
    assert result["schema"] == "gpurouter.arena_sdk.scaffold/1"
    engine_path = target / "engine.py"
    readme_path = target / "README.md"
    assert engine_path.is_file() and readme_path.is_file()
    assert result["files"] == [str(engine_path.resolve()), str(readme_path.resolve())]
    assert result["overwritten"] is False
    assert "arena bench --engine algo-one --suite smoke --json" in readme_path.read_text(encoding="utf-8")

    # Second run without --force must refuse and keep the original bytes.
    original = engine_path.read_bytes()
    with pytest.raises(ValueError, match="refusing to overwrite"):
        scaffold_algorithm(target, name="algo-one")
    assert engine_path.read_bytes() == original

    # With force it overwrites.
    result2 = scaffold_algorithm(target, name="algo-two", force=True)
    assert result2["overwritten"] is True
    assert 'ENGINE_ID = "algo-two"' in engine_path.read_text(encoding="utf-8")


def test_scaffold_default_name_and_invalid_name(tmp_path) -> None:
    target = tmp_path / "dir_named_algo"
    result = scaffold_algorithm(target)
    assert result["engine_id"] == "dir_named_algo"
    with pytest.raises(ValueError):
        scaffold_algorithm(tmp_path / "x", name="bad name")


def test_scaffold_rejects_file_as_target(tmp_path) -> None:
    target = tmp_path / "afile"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        scaffold_algorithm(target)


# --------------------------------------------------------------------------- #
# 2. generated plugin satisfies the public plugin contract
# --------------------------------------------------------------------------- #

def test_generated_plugin_is_a_valid_engine_plugin(tmp_path) -> None:
    from gpurouter.core.plugin_bus import validate_engine_plugin

    scaffold_algorithm(tmp_path / "contract_algo", name="contract-algo")
    sys.path.insert(0, str(tmp_path))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "gpurouter_scaffold_contract_algo", tmp_path / "contract_algo" / "engine.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plugin = module.PLUGIN
        assert validate_engine_plugin(plugin) is None
        assert plugin.engine_id == "contract-algo"
        assert plugin.is_closed_binary is False
        assert plugin.requires_gpu is False
        descriptor = algorithm_descriptor(plugin)
        assert descriptor["schema"] == ALGORITHM_CONTRACT_SCHEMA
        assert descriptor["is_closed_binary"] is False
        assert descriptor["offline"] is True
        assert descriptor["inputs"] == ["BoardSnapshot", "BoardOracle"]
    finally:
        sys.path.remove(str(tmp_path))


def test_algorithm_descriptor_rejects_closed_and_incomplete() -> None:
    class Closed:
        engine_id = "closed"
        display_name = "Closed"
        author = "a"
        version = "1"
        requires_gpu = True
        is_closed_binary = True

        def route(self, board, constraints, config, bus):
            return None

    with pytest.raises(ValueError, match="is_closed_binary"):
        algorithm_descriptor(Closed())

    class Incomplete:
        engine_id = "x"

    with pytest.raises(ValueError, match="missing required attribute"):
        algorithm_descriptor(Incomplete())


# --------------------------------------------------------------------------- #
# 3. end-to-end: scaffold -> arena bench --suite smoke --json
# --------------------------------------------------------------------------- #

def test_scaffold_passes_smoke_bench_end_to_end(tmp_path, monkeypatch) -> None:
    from benchmarks.arena.bench import BENCH_SCHEMA, SMOKE_CASES, run_bench

    target = tmp_path / "e2e_algo"
    scaffold_algorithm(target, name="e2e-algo")
    monkeypatch.setenv("GPURouter_ENGINES_DIR", str(target))

    scorecard, exit_code = run_bench("e2e-algo", tier="smoke")
    assert exit_code == 0
    assert scorecard["schema"] == BENCH_SCHEMA
    assert scorecard["engine_id"] == "e2e-algo"
    assert scorecard["cases"] == [name for name, _ in SMOKE_CASES]
    assert scorecard["gates"] == {
        "no_errors": True,
        "exact_drc_zero": True,
        "full_completion": True,
        "all_pass": True,
    }
    assert scorecard["failure_first_cause"] is None
    zero = {"clearance_error": 0, "connection_error": 0, "edge_clearance": 0}
    for entry in scorecard["results"]:
        assert entry["error"] == ""
        assert entry["drc"] == zero
        assert entry["completion_pct"] == 100.0
    # The via_layer_change scenario needs exactly one via.
    by_case = {r["case"]: r for r in scorecard["results"]}
    assert by_case["via_layer_change"]["via_count"] == 1
    assert by_case["obstacle_detour"]["corner_count"] >= 1
    # Baseline (built-in engine) also ran and passes.
    assert len(scorecard["baseline_results"]) == 5
    assert all(b["drc"] == zero for b in scorecard["baseline_results"])


# --------------------------------------------------------------------------- #
# 4. CLI wiring
# --------------------------------------------------------------------------- #

def test_cli_parser_arena_init_and_suite_alias() -> None:
    from gpurouter.cli import build_parser

    args = build_parser().parse_args(["arena", "init", "some-dir", "--name", "my-algo", "--json"])
    assert args.arena_cmd == "init"
    assert args.dir == "some-dir"
    assert args.name == "my-algo"
    assert args.json is True and args.force is False

    bench = build_parser().parse_args(["arena", "bench", "--engine", "x", "--suite", "fast", "--json"])
    assert bench.tier == "fast"
    bench2 = build_parser().parse_args(["arena", "bench", "--engine", "x", "--tier", "full"])
    assert bench2.tier == "full"
    bench3 = build_parser().parse_args(["arena", "bench", "--engine", "x"])
    assert bench3.tier == "smoke"


def test_cli_arena_init_json_and_text(tmp_path, capsys) -> None:
    from gpurouter.cli import build_parser, cmd_arena_init

    target = tmp_path / "cli_algo"
    args = build_parser().parse_args(["arena", "init", str(target), "--name", "cli-algo", "--json"])
    assert cmd_arena_init(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["engine_id"] == "cli-algo"
    assert (target / "engine.py").is_file()

    args = build_parser().parse_args(["arena", "init", str(target), "--name", "cli-algo"])
    assert cmd_arena_init(args) == 2
    assert "arena init 失败" in capsys.readouterr().out

    args = build_parser().parse_args(["arena", "init", str(target), "--name", "cli-algo", "--force"])
    assert cmd_arena_init(args) == 0
    assert "已生成算法脚手架" in capsys.readouterr().out


def test_cli_bench_suite_smoke_json_with_scaffold(tmp_path, capsys, monkeypatch) -> None:
    from gpurouter.cli import build_parser, cmd_arena_bench

    target = tmp_path / "cli_bench_algo"
    scaffold_algorithm(target, name="cli-bench-algo")
    monkeypatch.setenv("GPURouter_ENGINES_DIR", str(target))
    args = build_parser().parse_args([
        "arena", "bench", "--engine", "cli-bench-algo", "--suite", "smoke", "--json",
    ])
    code = cmd_arena_bench(args)
    assert code == 0
    card = json.loads(capsys.readouterr().out)
    assert card["gates"]["all_pass"] is True
    assert card["engine_id"] == "cli-bench-algo"


# --------------------------------------------------------------------------- #
# 5. JSON Schema documents
# --------------------------------------------------------------------------- #

def test_schema_files_exist_and_are_structurally_valid() -> None:
    assert schema_dir() == REPO / "schemas"
    for name in SCHEMA_FILES:
        assert schema_path(name).is_file(), name
    report = validate_schema_documents()
    assert report["ok"] is True, report["errors"]
    assert report["checked"] == list(SCHEMA_FILES)
    docs = load_all_schemas()
    assert set(docs) == set(SCHEMA_FILES)
    for name, doc in docs.items():
        assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    with pytest.raises(ValueError):
        schema_path("no_such.schema.json")


def test_schemas_validate_real_instances() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    Draft = jsonschema.Draft202012Validator
    for name in SCHEMA_FILES:
        Draft.check_schema(load_schema(name))

    # board_snapshot on a real public board (with keepouts + pours).
    snap = BoardSnapshot.from_board_file(str(BOARD_M2))
    errors = list(Draft(load_schema("board_snapshot.schema.json")).iter_errors(snap.to_dict()))
    assert errors == [], [e.message for e in errors[:3]]

    # drc_report on a real board (has violations).
    from gpurouter.io import load_easyeda_json

    board = load_easyeda_json(str(BOARD_RP2040))
    report = exact_drc_report(board, None)
    errors = list(Draft(load_schema("drc_report.schema.json")).iter_errors(report))
    assert errors == [], [e.message for e in errors[:3]]

    # algorithm_contract on the generated plugin descriptor.
    descriptor = algorithm_descriptor({
        "engine_id": "x", "display_name": "X", "author": "a", "version": "1",
        "requires_gpu": False, "is_closed_binary": False,
        "route": lambda *a, **k: None,
    })
    errors = list(Draft(load_schema("algorithm_contract.schema.json")).iter_errors(descriptor))
    assert errors == [], [e.message for e in errors[:3]]


def test_scorecard_schema_validates_real_bench_output(tmp_path, monkeypatch) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    from benchmarks.arena.bench import run_bench

    target = tmp_path / "schema_bench_algo"
    scaffold_algorithm(target, name="schema-bench-algo")
    monkeypatch.setenv("GPURouter_ENGINES_DIR", str(target))
    card, _ = run_bench("schema-bench-algo", tier="smoke")
    validator = jsonschema.Draft202012Validator(load_schema("scorecard.schema.json"))
    errors = list(validator.iter_errors(card))
    assert errors == [], [e.message for e in errors[:3]]

    # Error scorecard (unknown engine) is the second oneOf branch.
    err_card, code = run_bench("no-such-engine", tier="smoke")
    assert code == 2
    errors = list(validator.iter_errors(err_card))
    assert errors == [], [e.message for e in errors[:3]]


# --------------------------------------------------------------------------- #
# 6. docs and llms.txt
# --------------------------------------------------------------------------- #

def test_llms_txt_and_guide_present() -> None:
    llms = (REPO / "llms.txt").read_text(encoding="utf-8")
    guide = (REPO / "docs" / "AI_ALGORITHM_GUIDE.md").read_text(encoding="utf-8")
    for name in SCHEMA_FILES:
        assert name in llms
        assert name in guide
    for tool in ("inspect_board_snapshot", "query_board_oracle", "get_drc_report",
                 "run_arena_bench", "init_arena_algorithm"):
        assert tool in llms and tool in guide
    for text in ("arena init", "arena bench", "BoardSnapshot", "BoardOracle",
                 "exact_drc_report", "MITNC-1.0"):
        assert text in llms and text in guide
    # Public-contract only: no closed engine internals in the docs.
    for banned in ("gpurouter.engine", "gpurouter.gpu", "kernels.py", "h_pen", "v_pen",
                   "history_dev"):
        assert banned not in llms, banned
        assert banned not in guide, banned
