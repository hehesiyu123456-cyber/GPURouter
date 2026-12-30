"""v2.2 Wave 3: sidebar 中英双语 (I18N) acceptance tests.

Offline, CPU-only: parses ``gpurouter/web/sidebar.html`` directly (same
pattern as ``tests/test_s6_sidebar_plugin.py``).  No GPU, no network, no
external i18n library -- the dictionary ships as an inline JSON script tag
(``<script type="application/json" id="i18nDict">``) so both Python and the
page itself can parse it with the platform JSON parser.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess as _sp
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"

DICT_RE = re.compile(
    r'<script type="application/json" id="i18nDict">\s*(\{.*?\})\s*</script>', re.S)
CORE_RE = re.compile(r"/\* i18n-core-start \*/(.*?)/\* i18n-core-end \*/", re.S)


def _html() -> str:
    return SIDEBAR_HTML.read_text(encoding="utf-8")


def _dict() -> dict:
    m = DICT_RE.search(_html())
    assert m is not None, "i18nDict JSON block not found in sidebar.html"
    return json.loads(m.group(1))


# --- dictionary shape ------------------------------------------------------
def test_dict_has_zh_and_en_with_identical_key_sets() -> None:
    d = _dict()
    assert set(d.keys()) >= {"zh", "en"}
    assert set(d["zh"]) == set(d["en"]), "zh/en key sets must match exactly"
    assert len(d["zh"]) > 150, "the dictionary should cover the whole UI"


def test_dict_has_no_empty_values() -> None:
    d = _dict()
    for lang in ("zh", "en"):
        for key, val in d[lang].items():
            assert isinstance(val, str), f"{lang}.{key} must be a string"
            assert val.strip(), f"{lang}.{key} must not be empty"


def test_gauge_defs_labels_go_through_the_dict() -> None:
    """GAUGE_DEFS labels are dict keys and both languages have them (4 gauges kept)."""
    html = _html()
    d = _dict()
    assert "GAUGE_DEFS" in html
    for key in ("gauge.cpu", "gauge.ram", "gauge.gpu", "gauge.vramProc"):
        assert f'label: "{key}"' in html, f"GAUGE_DEFS must reference {key}"
        assert d["zh"][key].strip() and d["en"][key].strip()
    # no gauge was dropped by the i18n work
    for gkey in ('key: "cpu"', 'key: "ram"', 'key: "gpu"', 'key: "vram"'):
        assert gkey in html


def test_dynamic_strings_use_placeholders_not_concatenation() -> None:
    """Number-bearing copy goes through ts() templates with {placeholders}."""
    html = _html()
    for key in ("doneLine", "roundPart", "etaLeft", "awStats", "diffStats",
                "exactLine", "procPct", "updDownloading", "bnCoord"):
        assert key in html
        assert "{" in _dict()["zh"][key] and "{" in _dict()["en"][key]
    # the old hand-concatenated stage line is gone
    assert '"布线完成 · 用时 " +' not in html
    assert '" 条/秒" +' not in html


# --- toggle control + persistence ------------------------------------------
def test_lang_toggle_and_storage_are_wired() -> None:
    html = _html()
    # compact 中 / EN pill next to #collapseBtn in the titlebar
    lang_pos = html.index('id="langBtn"')
    collapse_pos = html.index('id="collapseBtn"')
    titlebar_pos = html.index('class="titlebar"')
    assert titlebar_pos < lang_pos < collapse_pos, "langBtn must sit beside collapseBtn in the titlebar"
    assert "中" in html[lang_pos:collapse_pos] and "EN" in html[lang_pos:collapse_pos]
    # persistence key + ?lang= override + zh default
    assert "gpurouter.lang" in html
    assert 'get("lang")' in html
    assert 'localStorage.setItem("gpurouter.lang"' in html
    # toggle flips the language without a reload
    assert 'setLang(LANG === "en" ? "zh" : "en")' in html


def test_default_zh_text_is_untouched_by_i18n_wiring() -> None:
    """The zh strings other suites assert on must still be present verbatim."""
    html = _html()
    for token in (
        "布线进度", "资源占用", "输出", "设置", "开始布线", "回写画布",
        "仅支持 NVIDIA 独立显卡", "禁止一切 Claude / Anthropic 接入", "AI / MCP 接入",
        "已复制", "画布定位", "已发送至嘉立创画布定位", "未连接嘉立创，已复制坐标",
        '<option value="low">低代价</option>',
        '<option value="balanced" selected>均衡</option>',
        '<option value="minimal">最少过孔</option>',
        "等待布线任务", "尚未布线", "确认清线？",
    ):
        assert token in html, token


def test_no_forbidden_brand_strings_and_lf_endings() -> None:
    raw = SIDEBAR_HTML.read_bytes()
    assert b"\r\n" not in raw, "sidebar.html must stay LF-only"
    html = raw.decode("utf-8")
    assert "Claude Code" not in html and "Claude Desktop" not in html
    assert "claude mcp add" not in html.lower()
    assert "<script" in html and "script src=" not in html.lower()


# --- lookup semantics, executed under Node like the S6.19 suites ------------
def _run_node(core: str, dict_json: str, tail: str, tmp_path: Path,
              location_search: str = "") -> str:
    js = (
        "const document = { querySelectorAll: () => [],"
        " documentElement: { setAttribute() {} }, title: '' };"
        "const location = { search: " + json.dumps(location_search) + " };"
        "const localStorage = { getItem: () => null, setItem() {} };"
        "const dictJson = " + json.dumps(dict_json) + ";"
        "const $ = () => ({ textContent: dictJson });"
        "const GAUGE_DEFS = []; const state = {}; const num = (v) => Number(v) || 0;"
        + core + "\n" + tail
    )
    # node -e fails on Windows (WinError 206: command line too long) once the
    # dict JSON is inlined, so the harness is written to a temp file instead.
    script = tmp_path / "i18n_probe.js"
    script.write_text(js, encoding="utf-8")
    proc = _sp.run(["node", str(script)], capture_output=True, text=True,
                   encoding="utf-8", errors="replace", timeout=15)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_lookup_fn_exists_and_falls_back_on_missing_keys(tmp_path: Path) -> None:
    if not shutil.which("node"):
        pytest.skip("node runtime not available")
    html = _html()
    core_m = CORE_RE.search(html)
    assert core_m is not None, "i18n core block not found in sidebar.html"
    dict_m = DICT_RE.search(html)
    out = _run_node(core_m.group(1), dict_m.group(1),
        'LANG = "en";'
        "const out = ["
        "  T('brandSub'),"                 # en dict value
        "  T('no.such.key'),"              # missing key -> key itself
        "  ts('清线', 'ripupText'),"        # en dict value via zh-first helper
        "  ts('确认清线？', 'no.such.key'),"  # missing key -> zh text fallback
        "  ts('{n} 个', 'no.such.key', { n: 3 }),"  # fallback still formats vars
        "];"
        "process.stdout.write(JSON.stringify(out));", tmp_path)
    brand_sub, missing, clear, confirm, count = json.loads(out)
    assert brand_sub == _dict()["en"]["brandSub"]
    assert missing == "no.such.key"
    assert clear == _dict()["en"]["ripupText"]
    assert confirm == "确认清线？"
    assert count == "3 个"


def test_lang_pref_defaults_to_zh_and_honours_url_param(tmp_path: Path) -> None:
    if not shutil.which("node"):
        pytest.skip("node runtime not available")
    html = _html()
    core_m = CORE_RE.search(html)
    dict_m = DICT_RE.search(html)
    # no param + no storage -> zh
    out = _run_node(core_m.group(1), dict_m.group(1),
                    "process.stdout.write(LANG);", tmp_path)
    assert out.strip() == "zh"
    # ?lang=en forces en for this one load
    out = _run_node(core_m.group(1), dict_m.group(1),
                    "process.stdout.write(LANG);", tmp_path,
                    location_search="?lang=en")
    assert out.strip() == "en"
