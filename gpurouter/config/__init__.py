"""Product-grade routing presets for GPURouter (v1.0).

The presets are declarative ``KEY=VALUE`` env files.  Applying a preset never
changes engine source, defaults or the three red-line locks; it only sets
``GPUROUTER_*`` process environment variables for the current run.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional

#: Stable preset names exposed by the CLI (`--preset`) and the UI panel.
#: ``reference`` is the literal baseline: no ``GPUROUTER_*`` variables are set,
#: so the default path is byte-for-byte identical to the reference builds.
PRESET_REFERENCE = "reference"
PRESET_HUMANLIKE = "humanlike"
PRESET_NAMES = (PRESET_REFERENCE, PRESET_HUMANLIKE)

#: v2.0 front-end default: stable humanlike + bus parallel ironing (总线平行熨烫).
DEFAULT_FRONTEND_PRESET = PRESET_HUMANLIKE

#: The one true preset file (``config/presets/humanlike.env``); the packaged
#: copy next to this module is kept byte-identical by the tests.
REPO_PRESETS_DIR = Path(__file__).resolve().parents[2] / "config" / "presets"
PKG_PRESETS_DIR = Path(__file__).resolve().parent / "presets"
REPO_PRESET_FILE = REPO_PRESETS_DIR / "humanlike.env"
PKG_PRESET_FILE = PKG_PRESETS_DIR / "humanlike.env"

#: Infrastructure variables that are not part of the routing-mode switch set
#: and must survive a preset application untouched (e.g. CPU-only backend).
INFRA_KEYS = frozenset(("GPUROUTER_BACKEND", "GPUROUTER_EEXT_PATH", "GPUROUTER_CONSOLE_LOG",
                        "GPUROUTER_REQUIRE_BETA_CODE", "GPUROUTER_BETA_CODE", "GPUROUTER_KEY",
                        "GPUROUTER_ASCII_ROOT", "GPUROUTER_PYTHON",
                        "GPUROUTER_IPC_WIDTH_SKIP_BOARDS",
                        "GPUROUTER_AUTO_VRAM_GUARD", "GPUROUTER_AUTO_VRAM_GUARD_FRACTION",
                        "GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", "GPUROUTER_AUTO_VRAM_GUARD_CAP_MB",
                        "GPUROUTER_IPC_ADAPTIVE_RELAX",
                        "GPUROUTER_V24_RUST_DRC", "GPUROUTER_V24_RUST_CORRIDOR"))

#: v2.4.0 verified default-ON acceleration switches injected at runtime
#: by UI server and CLI route entrypoints (callers can explicitly pass "0" / "shadow").
V23_DEFAULT_ON_ENV: Dict[str, str] = {
    "GPUROUTER_FAST_WAVEFRONT": "1",
    "GPUROUTER_FAST_RASTER": "1",
    "GPUROUTER_L2_PERSISTENT": "1",
    "GPUROUTER_V23_DEDUP_DRC": "1",
    "GPUROUTER_V23_NATIVE_HALO": "1",
    "GPUROUTER_V23_FAST_DEMAND": "1",
    "GPUROUTER_AUTO_VRAM_GUARD": "1",
    "GPUROUTER_V24_RUST_DRC": "1",
    "GPUROUTER_V24_RUST_CORRIDOR": "1",
}

V24_DEFAULT_ON_ENV: Dict[str, str] = V23_DEFAULT_ON_ENV

#: v2.3/v2.4 experimental switches that MUST stay OFF by default.
V23_DEFAULT_OFF_ENV: Dict[str, str] = {
    "GPUROUTER_V23_FAST_CPU3": "0",
    "GPUROUTER_V23_DIR_SMEM_CONE": "0",
    "GPUROUTER_V23_COLLAPSE_MICRO_STAIR": "0",
}

V24_DEFAULT_OFF_ENV: Dict[str, str] = V23_DEFAULT_OFF_ENV


def inject_v23_default_env(
    overrides: Optional[Dict[str, str]] = None,
    *,
    vram_limit_gb: Optional[int] = None,
    inherited_env: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Return a copy of ``overrides`` populated with v2.3 runtime defaults.

    Any key already present in ``overrides`` (or explicitly set in
    ``inherited_env``, e.g. ``GPUROUTER_FAST_WAVEFRONT=0``) wins over the
    default.  ``vram_limit_gb`` is clamped into ``[1, 124]`` (default ``6``).
    """
    out: Dict[str, str] = dict(overrides or {})
    src = inherited_env or {}
    for k, default_v in (*V23_DEFAULT_ON_ENV.items(), *V23_DEFAULT_OFF_ENV.items()):
        if k in out:
            continue
        if k in src and str(src[k]).strip() != "":
            out[k] = str(src[k]).strip()
        else:
            out[k] = default_v
    if vram_limit_gb is not None:
        gb = max(1, min(124, int(vram_limit_gb)))
        out["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"] = str(gb)
        out["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"] = str(gb * 1024)
    else:
        if "GPUROUTER_AUTO_VRAM_GUARD_CAP_GB" not in out:
            if "GPUROUTER_AUTO_VRAM_GUARD_CAP_GB" in src and str(src["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"]).strip() != "":
                gb_raw = src["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"]
                try:
                    gb = max(1, min(124, int(round(float(str(gb_raw).strip())))))
                except (TypeError, ValueError):
                    gb = 6
                out["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"] = str(gb)
            else:
                out["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"] = "6"
        if "GPUROUTER_AUTO_VRAM_GUARD_CAP_MB" not in out:
            if "GPUROUTER_AUTO_VRAM_GUARD_CAP_MB" in src and str(src["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"]).strip() != "":
                mb_raw = src["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"]
                try:
                    mb = max(1024, min(124 * 1024, int(round(float(str(mb_raw).strip())))))
                except (TypeError, ValueError):
                    mb = int(out["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"]) * 1024
                out["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"] = str(mb)
            else:
                try:
                    gb = max(1, min(124, int(round(float(out["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"])))))
                except (TypeError, ValueError):
                    gb = 6
                out["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"] = str(gb * 1024)
    return out


inject_v24_default_env = inject_v23_default_env

#: The complete P1 switch set.  P3 diagnostic / tuning switches are never
#: exported by a product preset.
HUMANLIKE_KEYS = (
    "GPUROUTER_TRUE_WIDTH",
    "GPUROUTER_AUTHOR_RULES",
    "GPUROUTER_NECK_BASE_6MIL",
    "GPUROUTER_SES_EXACT_VIA",
    "GPUROUTER_HR_ORDER",
    "GPUROUTER_HR_DIFF",
    "GPUROUTER_HR_BUNDLE",
    "GPUROUTER_FIX_TIER_PENALTY_RESTORE",
    "GPUROUTER_HR_TIME_BUDGET_SEC",
    "GPUROUTER_V2_BUS_IRON",
)


def preset_file(name: str = PRESET_HUMANLIKE) -> Path:
    """Return the declarative preset file for ``name``."""
    if name == PRESET_HUMANLIKE:
        return PKG_PRESET_FILE if PKG_PRESET_FILE.is_file() else REPO_PRESET_FILE
    if name == PRESET_REFERENCE:
        return REPO_PRESETS_DIR / "reference.env"
    raise ValueError(f"未知布线预设：{name!r}（仅支持 {', '.join(PRESET_NAMES)}）")


def parse_env_file(path: Path) -> Dict[str, str]:
    """Parse a ``KEY=VALUE`` preset file into a dict (``#`` comments, blank lines)."""
    out: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"预设文件 {path} 行格式非法：{raw!r}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key.startswith("GPUROUTER_"):
            raise ValueError(f"预设文件 {path} 含非 GPUROUTER_* 键：{key!r}")
        out[key] = value.strip()
    return out


def normalize_preset(name: Optional[str]) -> str:
    """Validate a preset name; ``None``/empty means the ``reference`` default."""
    if name is None or str(name).strip() == "":
        return PRESET_REFERENCE
    key = str(name).strip().lower()
    if key not in PRESET_NAMES:
        raise ValueError(f"未知布线预设：{name!r}（仅支持 {', '.join(PRESET_NAMES)}）")
    return key


def load_preset(name: str = PRESET_REFERENCE) -> Dict[str, str]:
    """Return the ``GPUROUTER_*`` switch snapshot for ``name``.

    ``reference`` returns ``{}`` (all switches unset).  ``humanlike`` loads the
    exact P1 set from ``config/presets/humanlike.env`` and rejects any P3
    diagnostic switch accidentally present in the file.
    """
    key = normalize_preset(name)
    if key == PRESET_REFERENCE:
        return {}
    values = parse_env_file(preset_file(key))
    extra = set(values) - set(HUMANLIKE_KEYS)
    if extra:
        raise ValueError(f"预设 {key} 含非 P1 开关：{', '.join(sorted(extra))}")
    return values


def preset_snapshot(env: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """Snapshot of all ``GPUROUTER_*`` variables currently in ``env``."""
    src = os.environ if env is None else env
    return {k: str(v) for k, v in sorted(src.items()) if k.startswith("GPUROUTER_")}


def apply_preset(
    name: str = PRESET_REFERENCE,
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    env: Optional[Dict[str, Any]] = None,
    clear_baseline: bool = True,
) -> Dict[str, str]:
    """Apply ``name`` (+ explicit ``overrides``) to ``env`` (default ``os.environ``).

    ``reference`` clears any inherited ``GPUROUTER_*`` variables so the default
    run stays byte-for-byte equivalent to the pristine reference path.  Only
    ``GPUROUTER_*`` keys are accepted in ``overrides``; ``None`` removes a key.
    Returns the effective ``GPUROUTER_*`` snapshot.
    """
    target = os.environ if env is None else env
    key = normalize_preset(name)
    values = load_preset(key)
    if overrides:
        for k, val in overrides.items():
            if not str(k).startswith("GPUROUTER_"):
                raise ValueError(f"开关覆盖仅支持 GPUROUTER_* 变量：{k!r}")
            if val is None:
                values.pop(str(k), None)
            else:
                values[str(k)] = str(val)
    if clear_baseline:
        for k in list(target):
            if str(k).startswith("GPUROUTER_") and str(k) not in INFRA_KEYS:
                del target[k]
    target.update(values)
    return preset_snapshot(target)


@contextlib.contextmanager
def scoped_preset(
    name: str = PRESET_REFERENCE,
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    env: Optional[Dict[str, Any]] = None,
) -> Iterator[Dict[str, str]]:
    """Temporarily apply a preset to ``env`` (or ``os.environ``), then restore."""
    target = os.environ if env is None else env
    saved = dict(target)
    try:
        yield apply_preset(name, overrides, env=target)
    finally:
        target.clear()
        target.update(saved)
