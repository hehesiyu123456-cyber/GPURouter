"""Dual-mode customer constraint loader (S3-2, 方案 A / offline import).

Reads a customer-authored material / constraint table (``.csv`` or ``.json``) and
compiles it into a :class:`~gpurouter.core.constraints.ConstraintsSet`.

Design rules:
- **Never touches the network.**  This module imports only the Python standard
  library (``csv`` / ``json`` / ``fnmatch`` / ``os`` / ``re``).  The online path
  lives in :mod:`gpurouter.plugins.llm_copilot`.
- **Tolerant CSV parsing**: UTF-8 / UTF-8-BOM / GBK, blank lines, trailing
  spaces, mixed Chinese-English headers, arbitrary column order, unknown columns
  (recorded as warnings, never fatal).
- **Wildcards**: ``net_pattern`` and ``diff_partner`` are resolved with
  :func:`fnmatch.fnmatchcase` against the real net names on the board.
- Every unmatched rule and every unresolved partner produces a warning; nothing
  is silently dropped.
"""
from __future__ import annotations

import csv
import fnmatch
import io
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..core.constraints import (
    KNOWN_ROLES,
    ROLE_PRIORITY,
    ConstraintsSet,
    NetConstraint,
    normalize_role,
)
from ..core.ir import BoardIR

SCHEMA_CUSTOMER = "gpurouter.customer_constraints.v1"
SCHEMA_COMPILED = "gpurouter.compiled_constraints.v1"
ACCEPTED_SCHEMAS = (SCHEMA_CUSTOMER, SCHEMA_COMPILED)

#: Role-implied defaults, applied only for fields the customer left blank.
ROLE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "switch_node": {
        "forbid_via_layer_change": True,
        "extra_clearance_mil": 15.0,
    },
    "analog_sensitive": {
        "repel_from_roles": ("switch_node",),
        "repel_distance_mil": 30.0,
    },
    "diff_pair": {
        "max_skew_mil": 5.0,
    },
}

#: Canonical rule keys understood in the JSON ``net_rules[]`` objects.
JSON_RULE_KEYS = (
    "net_pattern",
    "role",
    "max_current_a",
    "max_ir_drop_mv",
    "neck_width_mil",
    "min_width_mil",
    "extra_clearance_mil",
    "forbid_via_layer_change",
    "repel_from_roles",
    "repel_distance_mil",
    "diff_partner",
    "target_z0_ohm",
    "max_skew_mil",
    "use_plane_via",
    "note",
)

#: Header alias table: normalized header text -> canonical rule key.
#: Matching order is (parenthesised token) -> (text outside parentheses) -> (whole cell),
#: then a longest-alias substring fallback.
_HEADER_ALIASES: Dict[str, str] = {
    # net name / wildcard
    "net": "net_pattern",
    "netname": "net_pattern",
    "net_name": "net_pattern",
    "netpattern": "net_pattern",
    "net_pattern": "net_pattern",
    "网络名": "net_pattern",
    "网络": "net_pattern",
    "网络名或通配符": "net_pattern",
    "网络名称": "net_pattern",
    # role
    "role": "role",
    "角色": "role",
    "网络角色": "role",
    # current
    "max_current_a": "max_current_a",
    "maxcurrent": "max_current_a",
    "current_a": "max_current_a",
    "current": "max_current_a",
    "最大电流": "max_current_a",
    "最大电流_a": "max_current_a",
    "电流": "max_current_a",
    # IR drop
    "max_ir_drop_mv": "max_ir_drop_mv",
    "maxirdrop": "max_ir_drop_mv",
    "ir_drop_mv": "max_ir_drop_mv",
    "irdrop": "max_ir_drop_mv",
    "压降": "max_ir_drop_mv",
    "允许压降": "max_ir_drop_mv",
    "允许压降_mv": "max_ir_drop_mv",
    # impedance
    "target_z0_ohm": "target_z0_ohm",
    "z0": "target_z0_ohm",
    "z0_ohm": "target_z0_ohm",
    "impedance": "target_z0_ohm",
    "阻抗": "target_z0_ohm",
    "目标阻抗": "target_z0_ohm",
    "目标阻抗_ohm": "target_z0_ohm",
    # diff partner
    "diff_partner": "diff_partner",
    "partner": "diff_partner",
    "diffpair": "diff_partner",
    "差分伙伴": "diff_partner",
    "差分伙伴网": "diff_partner",
    # plane via
    "use_plane_via": "use_plane_via",
    "planevia": "use_plane_via",
    "直连内电层": "use_plane_via",
    "直连内电层铺铜": "use_plane_via",
    "内电层铺铜": "use_plane_via",
    "铺铜": "use_plane_via",
    # forbid via layer change
    "forbid_via_layer_change": "forbid_via_layer_change",
    "forbidvialayerchange": "forbid_via_layer_change",
    "禁打孔换层": "forbid_via_layer_change",
    "禁止换层": "forbid_via_layer_change",
    "禁换层": "forbid_via_layer_change",
    # widths / clearance (optional, accepted in CSV too)
    "min_width_mil": "min_width_mil",
    "minwidth": "min_width_mil",
    "最小线宽": "min_width_mil",
    "最小线宽_mil": "min_width_mil",
    "neck_width_mil": "neck_width_mil",
    "neckwidth": "neck_width_mil",
    "缩颈线宽": "neck_width_mil",
    "缩颈线宽_mil": "neck_width_mil",
    "extra_clearance_mil": "extra_clearance_mil",
    "extraclearance": "extra_clearance_mil",
    "额外间距": "extra_clearance_mil",
    "额外间距_mil": "extra_clearance_mil",
    "repel_distance_mil": "repel_distance_mil",
    "repeldistance": "repel_distance_mil",
    "避让距离": "repel_distance_mil",
    "避让距离_mil": "repel_distance_mil",
    "repel_from_roles": "repel_from_roles",
    "repelroles": "repel_from_roles",
    "避让角色": "repel_from_roles",
    "max_skew_mil": "max_skew_mil",
    "maxskew": "max_skew_mil",
    "等长容差": "max_skew_mil",
    "等长容差_mil": "max_skew_mil",
    # note
    "note": "note",
    "remark": "note",
    "comment": "note",
    "备注": "note",
    "工程备注": "note",
}

#: Aliases sorted longest-first for the substring fallback (deterministic).
_ALIASES_BY_LENGTH: Tuple[Tuple[str, str], ...] = tuple(
    sorted(_HEADER_ALIASES.items(), key=lambda kv: (-len(kv[0]), kv[0]))
)

_EMPTY_TOKENS = frozenset({"", "-", "--", "n/a", "na", "none", "null", "nil", "/", "不适用", "无", "—"})
_TRUE_TOKENS = frozenset({"yes", "y", "true", "1", "on", "是", "√", "✓", "✔"})
_FALSE_TOKENS = frozenset({"no", "n", "false", "0", "off", "否", "✗", "×"})
_NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_PAREN_RE = re.compile(r"[\(（]([^\)）]*)[\)）]")


class ConstraintLoaderError(ValueError):
    """Raised for structurally unusable customer tables (bad JSON, no Net column)."""


@dataclass
class CustomerRule:
    """One normalized row / ``net_rules[]`` entry from a customer table."""

    net_pattern: str
    role: str = ""
    max_current_a: Optional[float] = None
    max_ir_drop_mv: Optional[float] = None
    target_z0_ohm: Optional[float] = None
    diff_partner: str = ""
    use_plane_via: Optional[bool] = None
    forbid_via_layer_change: Optional[bool] = None
    extra_clearance_mil: Optional[float] = None
    repel_from_roles: Tuple[str, ...] = ()
    repel_distance_mil: Optional[float] = None
    min_width_mil: Optional[float] = None
    neck_width_mil: Optional[float] = None
    max_skew_mil: Optional[float] = None
    note: str = ""
    origin: str = ""

    def provided_fields(self) -> Tuple[str, ...]:
        """Canonical keys the customer explicitly supplied (non-``None``)."""
        keys: List[str] = []
        for key in (
            "role",
            "max_current_a",
            "max_ir_drop_mv",
            "target_z0_ohm",
            "use_plane_via",
            "forbid_via_layer_change",
            "extra_clearance_mil",
            "repel_distance_mil",
            "min_width_mil",
            "neck_width_mil",
            "max_skew_mil",
        ):
            if getattr(self, key) is not None:
                keys.append(key)
        if self.diff_partner:
            keys.append("diff_partner")
        if self.repel_from_roles:
            keys.append("repel_from_roles")
        return tuple(keys)


# --------------------------------------------------------------------------- #
# Low-level value parsers
# --------------------------------------------------------------------------- #
def _norm_header(text: str) -> str:
    """Lowercase + strip all whitespace (incl. full-width space) from a header cell."""
    return re.sub(r"[\s\u3000]+", "", str(text or "")).lower()


def match_header_field(header: str) -> Optional[str]:
    """Map one raw CSV header cell onto a canonical rule key (or ``None``).

    Matching order: parenthesised token -> text outside parentheses -> whole cell
    -> longest-alias substring fallback.  Column order is never assumed.
    """
    raw = str(header or "").strip()
    if not raw:
        return None
    paren_token = ""
    outer = raw
    m = _PAREN_RE.search(raw)
    if m:
        paren_token = m.group(1).strip()
        outer = (raw[: m.start()] + raw[m.end():]).strip()
    for cand in (paren_token, outer, raw):
        if not cand:
            continue
        key = _norm_header(cand)
        if key in _HEADER_ALIASES:
            return _HEADER_ALIASES[key]
    joined = _norm_header(raw)
    for alias, canonical in _ALIASES_BY_LENGTH:
        if len(alias) >= 3 and alias in joined:
            return canonical
    return None


def _parse_float(raw: Any, field_name: str, origin: str, warnings: List[str]) -> Optional[float]:
    """Parse a numeric cell, tolerating units, blanks and locale decimals."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if val == val else None  # drop NaN
    text = str(raw).strip()
    if _norm_header(text) in _EMPTY_TOKENS:
        return None
    m = _NUMBER_RE.search(text.replace(",", ""))
    if not m:
        warnings.append(f"[{origin}] 字段 {field_name} 的值 '{text}' 无法解析为数字，已忽略")
        return None
    try:
        return float(m.group(0))
    except ValueError:  # pragma: no cover - regex guarantees a float literal
        warnings.append(f"[{origin}] 字段 {field_name} 的值 '{text}' 无法解析为数字，已忽略")
        return None


def _parse_bool(raw: Any, field_name: str, origin: str, warnings: List[str]) -> Optional[bool]:
    """Parse a yes/no style cell (English / Chinese / symbols)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = _norm_header(raw)
    if text in _EMPTY_TOKENS:
        return None
    if text in _TRUE_TOKENS:
        return True
    if text in _FALSE_TOKENS:
        return False
    warnings.append(f"[{origin}] 字段 {field_name} 的值 '{raw}' 无法解析为 yes/no，已忽略")
    return None


def _parse_str_list(raw: Any) -> Tuple[str, ...]:
    """Parse a role list from a JSON array or a comma / semicolon / space separated cell."""
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple, set)):
        items: Iterable[Any] = raw
    else:
        items = re.split(r"[,;、，；/|\s]+", str(raw))
    out: List[str] = []
    for item in items:
        token = str(item).strip().lower()
        if token and token not in _EMPTY_TOKENS and token not in out:
            out.append(token)
    return tuple(out)


def _read_text(path: str, warnings: List[str]) -> str:
    """Read a text file trying UTF-8(-BOM) first, then GBK, then latin-1."""
    with open(path, "rb") as fh:
        blob = fh.read()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return blob.decode(enc)
        except UnicodeDecodeError:
            continue
    warnings.append(f"文件 {os.path.basename(path)} 编码无法识别，已按 latin-1 强制解码")
    return blob.decode("latin-1", errors="replace")


# --------------------------------------------------------------------------- #
# CSV / JSON parsing
# --------------------------------------------------------------------------- #
def _parse_csv(text: str, origin: str, warnings: List[str]) -> List[CustomerRule]:
    """Parse a customer CSV table into normalized rules."""
    rows: List[List[str]] = []
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        for row in reader:
            if not row:
                continue
            if all(not str(c).strip() for c in row):
                continue
            first = str(row[0]).strip()
            if first.startswith("#"):
                continue
            rows.append([str(c).strip() for c in row])
    except csv.Error as exc:
        raise ConstraintLoaderError(f"{origin}: CSV 解析失败: {exc}") from exc

    if not rows:
        warnings.append(f"[{origin}] 文件为空或只有注释行，未载入任何规则")
        return []

    header_row = rows[0]
    col_map: Dict[int, str] = {}
    seen_fields: Dict[str, int] = {}
    for idx, cell in enumerate(header_row):
        canonical = match_header_field(cell)
        if canonical is None:
            warnings.append(f"[{origin}] 未知列 '{cell}' 已忽略")
            continue
        if canonical in seen_fields:
            warnings.append(f"[{origin}] 列 '{cell}' 与第 {seen_fields[canonical] + 1} 列重复映射到 {canonical}，已忽略")
            continue
        seen_fields[canonical] = idx
        col_map[idx] = canonical

    if "net_pattern" not in seen_fields:
        raise ConstraintLoaderError(
            f"{origin}: 表头缺少网络名列（需包含 Net / 网络名 关键字），实际表头: {header_row}"
        )

    rules: List[CustomerRule] = []
    for line_no, row in enumerate(rows[1:], start=2):
        values: Dict[str, str] = {}
        for idx, canonical in col_map.items():
            values[canonical] = row[idx] if idx < len(row) else ""
        pattern = values.get("net_pattern", "").strip()
        if not pattern:
            warnings.append(f"[{origin}] 第 {line_no} 行缺少网络名，已跳过")
            continue
        row_origin = f"{origin}:{line_no}"
        rules.append(_build_rule_from_mapping(values, pattern, row_origin, warnings))
    if not rules:
        warnings.append(f"[{origin}] 表头有效但没有任何数据行")
    return rules


def _build_rule_from_mapping(
    values: Dict[str, Any],
    pattern: str,
    origin: str,
    warnings: List[str],
) -> CustomerRule:
    """Build a :class:`CustomerRule` from a canonical-key -> raw-value mapping."""
    role_raw = str(values.get("role", "") or "").strip()
    role = normalize_role(role_raw) if role_raw else ""
    if role and role not in KNOWN_ROLES:
        warnings.append(f"[{origin}] 未知角色 '{role_raw}'，按 signal 处理")
        role = "signal"
    return CustomerRule(
        net_pattern=pattern,
        role=role,
        max_current_a=_parse_float(values.get("max_current_a"), "max_current_a", origin, warnings),
        max_ir_drop_mv=_parse_float(values.get("max_ir_drop_mv"), "max_ir_drop_mv", origin, warnings),
        target_z0_ohm=_parse_float(values.get("target_z0_ohm"), "target_z0_ohm", origin, warnings),
        diff_partner=str(values.get("diff_partner", "") or "").strip(),
        use_plane_via=_parse_bool(values.get("use_plane_via"), "use_plane_via", origin, warnings),
        forbid_via_layer_change=_parse_bool(
            values.get("forbid_via_layer_change"), "forbid_via_layer_change", origin, warnings
        ),
        extra_clearance_mil=_parse_float(
            values.get("extra_clearance_mil"), "extra_clearance_mil", origin, warnings
        ),
        repel_from_roles=_parse_str_list(values.get("repel_from_roles")),
        repel_distance_mil=_parse_float(
            values.get("repel_distance_mil"), "repel_distance_mil", origin, warnings
        ),
        min_width_mil=_parse_float(values.get("min_width_mil"), "min_width_mil", origin, warnings),
        neck_width_mil=_parse_float(values.get("neck_width_mil"), "neck_width_mil", origin, warnings),
        max_skew_mil=_parse_float(values.get("max_skew_mil"), "max_skew_mil", origin, warnings),
        note=str(values.get("note", "") or "").strip(),
        origin=origin,
    )


def _parse_json(text: str, origin: str, warnings: List[str]) -> List[CustomerRule]:
    """Parse a ``gpurouter.customer_constraints.v1`` JSON document into rules."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConstraintLoaderError(f"{origin}: JSON 解析失败: {exc}") from exc
    if not isinstance(data, dict):
        raise ConstraintLoaderError(f"{origin}: JSON 顶层必须是对象，实际为 {type(data).__name__}")

    schema = str(data.get("schema", "") or "").strip()
    if not schema:
        warnings.append(f"[{origin}] 缺少 schema 字段，按 {SCHEMA_CUSTOMER} 解析")
    elif schema not in ACCEPTED_SCHEMAS:
        warnings.append(f"[{origin}] 未知 schema '{schema}'，按 {SCHEMA_CUSTOMER} 解析")

    raw_rules = data.get("net_rules")
    if raw_rules is None:
        raise ConstraintLoaderError(f"{origin}: 缺少 net_rules 数组")
    if not isinstance(raw_rules, list):
        raise ConstraintLoaderError(f"{origin}: net_rules 必须是数组，实际为 {type(raw_rules).__name__}")

    rules: List[CustomerRule] = []
    for idx, entry in enumerate(raw_rules, start=1):
        rule_origin = f"{origin}#net_rules[{idx}]"
        if not isinstance(entry, dict):
            warnings.append(f"[{rule_origin}] 条目不是对象，已跳过")
            continue
        for key in entry:
            if key not in JSON_RULE_KEYS:
                warnings.append(f"[{rule_origin}] 未知键 '{key}' 已忽略")
        pattern = str(entry.get("net_pattern", "") or "").strip()
        if not pattern:
            warnings.append(f"[{rule_origin}] 缺少 net_pattern，已跳过")
            continue
        rules.append(_build_rule_from_mapping(entry, pattern, rule_origin, warnings))
    if not rules:
        warnings.append(f"[{origin}] net_rules 为空，未载入任何规则")
    return rules


# --------------------------------------------------------------------------- #
# Wildcard resolution + application
# --------------------------------------------------------------------------- #
def match_nets(pattern: str, net_names: Sequence[str]) -> List[str]:
    """Return every board net name matching ``pattern`` (exact match wins first)."""
    pat = str(pattern or "").strip()
    if not pat:
        return []
    names = [n for n in net_names if n]
    if pat in names:
        return [pat]
    return [n for n in names if fnmatch.fnmatchcase(n, pat)]


def _pattern_stem(net: str, pattern: str) -> Optional[str]:
    """Return the text of ``net`` captured by the single ``*`` of ``pattern``.

    ``("USB2_DP", "USB*_DP")`` -> ``"2"``.  Returns ``None`` when the pattern has
    no (or several) ``*`` wildcards, or when ``net`` does not literally fit it.
    """
    pat = str(pattern or "")
    if pat.count("*") != 1:
        return None
    pre, suf = pat.split("*", 1)
    name = str(net or "")
    if not name.startswith(pre) or not name.endswith(suf):
        return None
    if len(name) < len(pre) + len(suf):
        return None
    return name[len(pre) : len(name) - len(suf)] if suf else name[len(pre) :]


def _resolve_partner(
    pattern: str,
    net_names: Sequence[str],
    owner: str,
    owner_pattern: str,
    origin: str,
    warnings: List[str],
) -> str:
    """Resolve a (possibly wildcard) ``diff_partner`` onto one real board net.

    When the partner wildcard hits several nets (e.g. ``USB*_DM`` on a board with
    ``USB1_DP`` / ``USB2_DP``), the wildcard stem captured from the owner net is
    re-injected into the partner pattern so ``USB2_DP`` pairs with ``USB2_DM``
    instead of an arbitrary first hit.
    """
    pat = str(pattern or "").strip()
    if not pat:
        return ""
    hits = [n for n in match_nets(pat, net_names) if n != owner]
    if not hits:
        warnings.append(f"[{origin}] 差分伙伴 '{pat}' 在板上找不到对应网络，已留空")
        return ""

    stem = _pattern_stem(owner, owner_pattern)
    if stem is not None and pat.count("*") == 1:
        pre, suf = pat.split("*", 1)
        cand = pre + stem + suf
        if cand != owner and cand in net_names:
            return cand

    if len(hits) > 1:
        warnings.append(f"[{origin}] 差分伙伴 '{pat}' 命中多个网络 {sorted(hits)}，取 {sorted(hits)[0]}")
    return sorted(hits)[0]


def _apply_rule(
    cs: ConstraintsSet,
    board: BoardIR,
    rule: CustomerRule,
    net_names: Sequence[str],
    warnings: List[str],
) -> int:
    """Apply one rule to every matching net.  Returns the number of nets touched."""
    hits = match_nets(rule.net_pattern, net_names)
    if not hits:
        warnings.append(f"[{rule.origin}] 规则 '{rule.net_pattern}' 未匹配到板上任何网络，已忽略")
        return 0

    defaults = ROLE_DEFAULTS.get(rule.role, {}) if rule.role else {}
    provided = set(rule.provided_fields())
    for net in hits:
        nc: NetConstraint = cs.per_net.get(net) or NetConstraint(net=net)
        cs.per_net[net] = nc
        if rule.role:
            nc.role = rule.role
            nc.priority = ROLE_PRIORITY.get(rule.role, nc.priority)
        if rule.max_current_a is not None:
            nc.current_rms_a = float(rule.max_current_a)
        if rule.max_ir_drop_mv is not None:
            # Customer tables use millivolts; the compiler works in volts.
            nc.max_voltage_drop_v = float(rule.max_ir_drop_mv) / 1000.0
        if rule.target_z0_ohm is not None:
            nc.target_z0_ohm = float(rule.target_z0_ohm)
        if rule.min_width_mil is not None:
            nc.min_width_mil = float(rule.min_width_mil)
        if rule.neck_width_mil is not None:
            nc.neck_width_mil = float(rule.neck_width_mil)
        if rule.extra_clearance_mil is not None:
            nc.extra_clearance_mil = float(rule.extra_clearance_mil)
        if rule.repel_distance_mil is not None:
            nc.repel_distance_mil = float(rule.repel_distance_mil)
        if rule.repel_from_roles:
            nc.repel_from_roles = tuple(rule.repel_from_roles)
        if rule.max_skew_mil is not None:
            nc.max_skew_mil = float(rule.max_skew_mil)
        if rule.use_plane_via is not None:
            nc.use_plane_via = bool(rule.use_plane_via)
        if rule.forbid_via_layer_change is not None:
            nc.forbid_via_layer_change = bool(rule.forbid_via_layer_change)
        if rule.note:
            nc.note = rule.note

        # Role-implied defaults only fill fields the customer left blank.
        for key, val in defaults.items():
            if key in provided:
                continue
            if key == "repel_from_roles":
                if not nc.repel_from_roles:
                    nc.repel_from_roles = tuple(val)
            elif key == "forbid_via_layer_change":
                if not nc.forbid_via_layer_change:
                    nc.forbid_via_layer_change = bool(val)
            elif key == "use_plane_via":
                if not nc.use_plane_via:
                    nc.use_plane_via = bool(val)
            elif key in ("extra_clearance_mil", "repel_distance_mil", "max_skew_mil"):
                if float(getattr(nc, key)) <= 0.0:
                    setattr(nc, key, float(val))

        partner = _resolve_partner(
            rule.diff_partner, net_names, net, rule.net_pattern, rule.origin, warnings
        )
        if partner:
            nc.diff_partner = partner
            pair_key = "DIFF:" + "::".join(sorted((net, partner)))
            nc.length_group = pair_key
        elif rule.diff_partner:
            # Explicit but unresolvable partner: warn (already emitted) and clear,
            # never silently keep a stale guess.
            nc.diff_partner = ""
            nc.length_group = ""
    return len(hits)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_customer_constraints(
    path: str | os.PathLike,
    board: BoardIR,
    base: Optional[ConstraintsSet] = None,
) -> ConstraintsSet:
    """Read a customer offline constraint table (``.csv`` or ``.json``) and compile it.

    Args:
        path: Path to the customer ``.csv`` / ``.json`` table.
        board: Loaded :class:`BoardIR`; net names and stack-up come from here.
        base: Optional pre-existing constraint set to extend.  When omitted a
            fresh set is built with :meth:`ConstraintsSet.from_board_defaults`.
            The passed instance is mutated in place (and returned).

    Returns:
        The compiled :class:`ConstraintsSet` with ``source`` set to
        ``customer:<basename>`` and ``warnings`` populated.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ConstraintLoaderError: structurally unusable table (bad JSON / no Net column).
    """
    file_path = os.fspath(path)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"客户约束表不存在: {file_path}")

    cs = base if base is not None else ConstraintsSet.from_board_defaults(board)
    if cs.warnings is None:  # defensive: tolerate hand-built instances
        cs.warnings = []
    warnings: List[str] = cs.warnings
    origin = os.path.basename(file_path)

    text = _read_text(file_path, warnings)
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".json":
        rules = _parse_json(text, origin, warnings)
    elif ext in (".csv", ".tsv", ".txt"):
        rules = _parse_csv(text, origin, warnings)
    else:
        stripped = text.lstrip()
        if stripped.startswith("{"):
            warnings.append(f"[{origin}] 未知扩展名 '{ext}'，按 JSON 解析")
            rules = _parse_json(text, origin, warnings)
        else:
            warnings.append(f"[{origin}] 未知扩展名 '{ext}'，按 CSV 解析")
            rules = _parse_csv(text, origin, warnings)

    net_names = [n for n in board.nets if n]
    applied = 0
    for rule in rules:
        applied += _apply_rule(cs, board, rule, net_names, warnings)

    cs.source = f"customer:{os.path.basename(file_path)}"
    cs.compile_electrical(board)
    if applied == 0:
        warnings.append(f"[{origin}] 没有任何规则命中板上网络，约束表未改变")
    return cs


def _rule_dict_from_constraint(nc: NetConstraint) -> Dict[str, Any]:
    """Render one compiled constraint back into the customer ``net_rules[]`` shape."""
    return {
        "net_pattern": nc.net,
        "role": normalize_role(nc.role),
        "max_current_a": round(float(nc.current_rms_a), 4) if nc.current_rms_a > 0.0 else None,
        "max_ir_drop_mv": round(float(nc.max_voltage_drop_v) * 1000.0, 4) if nc.max_voltage_drop_v > 0.0 else None,
        "neck_width_mil": round(float(nc.neck_width_mil), 3) if nc.neck_width_mil > 0.0 else None,
        "min_width_mil": round(float(nc.min_width_mil), 3) if nc.min_width_mil > 0.0 else None,
        "extra_clearance_mil": round(float(nc.extra_clearance_mil), 3) if nc.extra_clearance_mil > 0.0 else None,
        "forbid_via_layer_change": bool(nc.forbid_via_layer_change),
        "repel_from_roles": list(nc.repel_from_roles or ()),
        "repel_distance_mil": round(float(nc.repel_distance_mil), 3) if nc.repel_distance_mil > 0.0 else None,
        "diff_partner": nc.diff_partner or "",
        "target_z0_ohm": round(float(nc.target_z0_ohm), 3) if nc.target_z0_ohm > 0.0 else None,
        "max_skew_mil": round(float(nc.max_skew_mil), 3) if nc.max_skew_mil > 0.0 else None,
        "use_plane_via": bool(nc.use_plane_via),
        "note": nc.note or "",
    }


def _compiled_dict_from_constraint(nc: NetConstraint) -> Dict[str, Any]:
    """Render the fully compiled numeric result for auditing."""
    return {
        "role": normalize_role(nc.role),
        "priority": int(nc.priority),
        "target_width_mil": round(float(nc.target_width_mil), 3),
        "min_width_mil": round(float(nc.min_width_mil), 3),
        "neck_width_mil": round(float(nc.neck_width_mil), 3),
        "clearance_mil": round(float(nc.clearance_mil), 3),
        "effective_clearance_mil": round(float(nc.effective_clearance_mil), 3),
        "min_parallel_vias": int(nc.min_parallel_vias),
        "pour_instead_of_route": bool(nc.pour_instead_of_route),
        "current_rms_a": round(float(nc.current_rms_a), 4),
        "max_voltage_drop_v": round(float(nc.max_voltage_drop_v), 6),
        "target_z0_ohm": round(float(nc.target_z0_ohm), 3),
        "forbid_via_layer_change": bool(nc.forbid_via_layer_change),
        "repel_from_roles": list(nc.repel_from_roles or ()),
        "repel_distance_mil": round(float(nc.repel_distance_mil), 3),
        "use_plane_via": bool(nc.use_plane_via),
        "max_skew_mil": round(float(nc.max_skew_mil), 3),
        "diff_partner": nc.diff_partner or "",
        "length_group": nc.length_group or "",
    }


def export_constraints_json(cs: ConstraintsSet, path: str | os.PathLike) -> str:
    """Write the compiled constraint set to a JSON audit file.

    The emitted document carries a ``net_rules[]`` array in the exact
    ``gpurouter.customer_constraints.v1`` shape (with resolved, literal net
    names), so the audit file can be fed straight back into
    :func:`load_customer_constraints`.

    Args:
        cs: Compiled constraint set.
        path: Destination ``.json`` path (parent directories are created).

    Returns:
        The absolute path of the written file.
    """
    out_path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    ordered = [cs.per_net[k] for k in sorted(cs.per_net)]
    doc = {
        "schema": SCHEMA_COMPILED,
        "mode": "compiled_audit",
        "description": "由 gpurouter.io.constraint_loader 编译后的约束快照，可直接回灌 load_customer_constraints。",
        "source": cs.source,
        "warnings": list(cs.warnings or []),
        "board_defaults": {
            "pour_width_threshold_mil": round(float(cs.pour_width_threshold_mil), 3),
        },
        "net_rules": [_rule_dict_from_constraint(nc) for nc in ordered],
        "compiled": {nc.net: _compiled_dict_from_constraint(nc) for nc in ordered},
        "repel_pairs": [
            {"net": a, "repel_from": b, "min_distance_mil": d} for a, b, d in cs.repel_pairs()
        ],
    }
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return os.path.abspath(out_path)
