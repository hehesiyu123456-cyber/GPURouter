"""Optional BYOK LLM co-pilot for constraint generation (S3-2, 方案 B).

This plugin is the **only** place in the constraint pipeline that may touch the
network, and it is strictly opt-in: the offline path
(:mod:`gpurouter.io.constraint_loader`) never imports this module.

Implementation constraints (deliberate):
- Python standard library only (``urllib.request`` / ``json`` / ``socket`` /
  ``http.client``).  No ``requests`` / ``openai`` / ``httpx``.
- No retry loop: exactly one HTTP attempt per :meth:`LLMCopilot.request_constraints`.
- Hard call budget via ``max_calls_per_board``.
- The API key is never written to logs, warnings, or exception messages.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from ..core.constraints import ConstraintsSet, normalize_role
from ..core.ir import BoardIR

SUPPORTED_PROVIDERS = ("openai_compatible", "gemini")
DEFAULT_PROVIDER = "openai_compatible"

SCHEMA_CUSTOMER = "gpurouter.customer_constraints.v1"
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
ALLOWED_ROLES = (
    "signal",
    "power",
    "ground",
    "diff_pair",
    "clock",
    "analog",
    "switch_node",
    "analog_sensitive",
)

_SYSTEM_PROMPT = (
    "You are a senior PCB layout engineer assistant for an automated GPU router.\n"
    "You receive a compact netlist digest of a real board and must output a JSON "
    "constraint table that the router compiles into trace widths, parallel via "
    "arrays, clearance and repulsion fields.\n"
    "HARD RULES:\n"
    "1. Output ONLY a single JSON object. No markdown, no code fences, no prose.\n"
    "2. The object MUST follow this schema exactly:\n"
    '   {"schema": "gpurouter.customer_constraints.v1",\n'
    '    "mode": "llm_copilot_byok",\n'
    '    "description": "<short string>",\n'
    '    "board_defaults": {"copper_oz_outer": 1.0, "copper_oz_inner": 0.5,\n'
    '                       "ambient_temp_rise_c": 10.0, "default_signal_width_mil": 6.0,\n'
    '                       "default_clearance_mil": 6.0},\n'
    '    "net_rules": [ {...}, ... ]}\n'
    "3. Every element of net_rules MUST use only these keys:\n"
    "   net_pattern (string, fnmatch wildcard against the net names in the digest),\n"
    "   role (one of: " + ", ".join(ALLOWED_ROLES) + "),\n"
    "   max_current_a (number, Ampere),\n"
    "   max_ir_drop_mv (number, millivolt),\n"
    "   neck_width_mil, min_width_mil, extra_clearance_mil, repel_distance_mil,\n"
    "   max_skew_mil (numbers, mil),\n"
    "   target_z0_ohm (number, Ohm),\n"
    "   forbid_via_layer_change, use_plane_via (booleans),\n"
    "   repel_from_roles (array of role strings),\n"
    "   diff_partner (string, fnmatch wildcard of the partner net),\n"
    "   note (string, Chinese engineering remark).\n"
    "4. Use ONLY net names (or wildcards that match them) present in the digest. "
    "Never invent nets. If unsure about a net, omit it.\n"
    "5. Keep net_rules to at most 40 entries, ordered by electrical importance.\n"
    "6. Power / switch_node nets: give max_current_a and max_ir_drop_mv so the "
    "router can size copper per IPC-2221. switch_node must set "
    "forbid_via_layer_change=true. analog_sensitive must set repel_from_roles and "
    "repel_distance_mil. diff_pair must give target_z0_ohm, diff_partner and "
    "max_skew_mil. ground on a multilayer board should set use_plane_via=true.\n"
)


class LLMCopilotError(RuntimeError):
    """Any failure of the online BYOK path (config, network, HTTP, schema)."""


def _redact(text: str, secret: str) -> str:
    """Replace the API key with ``***`` so it can never leak into messages."""
    out = str(text)
    if secret:
        out = out.replace(secret, "***")
    return out


def offline_fallback() -> None:
    """Explicit declaration: the offline (方案 A) path never triggers a network call.

    ``gpurouter.io.constraint_loader`` and
    :func:`gpurouter.io.constraint_loader.load_customer_constraints` import only
    ``csv`` / ``json`` / ``fnmatch`` / ``os`` / ``re``; they never reference
    ``urllib`` / ``socket`` / ``http``.  Call this function from the CLI when the
    user selects offline mode so the intent is recorded in the call graph and the
    "zero network requests" guarantee is auditable.

    Returns:
        ``None``.  This function performs no I/O whatsoever.
    """
    return None


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Pull the first balanced JSON object out of a possibly chatty LLM reply.

    Handles ```json fences, leading/trailing prose, and nested braces.

    Args:
        text: Raw model output.

    Returns:
        The parsed JSON object.

    Raises:
        LLMCopilotError: No parseable JSON object could be recovered.
    """
    raw = str(text or "").strip()
    if not raw:
        raise LLMCopilotError("模型返回内容为空，无法解析约束 JSON")

    # 1) Strip markdown code fences (```json ... ``` / ``` ... ```).
    if "```" in raw:
        parts = raw.split("```")
        for chunk in parts:
            cand = chunk.strip()
            if cand.lower().startswith("json"):
                cand = cand[4:].strip()
            if cand.startswith("{"):
                raw = cand
                break

    # 2) Direct parse.
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass

    # 3) Balanced-brace scan from every '{' until one parses.
    for start in range(len(raw)):
        if raw[start] != "{":
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = raw[start : i + 1]
                    try:
                        obj = json.loads(snippet)
                    except (json.JSONDecodeError, ValueError):
                        break
                    if isinstance(obj, dict):
                        return obj
                    break
    raise LLMCopilotError("模型输出中找不到合法的 JSON 对象")


def _coerce_number(value: Any) -> Optional[float]:
    """Best-effort numeric coercion (``None`` when not numeric)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _coerce_bool(value: Any) -> Optional[bool]:
    """Best-effort boolean coercion (``None`` when not boolean-like)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ("true", "yes", "y", "1", "是"):
            return True
        if token in ("false", "no", "n", "0", "否"):
            return False
    return None


class LLMCopilot:
    """Minimal, dependency-free BYOK client that emits customer constraint tables.

    Args:
        base_url: API root, e.g. ``https://api.deepseek.com/v1`` or
            ``https://generativelanguage.googleapis.com/v1beta``.
        model: Model identifier, e.g. ``deepseek-chat`` / ``gemini-2.0-flash``.
        api_key: BYOK secret.  Never logged and never echoed in exceptions.
        provider: ``"openai_compatible"`` (OpenAI / DeepSeek / vLLM / Ollama) or
            ``"gemini"``.
        timeout_sec: Per-request socket timeout.
        max_calls_per_board: Hard budget of API calls for this instance.

    Raises:
        LLMCopilotError: Invalid provider / empty base_url / model / api_key.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        provider: str = DEFAULT_PROVIDER,
        timeout_sec: float = 60.0,
        max_calls_per_board: int = 3,
    ) -> None:
        prov = str(provider or DEFAULT_PROVIDER).strip().lower()
        if prov not in SUPPORTED_PROVIDERS:
            raise LLMCopilotError(
                f"不支持的 provider '{provider}'，可选: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        url = str(base_url or "").strip().rstrip("/")
        if not url:
            raise LLMCopilotError("base_url 不能为空")
        if not str(model or "").strip():
            raise LLMCopilotError("model 不能为空")
        if not str(api_key or "").strip():
            raise LLMCopilotError("api_key 未配置（BYOK 模式必须提供密钥）")

        self._base_url = url
        self._model = str(model).strip()
        self._api_key = str(api_key).strip()
        self._provider = prov
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._max_calls = max(1, int(max_calls_per_board))
        self._calls_used = 0

    # ------------------------------------------------------------------ #
    # Construction / introspection
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, path: str | os.PathLike) -> "LLMCopilot":
        """Build a client from a JSON config file.

        Recognized keys: ``base_url``, ``model``, ``api_key`` (or ``api_key_env``
        naming an environment variable), ``provider``, ``timeout_sec``,
        ``max_calls_per_board``.

        Args:
            path: Path to the JSON config.

        Returns:
            A configured :class:`LLMCopilot`.

        Raises:
            LLMCopilotError: Missing / unreadable / incomplete config.
        """
        cfg_path = os.fspath(path)
        if not os.path.isfile(cfg_path):
            raise LLMCopilotError(f"LLM 配置文件不存在: {cfg_path}")
        try:
            with open(cfg_path, "r", encoding="utf-8-sig") as fh:
                cfg = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise LLMCopilotError(f"LLM 配置文件读取失败: {cfg_path} ({type(exc).__name__})") from exc
        if not isinstance(cfg, dict):
            raise LLMCopilotError(f"LLM 配置文件顶层必须是对象: {cfg_path}")

        api_key = str(cfg.get("api_key", "") or "").strip()
        if not api_key:
            env_name = str(cfg.get("api_key_env", "") or "").strip()
            if env_name:
                api_key = str(os.environ.get(env_name, "") or "").strip()
        return cls(
            base_url=str(cfg.get("base_url", "") or ""),
            model=str(cfg.get("model", "") or ""),
            api_key=api_key,
            provider=str(cfg.get("provider", DEFAULT_PROVIDER) or DEFAULT_PROVIDER),
            timeout_sec=float(cfg.get("timeout_sec", 60.0) or 60.0),
            max_calls_per_board=int(cfg.get("max_calls_per_board", 3) or 3),
        )

    @property
    def calls_used(self) -> int:
        """Number of API calls already consumed (including failed attempts)."""
        return self._calls_used

    @property
    def max_calls_per_board(self) -> int:
        """Configured hard budget of API calls."""
        return self._max_calls

    @property
    def provider(self) -> str:
        """Configured provider token."""
        return self._provider

    @property
    def model(self) -> str:
        """Configured model identifier (the API key is intentionally not exposed)."""
        return self._model

    def __repr__(self) -> str:  # never leak the key
        return (
            f"LLMCopilot(provider={self._provider!r}, model={self._model!r}, "
            f"base_url={self._base_url!r}, calls={self._calls_used}/{self._max_calls})"
        )

    # ------------------------------------------------------------------ #
    # Digest
    # ------------------------------------------------------------------ #
    def build_netlist_digest(
        self,
        board: BoardIR,
        constraints: ConstraintsSet,
        max_chars: int = 6000,
    ) -> str:
        """Summarize the board + current constraints into a compact prompt payload.

        Args:
            board: Loaded board.
            constraints: Current (possibly board-default) constraint set.
            max_chars: Hard cap on the returned string length.

        Returns:
            A plain-text digest, truncated with a marker when necessary.
        """
        budget = max(200, int(max_chars))
        lines: List[str] = []
        rules = board.rules
        x0, y0, x1, y1 = board.bounds
        lines.append("## BOARD")
        lines.append(
            f"name={board.name} layers={board.num_layers} "
            f"size_mil=({x1 - x0:.0f} x {y1 - y0:.0f}) pads={len(board.pads)} "
            f"nets={len([n for n in board.nets if n])}"
        )
        stack = ", ".join(
            f"{ls.name}[{ls.kind},{ls.copper_oz}oz]" for ls in board.layers
        )
        lines.append(f"stackup: {stack}")
        lines.append(
            "rules: "
            f"track_default={rules.track_width_default}mil track_min={rules.track_width_min}mil "
            f"power_default={rules.power_width_default}mil clearance={rules.clearance_track_track}mil "
            f"via_drill={rules.via_drill_default}mil"
        )
        lines.append("")
        lines.append("## NETS (name | pads | role | target_width_mil | current_A | ir_drop_mV | z0 | partner)")
        for net_name in sorted(n for n in board.nets if n):
            nc = constraints.per_net.get(net_name) if constraints else None
            pad_cnt = len(board.nets.get(net_name, ()))
            if nc is None:
                lines.append(f"{net_name} | {pad_cnt} | signal | - | - | - | - | -")
                continue
            lines.append(
                f"{net_name} | {pad_cnt} | {normalize_role(nc.role)} | "
                f"{nc.target_width_mil:.1f} | {nc.current_rms_a:.2f} | "
                f"{nc.max_voltage_drop_v * 1000.0:.1f} | "
                f"{nc.target_z0_ohm:.0f} | {nc.diff_partner or '-'}"
            )
        lines.append("")
        lines.append("## HINTS")
        lines.append(
            "power/ground rails and DC-DC switch nodes need current + IR-drop; "
            "high-speed pairs need target_z0_ohm + diff_partner + max_skew_mil; "
            "feedback / high-impedance analog nodes are analog_sensitive and must "
            "repel switch_node copper."
        )
        digest = "\n".join(lines)
        if len(digest) > budget:
            digest = digest[: max(0, budget - 40)] + "\n...(truncated for prompt budget)"
        return digest

    # ------------------------------------------------------------------ #
    # HTTP
    # ------------------------------------------------------------------ #
    def _endpoint(self) -> str:
        """Return the fully-formed request URL for the configured provider."""
        if self._provider == "gemini":
            return f"{self._base_url}/models/{self._model}:generateContent?key={self._api_key}"
        return f"{self._base_url}/chat/completions"

    def _build_payload(self, digest: str) -> Dict[str, Any]:
        """Build the provider-specific JSON request body."""
        user_prompt = (
            "Here is the board digest. Produce the constraint JSON now.\n\n"
            f"{digest}\n\n"
            "Remember: output ONLY the JSON object, no explanation."
        )
        if self._provider == "gemini":
            return {
                "contents": [{"role": "user", "parts": [{"text": _SYSTEM_PROMPT + "\n" + user_prompt}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "stream": False,
        }

    def _http_post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST ``payload`` once and return the decoded JSON response body.

        Raises:
            LLMCopilotError: On any network error, timeout, non-200 status, or
                undecodable body.  The API key is redacted from every message.
        """
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._provider == "openai_compatible":
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                status = getattr(resp, "status", None)
                if status is None:
                    status = resp.getcode()
                raw = resp.read()
        except urllib.error.HTTPError as exc:  # non-2xx
            reason = _redact(str(getattr(exc, "reason", "")), self._api_key)
            raise LLMCopilotError(
                f"LLM API 返回 HTTP {exc.code}（provider={self._provider}, model={self._model}, "
                f"reason={reason}）"
            ) from None
        except (urllib.error.URLError, socket.timeout, TimeoutError, http.client.HTTPException, OSError) as exc:
            raise LLMCopilotError(
                f"LLM API 网络调用失败（provider={self._provider}, model={self._model}, "
                f"原因={type(exc).__name__}）"
            ) from None

        if int(status) != 200:
            raise LLMCopilotError(
                f"LLM API 返回非 200 状态码 {status}（provider={self._provider}, model={self._model}）"
            )
        try:
            decoded = json.loads(raw.decode("utf-8", errors="replace"))
        except (json.JSONDecodeError, ValueError):
            raise LLMCopilotError("LLM API 响应体不是合法 JSON") from None
        if not isinstance(decoded, dict):
            raise LLMCopilotError("LLM API 响应体顶层不是 JSON 对象")
        return decoded

    @staticmethod
    def _extract_message_text(resp: Dict[str, Any]) -> str:
        """Pull the assistant text out of an OpenAI-compatible or Gemini response."""
        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        return content
                    if isinstance(content, list):
                        parts = [
                            str(p.get("text", ""))
                            for p in content
                            if isinstance(p, dict) and p.get("text")
                        ]
                        joined = "".join(parts)
                        if joined.strip():
                            return joined
                text = first.get("text")
                if isinstance(text, str) and text.strip():
                    return text

        candidates = resp.get("candidates")
        if isinstance(candidates, list) and candidates:
            first_c = candidates[0]
            if isinstance(first_c, dict):
                content = first_c.get("content")
                if isinstance(content, dict):
                    parts = content.get("parts")
                    if isinstance(parts, list):
                        joined = "".join(
                            str(p.get("text", "")) for p in parts if isinstance(p, dict)
                        )
                        if joined.strip():
                            return joined

        raise LLMCopilotError("LLM API 响应中找不到模型输出文本（choices/candidates 缺失）")

    # ------------------------------------------------------------------ #
    # Schema validation
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_constraint_doc(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Validate + normalize a model reply into the exact template structure.

        Args:
            raw: Parsed JSON object produced by the model.

        Returns:
            A dict with exactly the keys of ``customer_constraints_template.json``.

        Raises:
            LLMCopilotError: ``net_rules`` missing / not a list, or no usable rule.
        """
        raw_rules = raw.get("net_rules")
        if raw_rules is None:
            raise LLMCopilotError("模型输出缺少 net_rules 数组")
        if not isinstance(raw_rules, list):
            raise LLMCopilotError("模型输出的 net_rules 必须是数组")

        rules: List[Dict[str, Any]] = []
        for idx, entry in enumerate(raw_rules, start=1):
            if not isinstance(entry, dict):
                continue
            pattern = str(entry.get("net_pattern", "") or "").strip()
            if not pattern or len(pattern) > 128:
                continue
            rule: Dict[str, Any] = {"net_pattern": pattern}
            role = str(entry.get("role", "") or "").strip().lower()
            if role:
                rule["role"] = role
            for num_key in (
                "max_current_a",
                "max_ir_drop_mv",
                "neck_width_mil",
                "min_width_mil",
                "extra_clearance_mil",
                "repel_distance_mil",
                "target_z0_ohm",
                "max_skew_mil",
            ):
                val = _coerce_number(entry.get(num_key))
                if val is not None:
                    rule[num_key] = val
            for bool_key in ("forbid_via_layer_change", "use_plane_via"):
                bval = _coerce_bool(entry.get(bool_key))
                if bval is not None:
                    rule[bool_key] = bval
            roles_val = entry.get("repel_from_roles")
            if isinstance(roles_val, (list, tuple)):
                cleaned = [str(r).strip().lower() for r in roles_val if str(r).strip()]
                if cleaned:
                    rule["repel_from_roles"] = cleaned
            partner = str(entry.get("diff_partner", "") or "").strip()
            if partner:
                rule["diff_partner"] = partner
            note = str(entry.get("note", "") or "").strip()
            if note:
                rule["note"] = note[:400]
            rules.append(rule)

        if not rules:
            raise LLMCopilotError("模型输出的 net_rules 中没有任何可用规则")

        board_defaults = raw.get("board_defaults")
        if not isinstance(board_defaults, dict):
            board_defaults = {}
        defaults: Dict[str, Any] = {
            "copper_oz_outer": _coerce_number(board_defaults.get("copper_oz_outer")) or 1.0,
            "copper_oz_inner": _coerce_number(board_defaults.get("copper_oz_inner")) or 0.5,
            "ambient_temp_rise_c": _coerce_number(board_defaults.get("ambient_temp_rise_c")) or 10.0,
            "default_signal_width_mil": _coerce_number(board_defaults.get("default_signal_width_mil")) or 6.0,
            "default_clearance_mil": _coerce_number(board_defaults.get("default_clearance_mil")) or 6.0,
        }
        description = str(raw.get("description", "") or "").strip()
        if not description:
            description = "由 LLM Copilot (BYOK) 自动生成的约束表，已通过 schema 校验。"
        return {
            "schema": SCHEMA_CUSTOMER,
            "mode": "llm_copilot_byok",
            "description": description,
            "board_defaults": defaults,
            "net_rules": rules,
        }

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def request_constraints(self, digest: str) -> dict:
        """Call the API exactly once and return a template-shaped constraint dict.

        Args:
            digest: Netlist digest from :meth:`build_netlist_digest`.

        Returns:
            A dict structurally identical to ``customer_constraints_template.json``.

        Raises:
            LLMCopilotError: Budget exhausted, network failure, HTTP error, or
                schema violation.  The API key is never included in the message.
        """
        if self._calls_used >= self._max_calls:
            raise LLMCopilotError(
                f"LLM 调用次数已达上限 {self._max_calls}（calls_used={self._calls_used}），拒绝继续调用"
            )
        self._calls_used += 1

        url = self._endpoint()
        payload = self._build_payload(str(digest or ""))
        resp = self._http_post_json(url, payload)
        text = self._extract_message_text(resp)
        parsed = _extract_json_object(text)
        return self._normalize_constraint_doc(parsed)

    def generate_constraints_file(
        self,
        board: BoardIR,
        constraints: ConstraintsSet,
        out_json_path: str | os.PathLike,
    ) -> str:
        """Digest -> API -> schema validation -> write JSON -> return the path.

        Args:
            board: Loaded board.
            constraints: Current constraint set (used for the digest).
            out_json_path: Destination path for the generated ``.json``.

        Returns:
            The absolute path of the written file (loadable by
            :func:`gpurouter.io.constraint_loader.load_customer_constraints`).

        Raises:
            LLMCopilotError: On any failure.  No file is written when the API
                call or validation fails.
        """
        digest = self.build_netlist_digest(board, constraints)
        doc = self.request_constraints(digest)

        out_path = os.fspath(out_json_path)
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(doc, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        except OSError as exc:
            raise LLMCopilotError(
                f"约束表落盘失败: {out_path} ({type(exc).__name__})"
            ) from None
        return os.path.abspath(out_path)
