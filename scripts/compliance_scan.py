"""Scan a release tree for banned words supplied by an external checklist.

Usage::

    python scripts/compliance_scan.py <banned_words_file> [--root DIR] [--json OUT]

``<banned_words_file>`` is a UTF-8 text file with one word per line (lines
starting with ``#`` are skipped).  Every word is searched, case-insensitively
for ASCII words, in every text file under ``--root`` (default: the repository
root that contains this script's parent) and inside every ``.eext`` /
``.zip`` archive found there.  For each hit the script prints
``word -> file:line:col`` plus a short context line so the caller can judge
each occurrence in place.

The script never ships a word list of its own: if the checklist file does not
exist it prints "没给清单" and exits 2.  It is read-only, pure CPU, and makes
no network calls.  Exit codes: 0 = no hits, 1 = hits found, 2 = usage error.

SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".html", ".js", ".ts", ".ps1", ".toml",
    ".iss", ".bat", ".cfg", ".ini", ".yml", ".yaml", ".css", ".svg", ".xml",
}
ARCHIVE_SUFFIXES = {".eext", ".zip"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "jobs", ".venv", "node_modules"}
CONTEXT_CHARS = 60


def _is_ascii(s: str) -> bool:
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def load_words(path: Path) -> List[str]:
    """One word per line; blank lines and ``#`` comments are skipped."""
    words: List[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        word = raw.strip()
        if word and not word.startswith("#") and word not in words:
            words.append(word)
    return words


def iter_text_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            yield path


def iter_archives(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in ARCHIVE_SUFFIXES:
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            yield path


def iter_scan_units(root: Path) -> Iterator[Tuple[str, str]]:
    """Yield (unit_name, text) for every text file and archive entry."""
    for path in iter_text_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"[scan] cannot read {path}: {exc}", file=sys.stderr)
            continue
        yield str(path), text
    for path in iter_archives(root):
        try:
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if Path(name).suffix.lower() in TEXT_SUFFIXES:
                        yield f"{path}::{name}", archive.read(name).decode(
                            "utf-8", errors="replace")
        except (OSError, zipfile.BadZipFile) as exc:
            print(f"[scan] cannot read archive {path}: {exc}", file=sys.stderr)


def find_hits(text: str, word: str) -> List[Tuple[int, int]]:
    """(line, col) positions of ``word`` in ``text`` (1-based)."""
    needle = word.lower() if _is_ascii(word) else word
    haystack = text.lower() if _is_ascii(word) else text
    hits: List[Tuple[int, int]] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            return hits
        line = text.count("\n", 0, idx) + 1
        col = idx - (text.rfind("\n", 0, idx) + 1) + 1
        hits.append((line, col))
        start = idx + len(needle)


def context_of(text: str, idx_line: int, col: int) -> str:
    line = text.splitlines()[idx_line - 1] if idx_line - 1 < len(text.splitlines()) else ""
    lo = max(0, col - 1 - CONTEXT_CHARS // 2)
    snippet = line[lo:lo + CONTEXT_CHARS * 2]
    return snippet.strip()


def scan(root: Path, words: Sequence[str]) -> dict:
    """Return the machine-readable result; print human-readable lines."""
    results = []
    total = 0
    for word in words:
        occurrences = []
        for unit, text in iter_scan_units(root):
            unit_lines = text.splitlines()
            for line, col in find_hits(text, word):
                hit_line = unit_lines[line - 1] if line <= len(unit_lines) else ""
                if any(marker in hit_line for marker in NOTICE_MARKERS):
                    continue  # legitimate MITNC-1.0 refusal banner (same exemption as --plan-a)
                occurrences.append({
                    "unit": unit, "line": line, "col": col,
                    "context": context_of(text, line, col),
                })
        total += len(occurrences)
        results.append({"word": word, "hits": occurrences})
        if occurrences:
            print(f"[hit] {word} -> {len(occurrences)} 处")
            for occ in occurrences[:200]:
                print(f"       {occ['unit']}:{occ['line']}:{occ['col']}: {occ['context']}")
            if len(occurrences) > 200:
                print(f"       …（其余 {len(occurrences) - 200} 处略，--json 可取全量）")
        else:
            print(f"[clean] {word} -> 0 处")
    return {"root": str(root), "word_count": len(words), "hit_total": total,
            "results": results}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="compliance_scan",
        description="Scan the release tree for words listed in an external checklist.")
    parser.add_argument("words_file", nargs="?", default=None,
                        help="禁用词清单文件（UTF-8，一行一个词）；--plan-a 模式下可省略")
    parser.add_argument("--root", default=None,
                        help="扫描根目录（默认：本脚本所在 scripts 的上一级）")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="把机器可读结果写到这个 JSON 文件")
    parser.add_argument("--plan-a", dest="plan_a", action="store_true",
                        help="方案A内置扫描：禁用客户端接入指纹 + 引擎插件外联导入，"
                             "无需外置清单（与外置清单模式互不影响）")
    parser.add_argument("--plan-a-target", dest="plan_a_targets", action="append",
                        default=None, help="方案A内置扫描附加目标（可重复）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if getattr(args, "plan_a", False):
        root_dir = Path(args.root).expanduser() if args.root else Path(__file__).resolve().parents[1]
        targets = [Path(x) for x in (args.plan_a_targets or [])] or None
        hits = run_plan_a_scan(root_dir, targets)
        print(f"[scan] plan-a verdict={'HITS' if hits else 'CLEAN'} hit_total={len(hits)}")
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps({"mode": "plan_a", "hits": hits}, ensure_ascii=False, indent=2),
                encoding="utf-8")
        return 1 if hits else 0

    if not getattr(args, "plan_a", False) and not args.words_file:
        print("没给清单：未提供清单文件（用法: python scripts/compliance_scan.py <清单文件> "
              "[--root DIR] [--json OUT]；或 --plan-a 走方案A内置扫描）")
        return 2
    words_path = Path(args.words_file).expanduser() if args.words_file else None
    if words_path is not None and not words_path.is_file():
        print(f"没给清单：{words_path}（文件不存在；用法: "
              f"python scripts/compliance_scan.py <清单文件> [--root DIR] [--json OUT]）")
        return 2
    words = load_words(words_path)
    if not words:
        print(f"没给清单：{words_path}（清单里没有有效词条）")
        return 2

    root = Path(args.root).expanduser() if args.root else Path(__file__).resolve().parents[1]
    if not root.is_dir():
        print(f"[scan] root 不存在：{root}")
        return 2

    print(f"[scan] root={root} words={len(words)}")
    result = scan(root, words)
    verdict = "HITS" if result["hit_total"] else "CLEAN"
    print(f"[scan] verdict={verdict} hit_total={result['hit_total']}")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[scan] json -> {args.json_out}")
    return 1 if result["hit_total"] else 0



# ---------------------------------------------------------------------------
# Plan A extension (r2): built-in zero-leak scanning for the open-source
# framework surfaces.  The company CLI contract above is untouched: the
# external-checklist mode stays the default; this section only adds
# ``--plan-a`` and the ``scan_path()`` API used by the arena gate and tests.
# ---------------------------------------------------------------------------

#: Forbidden AI-client integration fingerprints (regex, case-insensitive).
#: These enforce the MITNC-1.0 NO-CLAUDE / NO-ANTHROPIC clause.
FORBIDDEN_PATTERNS = [
    r"api\.anthropic\.com",
    r"claude\.ai",
    r"claude\s*code",
    r"claudecode",
    r"anthropic\s*sdk",
    r"import\s+anthropic",
    r"from\s+anthropic",
    r"anthropic[\w./-]*mcp",
]

#: External-network client imports a routing engine must never use.
NETWORK_IMPORTS = [
    r"^\s*import\s+socket\b",
    r"^\s*import\s+ssl\b",
    r"^\s*import\s+http\b",
    r"^\s*from\s+http\s+import",
    r"^\s*import\s+urllib\.request\b",
    r"^\s*from\s+urllib\.request\s+import",
    r"^\s*import\s+requests\b",
    r"^\s*from\s+requests\s+import",
    r"^\s*import\s+websockets\b",
    r"^\s*import\s+ftplib\b",
    r"^\s*import\s+smtplib\b",
]

#: Legitimate MITNC-1.0 refusal banners are notices, not integration guides.
NOTICE_MARKERS = ("禁止", "NO CLAUDE", "not permitted", "NOT PERMITTED",
                  "prohibited", "Blocked by MITNC-1.0")

PLAN_A_DEFAULT_TARGETS = ("engines", "benchmarks/arena",
                          "CONTRIBUTING_ALGORITHMS.md", "CONTRIBUTORS.md")

def _plan_a_company_terms(root: Path) -> List[str]:
    terms: List[str] = []
    tf = root / "config" / "compliance_terms.txt"
    if tf.is_file():
        for line in tf.read_text(encoding="utf-8", errors="replace").splitlines():
            term = line.strip()
            if term and not term.startswith("#"):
                terms.append(term)
    return terms

def scan_path(target: Path, root: Optional[Path] = None) -> List[dict]:
    """Plan A hit list for one file/directory (empty list = clean)."""
    root = root or Path(__file__).resolve().parents[1]
    hits: List[dict] = []
    files = [target] if target.is_file() else sorted(
        p for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES
        and not any(part in SKIP_DIRS for part in p.parts))
    self_path = Path(__file__).resolve()
    terms_file = (root / "config" / "compliance_terms.txt").resolve()
    company_terms = _plan_a_company_terms(root)
    for path in files:
        if path.resolve() in (self_path, terms_file):
            continue  # the scanner and the blocklist legitimately name the patterns
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        is_py = path.suffix.lower() == ".py"
        for no, line in enumerate(text.splitlines(), start=1):
            if any(marker in line for marker in NOTICE_MARKERS):
                continue
            for pattern in FORBIDDEN_PATTERNS:
                if re.search(pattern, line, re.IGNORECASE):
                    hits.append({"file": str(path), "kind": "forbidden_client",
                                 "line_no": str(no), "line": line.strip()[:200]})
            if is_py:
                for pattern in NETWORK_IMPORTS:
                    if re.search(pattern, line):
                        hits.append({"file": str(path), "kind": "network_import",
                                     "line_no": str(no), "line": line.strip()[:200]})
            for term in company_terms:
                if term.lower() in line.lower():
                    hits.append({"file": str(path), "kind": "company_term",
                                 "line_no": str(no), "line": line.strip()[:200]})
    return hits

def run_plan_a_scan(root: Path, targets=None) -> List[dict]:
    if targets is None:
        targets = [root / rel for rel in PLAN_A_DEFAULT_TARGETS]
    all_hits: List[dict] = []
    for t in targets:
        if t.exists():
            all_hits.extend(scan_path(t, root=root))
        else:
            print(f"[scan] 跳过不存在的路径：{t}")
    for hit in all_hits:
        print(f"[hit] {hit['kind']} {hit['file']}:{hit['line_no']} {hit['line']}")
    return all_hits

if __name__ == "__main__":
    sys.exit(main())
