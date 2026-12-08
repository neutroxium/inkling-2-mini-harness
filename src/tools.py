"""Minimal high-leverage toolset for ML/AI engineering and Systems Auditing."""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

from rag_kb import BM25KnowledgeBase

MAX_TOOL_OUTPUT = 6000
# Directory names that are never writable through `edit_file`, wherever they appear under the workspace.
PROTECTED_DIR_NAMES = frozenset({".git", ".venv", "venv", "__pycache__", ".hg", ".svn"})


def _same_or_under(p: Path, root: Path) -> bool:
    """`p` is `root` or inside it -- also by inode identity, so another spelling of the same directory on a
    case-insensitive volume (macOS APFS default) cannot dodge the case-sensitive PosixPath comparison."""
    if p == root or root in p.parents:
        return True
    try:
        rst = os.stat(root)
    except OSError:
        return False
    for q in (p, *p.parents):
        try:
            if os.path.samestat(rst, os.stat(q)):
                return True
        except OSError:
            continue
    return False


def _as_int(v: Any, default: Optional[int]) -> Optional[int]:
    """Coerce a model-supplied line number ("40", 40.0, None, "abc") to int without raising."""
    if v is None or isinstance(v, bool):
        return default
    try:
        return int(float(v)) if isinstance(v, (str, float)) else int(v)
    except (TypeError, ValueError, OverflowError):
        return default


def _clip(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 80
    return f"{text[:head]}\n\n... [truncated {len(text) - limit} chars] ...\n\n{text[-tail:]}"


class AuditToolkit:
    def __init__(
        self,
        workspace_root: Path,
        kb: BM25KnowledgeBase,
        python_exe: Optional[str] = None,
        allow_network: bool = True,
        protected_dirs: Optional[List[Path]] = None,
    ):
        self.workspace_root = Path(workspace_root).resolve()
        self.audit_roots: List[Path] = [self.workspace_root]
        # `edit_file` is confined to workspace_root MINUS these subtrees (+ PROTECTED_DIR_NAMES anywhere).
        self.protected_dirs: List[Path] = [self.workspace_root / "src"]
        for d in protected_dirs or []:
            pd = Path(d).resolve()
            if pd != self.workspace_root and pd not in self.protected_dirs:
                self.protected_dirs.append(pd)
        self.kb = kb
        self.python_exe = str(Path(python_exe).resolve()) if (python_exe and Path(python_exe).exists()) else sys.executable
        self.allow_network = allow_network
        self.scratchpad: Dict[str, str] = {}

    def add_audit_root(self, path: Path) -> Path:
        p = Path(path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Audit root does not exist: {p}")
        if p not in self.audit_roots:
            self.audit_roots.append(p)
        return p

    def _resolve_allowed_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute():
            p = (self.audit_roots[-1] / p).resolve()
        else:
            p = p.resolve()
        for root in self.audit_roots:
            try:
                p.relative_to(root)
                return p
            except ValueError:
                continue
        roots_str = ", ".join(str(r) for r in self.audit_roots)
        raise PermissionError(f"Path '{p}' is outside allowed audit roots: [{roots_str}]. Use /audit <dir> to add it.")

    def _resolve_writable_path(self, raw_path: str) -> Path:
        """Resolve an `edit_file` target. Writable ONLY inside workspace_root, never inside an added
        --audit-dir (read-only evidence), the harness `src/` tree, or .git/.venv-style directories."""
        p = Path(raw_path)
        p = (self.workspace_root / p).resolve() if not p.is_absolute() else p.resolve()
        try:
            rel = p.relative_to(self.workspace_root)
        except ValueError:
            raise PermissionError(
                f"edit_file refused: '{p}' is outside the writable workspace root '{self.workspace_root}'. "
                "Added --audit-dir roots are read-only."
            ) from None
        for root in self.audit_roots[1:]:
            if _same_or_under(p, root):
                raise PermissionError(f"edit_file refused: '{p}' is inside read-only audit root '{root}'.")
        for prot in self.protected_dirs:
            if _same_or_under(p, prot):
                raise PermissionError(f"edit_file refused: '{p}' is inside protected directory '{prot}'.")
        bad = [part for part in rel.parts[:-1] if part.lower() in PROTECTED_DIR_NAMES]
        if bad:
            raise PermissionError(f"edit_file refused: '{p}' is inside protected directory '{bad[0]}'.")
        return p

    def tool_schemas(self) -> List[Dict[str, Any]]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "python_exec",
                    "description": (
                        "Execute Python code (with numpy, torch, math, and the standard library) in a fresh subprocess. "
                        "Use this to verify math, Roofline/VRAM/FLOP formulas, tensor shapes, statistical CIs, "
                        "and code snippets before stating numbers."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Python code to run. Print final results."},
                            "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 20, max 60)."},
                        },
                        "required": ["code"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "kb_search",
                    "description": (
                        "Search the local 2025-2026 Frontier ML/AI & Systems Auditing knowledge base "
                        "(and any user-loaded docs) via BM25."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search keywords or technical terms."},
                            "top_k": {"type": "integer", "description": "Number of chunks to return (default 3, max 6)."},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a line-numbered slice of a file inside the allowed audit directories.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative or absolute path within audit roots."},
                            "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                            "end_line": {"type": "integer", "description": "1-based inclusive end line (default start+120)."},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": (
                        "Surgically replace an exact substring in a file inside the writable workspace root "
                        "(added --audit-dir roots, src/, .git/ and .venv/ are read-only). "
                        "For Python files, automatically runs an AST syntax check sensor and reports any SyntaxError immediately."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative (to workspace root) or absolute path inside the workspace."},
                            "old_text": {"type": "string", "description": "Exact existing text to replace (must match uniquely)."},
                            "new_text": {"type": "string", "description": "Replacement text."},
                        },
                        "required": ["path", "old_text", "new_text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_files",
                    "description": (
                        "Search for a regex/text pattern or list files inside the allowed audit directories "
                        "(skips .git, .venv, __pycache__, build)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Regex pattern to grep for (omit to list files)."},
                            "directory": {"type": "string", "description": "Optional subdir to scope search (default active audit root)."},
                            "max_matches": {"type": "integer", "description": "Max matches to return (default 40)."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "scratchpad",
                    "description": (
                        "Store or retrieve structured audit notes/findings so multi-step reasoning stays clean "
                        "without repeating failed hypotheses."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": ["set", "get", "list"]},
                            "key": {"type": "string", "description": "Note key (e.g. 'findings', 'vram_math')."},
                            "value": {"type": "string", "description": "Content to store (for action='set')."},
                        },
                        "required": ["action"],
                    },
                },
            },
        ]
        if self.allow_network:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "arxiv_search",
                        "description": (
                            "Query live arXiv API for recent 2025-2026 ML/AI papers by keyword or arXiv ID "
                            "(returns title, date, authors, arXiv ID, and abstract)."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Search query or arXiv ID like '2605.23872'."},
                                "max_results": {"type": "integer", "description": "Max papers (default 4, max 8)."},
                            },
                            "required": ["query"],
                        },
                    },
                }
            )
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "web_fetch",
                        "description": "Fetch plain text from a public https:// URL (docs, papers, READMEs, CVEs).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string", "description": "Public http(s) URL to fetch."},
                            },
                            "required": ["url"],
                        },
                    },
                }
            )
        return tools

    def execute(self, name: str, raw_args: str | Dict[str, Any]) -> str:
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return f"ERROR: invalid JSON arguments for {name}: {exc}"
        else:
            args = raw_args or {}

        try:
            if name == "python_exec":
                return self._python_exec(args.get("code", ""), int(args.get("timeout_s", 20)))
            elif name == "kb_search":
                return self._kb_search(args.get("query", ""), int(args.get("top_k", 3)))
            elif name == "read_file":
                return self._read_file(
                    args.get("path", ""),
                    _as_int(args.get("start_line"), 1),
                    _as_int(args.get("end_line"), None),
                )
            elif name == "edit_file":
                return self._edit_file(
                    args.get("path", ""),
                    args.get("old_text", ""),
                    args.get("new_text", ""),
                )
            elif name == "search_files":
                return self._search_files(
                    args.get("pattern"),
                    args.get("directory"),
                    int(args.get("max_matches", 40)),
                )
            elif name == "scratchpad":
                return self._scratchpad(args.get("action", "list"), args.get("key", ""), args.get("value", ""))
            elif name == "arxiv_search" and self.allow_network:
                return self._arxiv_search(args.get("query", ""), int(args.get("max_results", 4)))
            elif name == "web_fetch" and self.allow_network:
                return self._web_fetch(args.get("url", ""))
            return f"ERROR: unknown or disabled tool '{name}'"
        except Exception as exc:
            return f"ERROR ({name}): {type(exc).__name__}: {exc}"

    def _python_exec(self, code: str, timeout_s: int = 20, scratch_only: bool = False) -> str:
        if not code.strip():
            return "ERROR: empty code"
        timeout_s = max(1, min(timeout_s, 60))
        # Best-effort audit-hook guard (NOT a security boundary; bypassable from inside the snippet;
        # run untrusted work in a VM/container):
        # - Restricts writes to workspace_root + temp dir ONLY (added --audit-dir roots stay read-only)
        # - Blocks common process-spawn, registry, TCP socket, and out-of-root write/delete routes
        # - Filters common credential environment variables while keeping PATH intact
        allowed_write_roots = [] if scratch_only else [os.path.normcase(str(self.workspace_root.resolve()))]
        denied_write_roots = [os.path.normcase(str(d.resolve())) for d in (*self.protected_dirs, *self.audit_roots[1:])]
        wrapper = (
            "import ast, os, sys\n"
            "def _install_guard(roots_arg, deny_arg):\n"
            "    try:\n"
            "        import fcntl as _fcntl\n"
            "    except Exception:\n"
            "        _fcntl = None\n"
            "    allowed = tuple(os.path.normcase(os.path.realpath(p)) for p in roots_arg.split('|') if p)\n"
            "    denied = tuple(os.path.normcase(os.path.realpath(p)) for p in deny_arg.split('|') if p)\n"
            f"    prot_names = frozenset({sorted(PROTECTED_DIR_NAMES)!r})\n"
            "    write_flags = (getattr(os, 'O_WRONLY', 1) | getattr(os, 'O_RDWR', 2) | "
            "getattr(os, 'O_CREAT', 0) | getattr(os, 'O_APPEND', 0) | getattr(os, 'O_TRUNC', 0))\n"
            "    blocked = frozenset({'subprocess.Popen', 'os.system', 'os.spawn', 'os.posix_spawn', 'os.exec', "
            "'os.startfile', '_winapi.CreateProcess', 'socket.connect', 'socket.bind', "
            "'winreg.SetValue', 'winreg.DeleteKey', 'winreg.DeleteValue', 'winreg.CreateKey'})\n"
            "    def _fd_path(fd):\n"
            "        try:\n"
            "            return os.path.realpath(os.readlink(f'/proc/self/fd/{fd}'))\n"
            "        except Exception:\n"
            "            pass\n"
            "        if _fcntl is not None:\n"
            "            try:\n"
            "                buf = _fcntl.fcntl(fd, 50, b'\\x00' * 4096)\n"
            "                p = buf.split(b'\\x00', 1)[0]\n"
            "                if p:\n"
            "                    return os.path.realpath(os.fsdecode(p))\n"
            "            except Exception:\n"
            "                pass\n"
            "        return None\n"
            "    def _resolve(path, dir_fd=None):\n"
            "        p = os.fsdecode(path)\n"
            "        if isinstance(dir_fd, int) and dir_fd >= 0 and not os.path.isabs(p):\n"
            "            base = _fd_path(dir_fd)\n"
            "            if base is None:\n"
            "                return None\n"
            "            p = os.path.join(base, p)\n"
            "        return os.path.realpath(p)\n"
            "    def _ok(path, dir_fd=None):\n"
            "        try:\n"
            "            raw = _resolve(path, dir_fd)\n"
            "            if raw is None:\n"
            "                return False\n"
            "            rp = os.path.normcase(raw)\n"
            "        except Exception:\n"
            "            return False\n"
            "        if any(rp == d or rp.startswith(d + os.sep) for d in denied):\n"
            "            return False\n"
            "        for r in allowed:\n"
            "            if rp == r or rp.startswith(r + os.sep):\n"
            "                return not any(x.lower() in prot_names for x in rp[len(r):].split(os.sep)[:-1])\n"
            "        return False\n"
            "    def _guard(event, args):\n"
            "        if event in blocked:\n"
            "            raise PermissionError(f'Audit-hook guard blocked {event} inside python_exec')\n"
            "        if event == 'open' and len(args) >= 2:\n"
            "            mode = args[1]\n"
            "            flags = args[2] if len(args) >= 3 and isinstance(args[2], int) else 0\n"
            "            is_write = (isinstance(mode, str) and any(c in mode for c in ('w', 'a', 'x', '+'))) or "
            "(mode is None and bool(flags & write_flags))\n"
            "            if is_write and not _ok(args[0]):\n"
            "                raise PermissionError(f'Audit-hook guard blocked write outside allowed root: {args[0]}')\n"
            "        elif event in ('os.remove', 'os.unlink', 'os.rmdir', 'shutil.rmtree') and args:\n"
            "            dfd = args[1] if len(args) > 1 else None\n"
            "            if isinstance(args[0], (str, bytes, os.PathLike)) and not _ok(args[0], dfd):\n"
            "                raise PermissionError(f'Audit-hook guard blocked {event} outside allowed root: {args[0]}')\n"
            "        elif event in ('os.mkdir', 'os.chmod') and args:\n"
            "            dfd = args[2] if len(args) > 2 else None\n"
            "            if isinstance(args[0], (str, bytes, os.PathLike)) and not _ok(args[0], dfd):\n"
            "                raise PermissionError(f'Audit-hook guard blocked {event} outside allowed root: {args[0]}')\n"
            "        elif event == 'os.truncate' and args:\n"
            "            tgt = _fd_path(args[0]) if isinstance(args[0], int) and args[0] >= 0 else args[0]\n"
            "            if tgt is None or not _ok(tgt):\n"
            "                raise PermissionError(f'Audit-hook guard blocked {event} outside allowed root: {args[0]}')\n"
            "        elif event in ('os.rename', 'os.replace', 'os.link') and len(args) >= 2:\n"
            "            sfd = args[2] if len(args) > 2 else None\n"
            "            dfd = args[3] if len(args) > 3 else None\n"
            "            if isinstance(args[0], (str, bytes, os.PathLike)) and not _ok(args[0], sfd):\n"
            "                raise PermissionError(f'Audit-hook guard blocked {event} outside allowed root: {args[0]}')\n"
            "            if isinstance(args[1], (str, bytes, os.PathLike)) and not _ok(args[1], dfd):\n"
            "                raise PermissionError(f'Audit-hook guard blocked {event} outside allowed root: {args[1]}')\n"
            "        elif event == 'os.symlink' and len(args) >= 2:\n"
            "            dfd = args[2] if len(args) > 2 else None\n"
            "            if not isinstance(args[1], (str, bytes, os.PathLike)) or not _ok(args[1], dfd):\n"
            "                raise PermissionError(f'Audit-hook guard blocked {event} outside allowed root: {args[1]}')\n"
            "            dst_real = _resolve(args[1], dfd)\n"
            "            src_p = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else None\n"
            "            src_chk = os.path.join(os.path.dirname(dst_real), src_p) if (dst_real and src_p and not os.path.isabs(src_p)) else src_p\n"
            "            if src_chk is None or not _ok(src_chk):\n"
            "                raise PermissionError(f'Audit-hook guard blocked {event} outside allowed root: {args[0]}')\n"
            "    sys.addaudithook(_guard)\n"
            "src = open(sys.argv[1], 'r', encoding='utf-8').read()\n"
            "tree = ast.parse(src, filename='<python_exec>', mode='exec')\n"
            "_install_guard(sys.argv[2], sys.argv[3])\n"
            "del _install_guard\n"
            "sys.path.append(sys.argv[4])\n"  # workspace modules importable; stdlib/site-packages still win
            "ns = {'__name__': '__main__'}\n"
            "if tree.body and isinstance(tree.body[-1], ast.Expr):\n"
            "    last_expr = ast.Expression(tree.body.pop().value)\n"
            "    exec(compile(tree, '<python_exec>', 'exec'), ns)\n"
            "    val = eval(compile(last_expr, '<python_exec>', 'eval'), ns)\n"
            "    if val is not None:\n"
            "        print(repr(val))\n"
            "else:\n"
            "    exec(compile(tree, '<python_exec>', 'exec'), ns)\n"
        )
        secret_re = re.compile(
            r"(?:KEY|TOKEN|SECRET|PASS|AUTH|CREDENTIAL|DATABASE_URL|^AWS_|^GCP_|^AZURE_|(?:^|_)PAT(?:_|$))",
            re.IGNORECASE,
        )
        safe_env = {k: v for k, v in os.environ.items() if not secret_re.search(k)}
        safe_env["PYTHONIOENCODING"] = "utf-8"
        with tempfile.TemporaryDirectory(prefix="ml_harness_py_") as td:
            safe_env["TMP"] = safe_env["TEMP"] = safe_env["TMPDIR"] = str(Path(td).resolve())
            code_file = Path(td) / "snippet.py"
            code_file.write_text(code, encoding="utf-8")
            write_roots_arg = "|".join(allowed_write_roots + [os.path.normcase(str(Path(td).resolve()))])
            try:
                proc = subprocess.run(
                    [self.python_exe, "-I", "-X", "utf8", "-c", wrapper, str(code_file), write_roots_arg, "|".join(denied_write_roots),
                     str(self.audit_roots[-1])],
                    cwd=td if scratch_only else str(self.audit_roots[-1]),
                    stdin=subprocess.DEVNULL,  # input() raises EOFError instead of hanging until timeout
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    env=safe_env,
                )
            except subprocess.TimeoutExpired:
                return f"ERROR: python_exec timed out after {timeout_s}s"
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        parts = [f"exit_code={proc.returncode}"]
        if out:
            parts.append(f"STDOUT:\n{out}")
        if err:
            parts.append(f"STDERR:\n{err}")
        if not out and not err:
            parts.append("(no output)")
        return _clip("\n".join(parts))

    def _kb_search(self, query: str, top_k: int = 3) -> str:
        top_k = max(1, min(top_k, 6))
        hits = self.kb.search(query, top_k=top_k, min_score=0.2)
        if not hits:
            return "No matching KB chunks found."
        return _clip(self.kb.format_hits(hits, max_chars=4500))

    def _read_file(self, raw_path: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
        p = self._resolve_allowed_path(raw_path)
        if not p.is_file():
            return f"ERROR: not a file: {p}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, _as_int(start_line, 1) or 1)
        end_line = _as_int(end_line, None)
        end = min(len(lines), end_line if end_line is not None else start + 120)
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"FILE: {p} (lines {start}-{end} of {len(lines)})"
        return _clip(header + "\n" + "\n".join(numbered))

    def _edit_file(self, raw_path: str, old_text: str, new_text: str) -> str:
        import ast

        p = self._resolve_writable_path(raw_path)
        if not p.is_file():
            return f"ERROR: not a file: {p}"
        if not old_text:
            return "ERROR: old_text must be non-empty"
        try:
            # newline="" keeps CRLF/LF bytes exactly; strict UTF-8 refuses to corrupt non-UTF-8 files.
            with open(p, "r", encoding="utf-8", errors="strict", newline="") as f:
                content = f.read()
        except UnicodeDecodeError as exc:
            return f"ERROR: refusing to edit {p}: not valid UTF-8 ({exc.reason} at byte {exc.start})."
        count = content.count(old_text)
        if count == 0 and "\r\n" in content and "\n" in old_text and "\r\n" not in old_text:
            # Model sent LF text for a CRLF file: match and write with the file's own line endings.
            crlf_old = old_text.replace("\n", "\r\n")
            if content.count(crlf_old):
                old_text = crlf_old
                new_text = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
                count = content.count(old_text)
        if count == 0:
            return f"ERROR: old_text not found in {p}. Re-read the exact lines with read_file."
        if count > 1:
            return f"ERROR: old_text matched {count} times in {p}; include more surrounding context to make it unique."
        updated = content.replace(old_text, new_text, 1)
        try:
            # Encode BEFORE opening for write: an unencodable lone surrogate must never truncate the file.
            data = updated.encode("utf-8")
        except UnicodeEncodeError as exc:
            return f"ERROR: refusing to edit {p}: new_text is not encodable as UTF-8 ({exc.reason})."
        with open(p, "wb") as f:
            f.write(data)
        msg = f"OK: edited {p} ({len(content)} -> {len(updated)} chars)."
        if p.suffix.lower() == ".py":
            try:
                ast.parse(updated, filename=str(p))
                msg += " [syntax_sensor: PASS]"
            except SyntaxError as exc:
                msg += f" [syntax_sensor: FAIL line {exc.lineno}: {exc.msg}]"
        return msg

    def _search_files(self, pattern: Optional[str], directory: Optional[str], max_matches: int = 40) -> str:
        base = self._resolve_allowed_path(directory) if directory else self.audit_roots[-1]
        skip_dirs = {".git", ".venv", "__pycache__", "node_modules", "build", ".cache"}
        max_matches = max(1, min(max_matches, 100))

        def _inside(path) -> bool:  # same confinement as read_file (follows links, then checks roots)
            try:
                self._resolve_allowed_path(str(path))
                return True
            except (PermissionError, OSError):
                return False

        if not pattern:
            found = []
            for root, dirs, files in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in skip_dirs and _inside(os.path.join(root, d)))
                for fn in sorted(files):
                    if not _inside(os.path.join(root, fn)):
                        continue
                    rel = os.path.relpath(os.path.join(root, fn), base)
                    found.append(rel)
                    if len(found) >= max_matches:
                        return _clip(f"FILES under {base} (capped at {max_matches}):\n" + "\n".join(found))
            return _clip(f"FILES under {base} ({len(found)}):\n" + "\n".join(found))

        rx = re.compile(pattern, re.IGNORECASE)
        matches = []
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs and _inside(os.path.join(root, d)))
            for fn in sorted(files):
                fp = Path(root) / fn
                if not _inside(fp):
                    continue
                try:
                    if not fp.is_file() or fp.stat().st_size > 1_000_000:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), 1):
                    if rx.search(line):
                        rel = os.path.relpath(fp, base)
                        matches.append(f"{rel}:{idx}: {line.strip()[:160]}")
                        if len(matches) >= max_matches:
                            return _clip("\n".join(matches) + f"\n... (capped at {max_matches} matches)")
        return _clip("\n".join(matches)) if matches else f"No matches for /{pattern}/ under {base}"

    def _scratchpad(self, action: str, key: str, value: str) -> str:
        if action == "set":
            if not key:
                return "ERROR: key required"
            self.scratchpad[key] = value
            return f"Saved scratchpad['{key}'] ({len(value)} chars)."
        elif action == "get":
            return self.scratchpad.get(key, f"(no entry for '{key}')")
        else:
            if not self.scratchpad:
                return "(scratchpad empty)"
            return "\n".join(f"- {k}: {v[:200]}" for k, v in self.scratchpad.items())

    def _arxiv_search(self, query: str, max_results: int = 4) -> str:
        q = query.strip()
        if not q:
            return "ERROR: empty query"
        max_results = max(1, min(max_results, 8))
        # Direct arXiv ID detection
        if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", q):
            url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(q)}"
        else:
            enc = urllib.parse.quote(q)
            url = (
                f"https://export.arxiv.org/api/query?search_query=all:{enc}"
                f"&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
            )
        req = urllib.request.Request(url, headers={"User-Agent": "ml-audit-harness/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            xml_bytes = r.read()
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(xml_bytes)
        entries = root.findall("a:entry", ns)
        if not entries:
            return f"No arXiv results for '{q}'."
        blocks = []
        for e in entries[:max_results]:
            title = " ".join((e.findtext("a:title", "", ns) or "").split())
            pub = (e.findtext("a:published", "", ns) or "")[:10]
            aid = (e.findtext("a:id", "", ns) or "").split("/")[-1]
            authors = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:4]]
            summary = " ".join((e.findtext("a:summary", "", ns) or "").split())[:600]
            blocks.append(f"[{aid}] ({pub}) {title}\nAuthors: {', '.join(authors)}\nAbstract: {summary}")
        return _clip("\n\n".join(blocks))

    def _web_fetch(self, url: str) -> str:
        import http.client
        import ipaddress
        import socket

        cgnat_net = ipaddress.ip_network("100.64.0.0/10")

        def _ip_blocked(ip) -> bool:
            if ip.version == 6 and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            return (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
                    or ip.is_unspecified or (ip.version == 4 and ip in cgnat_net))

        def _resolve_public(host, port):
            infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM) if host else []
            if not infos or any(_ip_blocked(ipaddress.ip_address(i[4][0].split("%")[0])) for i in infos):
                raise PermissionError(f"blocked non-public address for {host!r}")
            return infos

        def _pinned_connect(host, port, timeout):
            # The SAME resolution that is validated is the one we connect to (no DNS-rebinding window).
            last = None
            for fam, st, proto, _, sa in _resolve_public(host, port):
                s = socket.socket(fam, st, proto)
                if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    s.settimeout(timeout)
                try:
                    s.connect(sa)
                    return s
                except OSError as exc:
                    last = exc
                    s.close()
            raise last or OSError(f"cannot connect to {host!r}")

        class _PinnedHTTP(http.client.HTTPConnection):
            def connect(self):
                self.sock = _pinned_connect(self.host, self.port, self.timeout)

        class _PinnedHTTPS(http.client.HTTPSConnection):
            def connect(self):
                self.sock = self._context.wrap_socket(
                    _pinned_connect(self.host, self.port, self.timeout), server_hostname=self.host)

        class _HTTPH(urllib.request.HTTPHandler):
            def http_open(self, req):
                return self.do_open(_PinnedHTTP, req)

        class _HTTPSH(urllib.request.HTTPSHandler):
            def https_open(self, req):
                return self.do_open(_PinnedHTTPS, req, context=self._context)

        class _SafeRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                if urllib.parse.urlparse(newurl).scheme not in ("http", "https"):
                    raise ValueError(f"Blocked redirect target: {newurl}")
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        u = url.strip()
        parsed = urllib.parse.urlparse(u)
        if parsed.scheme not in ("http", "https"):
            return "ERROR: only http/https URLs allowed"
        try:
            _resolve_public((parsed.hostname or "").lower(), parsed.port)
        except (OSError, ValueError):
            return "ERROR: private/loopback/metadata/unresolvable addresses blocked"
        # ProxyHandler({}): an env proxy would re-resolve the host itself and bypass the check.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _HTTPH(), _HTTPSH(), _SafeRedirect())
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 ml-audit-harness/1.0"})
        try:
            with opener.open(req, timeout=15) as r:
                raw = r.read(250_000).decode("utf-8", errors="replace")
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError):
                return "ERROR: private/loopback/metadata/unresolvable addresses blocked"
            raise
        cleaned = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", raw, flags=re.S | re.I)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = html.unescape(cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return _clip(cleaned, limit=4500)
