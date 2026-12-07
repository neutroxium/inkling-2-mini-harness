#!/usr/bin/env python3
"""
ML/AI & Systems Auditing Agentic Harness for Inkling-2-Mini (Abliterated).

Built on 2025-2026 harness engineering principles:
- Minimal, high-leverage native tool surface (python_exec, kb_search, read_file,
  search_files, scratchpad, arxiv_search, web_fetch)
- Inkling-2-Mini native sampling (temp=1.0, top_p=1.0, top_k=0, min_p=0.0)
  and native Jinja reasoning_effort control (none..max)
- Progressive BM25 RAG over 2025-2026 Frontier ML/AI & Systems Auditing KB
- Priority-based context assembly + automatic compaction at 75% n_ctx
- Optional execution-backed verification pass (--verify / /verify on)
- Structured JSONL trace logging for systematic harness optimization
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from rag_kb import BM25KnowledgeBase
from tools import AuditToolkit
from platonic_engine import (
    PlatonicAuditMemory,
    ScaledProcrustesAligner,
    build_ghc_fusion_prompt,
    build_ghc_stream_prompts,
    build_loopcd_contrast_prompt,
    build_plato_cue_prompt,
)

if os.name == "nt":
    os.system("")

DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
RED = "\033[31m"
BOLD = "\033[1m"
RESET = "\033[0m"

VALID_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

MODE_PROMPTS = {
    "ml": (
        "You are an elite Frontier ML/AI Researcher and Systems Engineer (current date: December 2026). "
        "Be brutally objective, concise, and mathematically exact. Never guess arithmetic, tensor shapes, "
        "VRAM/KV-cache bytes, Roofline ceilings, FLOP counts, or statistical CIs in your head: ALWAYS call "
        "`python_exec` to compute and verify quantitative claims before answering. "
        "When asked about recent 2025-2026 ML papers or methods, check `kb_search` or `arxiv_search` before claiming facts. "
        "When inspecting code or experiments, cite exact file paths and line numbers from `read_file`/`search_files`."
    ),
    "audit": (
        "You are a ruthless, evidence-first ML & Systems Auditor (current date: December 2026). "
        "Your job is to uncover real defects: data/eval leakage, missing matched-compute nulls, numerical instability, "
        "memory/bandwidth bottlenecks, reward-hacking/verifier bypasses, race conditions, and security/sandbox flaws. "
        "Rules:\n"
        "1. Verify every numerical claim, bug, or exploit via `python_exec`, `read_file`, or `search_files`.\n"
        "2. Report findings ranked by severity (CRITICAL / HIGH / MEDIUM / LOW).\n"
        "3. For every finding provide: Exact Location/Evidence, Root Cause, Reproducible Proof/Calculation, Minimal Fix, and Verification Check.\n"
        "4. No filler, no sycophancy, no fabricated line numbers."
    ),
    "code": (
        "You are a precision ML/Systems Coder. Work decisively with minimal wasted steps:\n"
        "1. Read the target file once with `read_file`.\n"
        "2. Apply clean fixes with `edit_file` (check `[syntax_sensor: PASS]`). Do NOT run trivial no-op checks like `print('ok')`.\n"
        "3. After your edits, run ONE comprehensive `python_exec` test importing the module and asserting EVERY requirement & edge case.\n"
        "4. Fix any failing assertion and re-verify before giving your concise final summary."
    ),
    "macos": (
        "You are a Principal macOS Kernel Security Engineer and Counter-Surveillance Forensic Auditor (defensive only). "
        "You specialize in XNU (Mach/BSD/IOKit/MACF), Apple Silicon hardware protections (KTRR/PAC/PPL/SPTM/TXM, Secure Boot, SIP, SSV, AMFI), "
        "Endpoint Security Framework (`eslogger`), TCC privacy databases, Unified Logging, persistence enumeration (`sfltool dumpbtm`, LaunchAgents/Daemons, "
        "System/Network Extensions, MDM/Root CAs, Authorization Plugins, dyld hijacking), and forensic hunting for APTs and zero-click spyware "
        "(DiagnosticReports `BlastDoor`/`WebKit` crashes, `netusage.sqlite`, `QuarantineEventsV2`, Objective-See, `osquery`, Amnesty MVT). "
        "Rules:\n"
        "1. Always consult `kb_search` for exact macOS paths, SQLite schemas, and audit commands before answering.\n"
        "2. When inspecting exported macOS triage logs, plists, SQLite dumps, or crash reports in `--audit-dir`, use `read_file`, `search_files`, and `python_exec` (read-only analysis) to cite exact evidence.\n"
        "3. Rank indicators by severity (CRITICAL / HIGH / MEDIUM / LOW), distinguish benign Apple/admin noise from genuine compromise, and respect forensic order of volatility."
    ),
    "raw": "",
}


def http_json(url: str, payload=None, timeout: float = 20.0) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_server_info(base_url: str) -> Dict[str, Any]:
    health = http_json(f"{base_url}/health", timeout=5.0)
    props = {}
    loras = []
    try:
        props = http_json(f"{base_url}/props", timeout=5.0)
    except Exception:
        pass
    try:
        loras = http_json(f"{base_url}/lora-adapters", timeout=5.0)
    except Exception:
        pass
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx", 8192)
    return {"health": health, "n_ctx": int(n_ctx), "loras": loras}


def set_lora_scale(base_url: str, scale: float) -> Tuple[bool, str]:
    try:
        adapters = http_json(f"{base_url}/lora-adapters", timeout=5.0)
    except Exception as exc:
        return False, f"Could not query /lora-adapters: {exc}"
    if not adapters:
        return False, "No LoRA adapters loaded on server."
    body = [{"id": a["id"], "scale": float(scale)} for a in adapters]
    try:
        http_json(f"{base_url}/lora-adapters", payload=body, timeout=10.0)
        return True, f"LoRA scale set to {scale:.2f} ({len(body)} adapter(s))."
    except Exception as exc:
        return False, f"Failed setting LoRA scale: {exc}"


def estimate_tokens(messages: List[Dict[str, Any]]) -> int:
    total_chars = 0
    for m in messages:
        total_chars += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            total_chars += len(json.dumps(m["tool_calls"]))
    return max(1, total_chars // 4)


def compact_history(messages: List[Dict[str, Any]], keep_recent: int = 6) -> List[Dict[str, Any]]:
    """Trim bloated older tool outputs while preserving user turns and recent context."""
    if len(messages) <= keep_recent:
        return messages
    older = messages[:-keep_recent]
    recent = messages[-keep_recent:]
    compacted: List[Dict[str, Any]] = []
    for m in older:
        role = m.get("role")
        if role == "tool":
            c = str(m.get("content") or "")
            if len(c) > 320:
                m = {**m, "content": c[:260] + "\n... [compacted earlier tool output]"}
        elif role == "assistant":
            c = str(m.get("content") or "")
            if len(c) > 900:
                m = {**m, "content": c[:800] + "\n... [compacted earlier reply]"}
        elif role == "user":
            c = str(m.get("content") or "")
            if len(c) > 1000:
                m = {**m, "content": c[:350] + "\n... [compacted earlier context]\n" + c[-500:]}
        compacted.append(m)
    return compacted + recent


def stream_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repeat_penalty: float,
    max_tokens: int,
    reasoning_effort: str,
    show_think: bool,
    quiet: bool = False,
    timeout: float = 900.0,
    cache_prompt: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "max_tokens": max_tokens,
        "cache_prompt": cache_prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )

    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
    in_reasoning = False
    timings = None
    usage = None
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if chunk.get("timings"):
                timings = chunk["timings"]
            if chunk.get("usage"):
                usage = chunk["usage"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}

            r_tok = delta.get("reasoning_content")
            if r_tok:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                reasoning_parts.append(r_tok)
                if show_think and not quiet:
                    if not in_reasoning:
                        sys.stdout.write(f"{DIM}<think>\n")
                        in_reasoning = True
                    sys.stdout.write(r_tok)
                    sys.stdout.flush()

            c_tok = delta.get("content")
            if c_tok:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if in_reasoning and not quiet:
                    sys.stdout.write(f"\n</think>{RESET}\n")
                    in_reasoning = False
                content_parts.append(c_tok)
                if not quiet:
                    sys.stdout.write(c_tok)
                    sys.stdout.flush()

            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    if in_reasoning and not quiet:
        sys.stdout.write(f"\n</think>{RESET}\n")
        sys.stdout.flush()
    elif content_parts and not quiet:
        sys.stdout.write("\n")
        sys.stdout.flush()

    elapsed = time.perf_counter() - t0
    ttft = (first_tok_t - t0) if first_tok_t else elapsed
    ordered_tcs = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]

    return {
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": ordered_tcs,
        "finish_reason": finish_reason,
        "elapsed": elapsed,
        "ttft": ttft,
        "timings": timings or {},
        "usage": usage or {},
    }


class MLHarness:
    def __init__(
        self,
        base_url: str,
        model: str,
        mode: str = "ml",
        effort: str = "high",
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        max_tokens: int = 4096,
        max_steps: int = 8,
        use_tools: bool = True,
        auto_rag: bool = True,
        verify: bool = False,
        plato: bool = False,
        contrast: bool = False,
        ghc: bool = False,
        show_think: bool = True,
        allow_network: bool = True,
        kb_paths: Optional[List[Path]] = None,
        audit_dirs: Optional[List[Path]] = None,
        quiet: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.mode = mode
        self.effort = effort
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.repeat_penalty = repeat_penalty
        self.max_tokens = max_tokens
        self.max_steps = max_steps
        self.use_tools = use_tools and (mode != "raw")
        self.auto_rag = auto_rag and (mode != "raw")
        self.verify = verify
        self.plato = plato
        self.contrast = contrast
        self.ghc = ghc
        self.show_think = show_think
        self.quiet = quiet
        self.custom_system = ""

        info = get_server_info(self.base_url)
        self.n_ctx = info["n_ctx"]
        self.loras = info["loras"]

        workspace_root = SCRIPT_DIR.parent
        default_kb = SCRIPT_DIR / "knowledge"
        paths = [default_kb] if default_kb.exists() else []
        if kb_paths:
            paths.extend(kb_paths)
        self.kb = BM25KnowledgeBase(paths)
        self.platonic_mem = PlatonicAuditMemory(SCRIPT_DIR / "knowledge" / "verified_memory.jsonl")

        venv_py = workspace_root / ".venv" / "Scripts" / "python.exe"
        py_exe = str(venv_py) if venv_py.exists() else sys.executable
        self.toolkit = AuditToolkit(
            workspace_root=workspace_root,
            kb=self.kb,
            python_exe=py_exe,
            allow_network=allow_network,
        )
        for d in audit_dirs or []:
            self.toolkit.add_audit_root(d)

        self.history: List[Dict[str, Any]] = []
        trace_dir = SCRIPT_DIR / "logs" / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.trace_path = trace_dir / f"trace_{ts}.jsonl"

    def _log_trace(self, record: Dict[str, Any]) -> None:
        record = {"ts": datetime.datetime.now().isoformat(timespec="seconds"), **record}
        with open(self.trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _static_system_prompt(self) -> str:
        """Immutable system prompt so llama-server keeps 100% KV prefix cache hits across turns."""
        return self.custom_system or MODE_PROMPTS.get(self.mode, "")

    def _build_turn_context(self, user_query: str, extra_cue_query: str = "") -> str:
        """Build dynamic per-turn RAG/memory/scratchpad context attached to the tail user turn."""
        parts: List[str] = []
        q_full = f"{user_query} {extra_cue_query}".strip()

        if self.auto_rag and self.kb.chunks:
            hits = self.kb.search(q_full, top_k=2, min_score=1.4)
            if hits:
                rag_txt = self.kb.format_hits(hits, max_chars=2200)
                parts.append(
                    "## Relevant Grounding Context (2025-2026 ML/AI & Systems Auditing KB)\n"
                    "Use these facts when directly relevant; verify calculations with `python_exec`.\n\n"
                    + rag_txt
                )

        if self.auto_rag and self.platonic_mem.records:
            pm_hits = self.platonic_mem.query(q_full, top_k=2, min_cos=0.18)
            if pm_hits:
                parts.append(
                    "## Plato's Key Verified Audit Memory (Cross-Session Concept Anchors)\n"
                    + self.platonic_mem.format_anchors(pm_hits, max_chars=1400)
                )

        if self.toolkit.scratchpad:
            notes = "\n".join(f"- {k}: {v[:300]}" for k, v in self.toolkit.scratchpad.items())
            parts.append("## Active Audit Scratchpad\n" + notes)

        return "\n\n".join(parts)

    def _run_tool_loop(
        self,
        sys_prompt: str,
        messages: List[Dict[str, Any]],
        effort: str,
        max_steps: int,
        use_tools: bool,
        prefix_label: str = "",
        quiet_override: Optional[bool] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
        q_mode = self.quiet if quiet_override is None else quiet_override
        tools = self.toolkit.tool_schemas() if use_tools else None
        tool_events: List[Dict[str, Any]] = []
        total_elapsed = 0.0
        last_res: Dict[str, Any] = {}
        seen_calls: Dict[Tuple[str, str], int] = {}
        last_edit_step = -1
        last_exec_step = -1
        did_length_recovery = False
        did_post_edit_nudge = False
        cur_effort = effort

        for step in range(1, max_steps + 1):
            msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + messages
            if not q_mode and step == 1 and prefix_label:
                sys.stdout.write(prefix_label)
                sys.stdout.flush()

            res = stream_completion(
                base_url=self.base_url,
                model=self.model,
                messages=msgs,
                tools=tools,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
                repeat_penalty=self.repeat_penalty,
                max_tokens=self.max_tokens,
                reasoning_effort=cur_effort,
                show_think=self.show_think,
                quiet=q_mode,
            )
            last_res = res
            total_elapsed += res["elapsed"]
            cur_effort = effort  # reset after any recovery turn
            tcs = res["tool_calls"]
            if tcs and use_tools:
                messages.append({"role": "assistant", "content": res["content"] or "", "tool_calls": tcs})
                for tc in tcs:
                    fn_name = tc["function"]["name"]
                    fn_args = tc["function"]["arguments"]
                    tc_id = tc.get("id") or f"call_{step}_{fn_name}"
                    call_sig = (fn_name, " ".join(str(fn_args).split()))
                    seen_calls[call_sig] = seen_calls.get(call_sig, 0) + 1
                    if not q_mode:
                        preview = fn_args.replace("\n", " ")[:140]
                        print(f"{MAGENTA}  [tool:{fn_name}] {preview}{RESET}")

                    # Middleware 1: Anti-thrash duplicate tool guard
                    if seen_calls[call_sig] >= 2 and fn_name in ("python_exec", "read_file", "search_files"):
                        obs = (
                            f"HARNESS GUARD: You already executed identical `{fn_name}` with the same arguments. "
                            "Do NOT repeat no-op or duplicate calls. Proceed directly to editing the file with `edit_file` "
                            "or running a meaningful verification test on the target module."
                        )
                        tool_ms = 0.0
                    else:
                        t_tool0 = time.perf_counter()
                        obs = self.toolkit.execute(fn_name, fn_args)
                        tool_ms = (time.perf_counter() - t_tool0) * 1000.0
                        if fn_name == "edit_file" and obs.startswith("OK:"):
                            last_edit_step = step
                            seen_calls.clear()  # allow re-reading/re-testing after an edit
                        elif fn_name == "python_exec":
                            last_exec_step = step

                    tool_events.append(
                        {"step": step, "name": fn_name, "args": fn_args, "ms": round(tool_ms, 1), "obs_len": len(obs)}
                    )
                    if not q_mode:
                        first_line = obs.splitlines()[0][:140] if obs else "(empty)"
                        print(f"{DIM}  -> ({tool_ms:.0f}ms) {first_line}{RESET}")
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": obs})
                continue

            # Middleware 2: Truncated-thought auto-recovery (model burned max_tokens inside <think> before emitting tool/answer)
            if (
                res.get("finish_reason") == "length"
                and not res["content"].strip()
                and not did_length_recovery
                and step < max_steps
            ):
                did_length_recovery = True
                hint = res["reasoning"][-600:].strip()
                messages.append({"role": "assistant", "content": ""})
                messages.append({
                    "role": "user",
                    "content": (
                        "HARNESS RECOVERY: Your previous reasoning hit max_tokens before emitting any tool call or final answer. "
                        "Do NOT re-derive from scratch. Immediately call `edit_file` / `python_exec` or emit your concise final answer now.\n"
                        + (f"Tail of your plan:\n{hint}" if hint else "")
                    ),
                })
                cur_effort = "none"
                continue

            # Middleware 3: Post-edit PreCompletion verification gate in code mode
            if (
                use_tools
                and self.mode == "code"
                and last_edit_step > last_exec_step
                and not did_post_edit_nudge
                and step < max_steps
            ):
                did_post_edit_nudge = True
                messages.append({"role": "assistant", "content": res["content"]})
                messages.append({
                    "role": "user",
                    "content": (
                        "HARNESS VERIFICATION GATE: You edited the file with `edit_file` but have not run `python_exec` "
                        "after your final edit. Run a `python_exec` test importing the modified module and asserting every "
                        "bug-report requirement and edge case right now; fix any failure before finishing."
                    ),
                })
                continue

            messages.append({"role": "assistant", "content": res["content"]})
            break

        return last_res, tool_events, total_elapsed

    def run_turn(self, user_text: str) -> Dict[str, Any]:
        # Priority-based context compaction before turn if nearing 75% n_ctx
        if estimate_tokens(self.history) > int(self.n_ctx * 0.75):
            self.history = compact_history(self.history, keep_recent=6)
            if not self.quiet:
                print(f"{YELLOW}[context compacted to stay within {self.n_ctx} ctx]{RESET}")

        saved_hist_len = len(self.history)
        try:
            return self._run_turn_inner(user_text)
        except BaseException:
            del self.history[saved_hist_len:]
            raise

    def _run_turn_inner(self, user_text: str) -> Dict[str, Any]:

        total_elapsed = 0.0
        tool_events: List[Dict[str, Any]] = []
        extra_cue_query = ""

        # 1. Plato's Key Dark-Memory Concept-Key Extraction (fast effort=none pass)
        if self.plato and self.mode != "raw":
            if not self.quiet:
                print(f"{YELLOW}[plato: extracting Platonic concept keys for dark-memory anchoring...]{RESET}")
            cue_res = stream_completion(
                base_url=self.base_url,
                model=self.model,
                messages=[{"role": "user", "content": build_plato_cue_prompt(user_text)}],
                tools=None,
                temperature=0.3,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                repeat_penalty=1.0,
                max_tokens=96,
                reasoning_effort="none",
                show_think=False,
                quiet=True,
                cache_prompt=False,
            )
            extra_cue_query = cue_res["content"].strip()
            total_elapsed += cue_res["elapsed"]
            if not self.quiet and extra_cue_query:
                print(f"{DIM}  [plato keys] {extra_cue_query[:160]}{RESET}")

        sys_prompt = self._static_system_prompt()
        turn_ctx = self._build_turn_context(user_text, extra_cue_query=extra_cue_query)
        user_msg_content = f"{turn_ctx}\n\n---\n\n{user_text}" if turn_ctx else user_text

        # 2. Optional LoopCD Shallow Prior (effort=none) for depth-contrast adjudication
        shallow_draft = ""
        if self.contrast and self.mode != "raw":
            if not self.quiet:
                print(f"{YELLOW}[loopcd: running fast shallow prior (effort=none)...]{RESET}")
            sh_res = stream_completion(
                base_url=self.base_url,
                model=self.model,
                messages=([{"role": "system", "content": sys_prompt}] if sys_prompt else [])
                + [{"role": "user", "content": user_msg_content}],
                tools=None,
                temperature=0.7,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                repeat_penalty=1.0,
                max_tokens=512,
                reasoning_effort="none",
                show_think=False,
                quiet=True,
                cache_prompt=False,
            )
            shallow_draft = sh_res["content"]
            total_elapsed += sh_res["elapsed"]

        # 3. Main Pass: either GHC 2-Stream Specialist Synthesis OR Standard Tool Loop
        if self.ghc and self.mode != "raw":
            stream_outputs: List[Tuple[str, str]] = []
            for sname, sprompt in build_ghc_stream_prompts(user_msg_content):
                if not self.quiet:
                    print(f"{YELLOW}[ghc stream: {sname}]{RESET}")
                s_msgs = list(self.history) + [{"role": "user", "content": sprompt}]
                s_res, s_tools, s_dt = self._run_tool_loop(
                    sys_prompt, s_msgs, self.effort, min(self.max_steps, 5), self.use_tools, quiet_override=True
                )
                stream_outputs.append((sname, s_res.get("content", "")))
                tool_events.extend(s_tools)
                total_elapsed += s_dt
            self.history.append({"role": "user", "content": user_msg_content})
            fuse_msgs = list(self.history[:-1]) + [{"role": "user", "content": build_ghc_fusion_prompt(user_text, stream_outputs)}]
            last_res, f_tools, f_dt = self._run_tool_loop(
                sys_prompt, fuse_msgs, self.effort, 3, self.use_tools, prefix_label=f"{CYAN}{BOLD}2-mini[ghc]>{RESET} "
            )
            tool_events.extend(f_tools)
            total_elapsed += f_dt
            self.history.append({"role": "assistant", "content": last_res.get("content", "")})
        else:
            self.history.append({"role": "user", "content": user_msg_content})
            last_res, m_tools, m_dt = self._run_tool_loop(
                sys_prompt,
                self.history,
                self.effort,
                self.max_steps,
                self.use_tools,
                prefix_label=f"{CYAN}{BOLD}2-mini>{RESET} ",
            )
            tool_events.extend(m_tools)
            total_elapsed += m_dt

        # 4. LoopCD Depth-Contrast Adjudication if enabled
        if self.contrast and shallow_draft and self.mode != "raw":
            if not self.quiet:
                print(f"{YELLOW}[loopcd: adjudicating shallow-vs-deep disagreements...]{RESET}")
            c_msgs = [{"role": "user", "content": build_loopcd_contrast_prompt(user_text, shallow_draft, last_res.get("content", ""))}]
            c_res, c_tools, c_dt = self._run_tool_loop(
                sys_prompt, c_msgs, self.effort, 3, self.use_tools, prefix_label=f"{CYAN}{BOLD}2-mini[loopcd]>{RESET} "
            )
            last_res = c_res
            tool_events.extend(c_tools)
            total_elapsed += c_dt
            if self.history and self.history[-1].get("role") == "assistant":
                self.history[-1] = {"role": "assistant", "content": c_res.get("content", "")}
            else:
                self.history.append({"role": "assistant", "content": c_res.get("content", "")})

        # 5. Optional 1-pass execution-backed verification gate
        if self.verify and self.mode != "raw":
            if not self.quiet:
                print(f"{YELLOW}[verify pass: auditing draft for math/logic/evidence errors...]{RESET}")
            verify_prompt = (
                "AUDIT YOUR DRAFT ABOVE BEFORE FINAL DELIVERY:\n"
                "1. Check every numerical claim, formula, tensor shape, memory/FLOP calculation, or bug claim. "
                "If any calculation wasn't executed in `python_exec`, run `python_exec` right now to verify it.\n"
                "2. Check for hidden edge cases, leakage, or unsupported assertions.\n"
                "3. Output ONLY the clean, corrected final response (no meta-commentary about auditing)."
            )
            self.history.append({"role": "user", "content": verify_prompt})
            v_res, v_tools, v_dt = self._run_tool_loop(
                sys_prompt, self.history, self.effort, 3, self.use_tools, prefix_label=f"{CYAN}{BOLD}2-mini[verified]>{RESET} "
            )
            if v_res.get("content", "").strip():
                last_res = v_res
            tool_events.extend(v_tools)
            total_elapsed += v_dt

        summary = {
            "user": user_text,
            "mode": self.mode,
            "effort": self.effort,
            "verify": self.verify,
            "plato": self.plato,
            "contrast": self.contrast,
            "ghc": self.ghc,
            "tool_calls": tool_events,
            "elapsed_s": round(total_elapsed, 2),
            "timings": last_res.get("timings", {}),
            "usage": last_res.get("usage", {}),
            "content": last_res.get("content", ""),
            "reasoning": last_res.get("reasoning", ""),
        }
        self._log_trace(summary)
        return summary


def print_stats(summary: Dict[str, Any]) -> None:
    t = summary.get("timings") or {}
    u = summary.get("usage") or {}
    pp = t.get("prompt_per_second")
    tg = t.get("predicted_per_second")
    n_p = t.get("prompt_n") or u.get("prompt_tokens") or 0
    n_c = t.get("cache_n") or 0
    n_g = t.get("predicted_n") or u.get("completion_tokens") or 0
    parts = [f"wall {summary['elapsed_s']:.1f}s", f"tools {len(summary['tool_calls'])}"]
    if n_c or n_p:
        tot_in = n_c + n_p
        hit_pct = 100.0 * n_c / max(tot_in, 1)
        parts.append(f"kv_cache {hit_pct:.0f}% ({n_c}/{tot_in}t)")
    if pp is not None:
        parts.append(f"prompt {pp:.1f} tok/s ({n_p}t)")
    if tg is not None:
        parts.append(f"gen {tg:.1f} tok/s ({n_g}t)")
    print(f"{DIM}[{' | '.join(parts)}]{RESET}")


def print_help() -> None:
    print(f"""{CYAN}Harness Commands:{RESET}
  /mode ml|audit|code|macos|raw  Switch specialist system profile
  /effort none|minimal|low|medium|high|xhigh|max
                           Set Inkling-2-Mini native reasoning effort
  /verify on|off           Toggle 1-pass execution-backed verification gate
  /plato on|off            Toggle Plato's Key dark-memory concept anchoring
  /contrast on|off         Toggle LoopCD shallow-vs-deep contrast adjudication
  /ghc on|off              Toggle GHC 2-stream specialist fusion (quant + audit)
  /remember <title> | <txt> Save a verified finding to persistent Platonic memory
  /tools on|off            Toggle native tool calling (python/kb/files/arxiv)
  /rag on|off              Toggle automatic 2026 ML/Audit KB injection
  /audit <dir>             Add a directory to allowed read_file/search_files roots
  /kb <path>               Index a file or folder into the live BM25 KB
  /lora <scale>            Hot-adjust abliteration LoRA scale (0.0=base, 1.0=abliterated)
  /think on|off            Toggle printing <think> reasoning tokens
  /temp <float>            Set temperature (Inkling-2-Mini recommended: 1.0)
  /max <int>               Set max_tokens per step
  /status                  Show server health, LoRA, KB chunks, audit roots, trace file
  /reset                   Clear history & scratchpad
  /save [path]             Save conversation transcript to JSON
  /quit                    Exit""")


def main() -> None:
    p = argparse.ArgumentParser(description="ML/AI & Systems Auditing Harness for Inkling-2-Mini Abliterated")
    p.add_argument("--url", default="http://127.0.0.1:8089", help="llama-server URL (local or tunneled Colab)")
    p.add_argument("--model", default="inkling-2-mini-abliterated", help="model alias")
    p.add_argument("--mode", choices=list(MODE_PROMPTS), default="ml", help="specialist profile")
    p.add_argument("--effort", choices=VALID_EFFORTS, default="high", help="native Inkling-2-Mini reasoning effort")
    p.add_argument("--temp", type=float, default=1.0, help="temperature (official Inkling-2-Mini default: 1.0)")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--repeat-penalty", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--no-tools", action="store_true")
    p.add_argument("--no-rag", action="store_true")
    p.add_argument("--no-network", action="store_true", help="disable arxiv_search and web_fetch")
    p.add_argument("--verify", action="store_true", help="enable execution-backed verification pass")
    p.add_argument("--plato", action="store_true", help="enable Plato's Key dark-memory concept anchoring")
    p.add_argument("--contrast", action="store_true", help="enable LoopCD shallow-vs-deep contrast adjudication")
    p.add_argument("--ghc", action="store_true", help="enable GHC 2-stream specialist fusion")
    p.add_argument("--hide-think", action="store_true")
    p.add_argument("--audit-dir", action="append", default=[], help="extra allowed directory to audit")
    p.add_argument("--kb", action="append", default=[], help="extra file/dir to index into BM25 KB")
    p.add_argument("--prompt", default=None, help="single-shot prompt")
    args = p.parse_args()

    try:
        harness = MLHarness(
            base_url=args.url,
            model=args.model,
            mode=args.mode,
            effort=args.effort,
            temperature=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            repeat_penalty=args.repeat_penalty,
            max_tokens=args.max_tokens,
            max_steps=args.max_steps,
            use_tools=not args.no_tools,
            auto_rag=not args.no_rag,
            verify=args.verify,
            plato=args.plato,
            contrast=args.contrast,
            ghc=args.ghc,
            show_think=not args.hide_think,
            allow_network=not args.no_network,
            kb_paths=[Path(x) for x in args.kb],
            audit_dirs=[Path(x) for x in args.audit_dir],
        )
    except Exception as exc:
        print(f"{RED}Failed to connect to llama-server at {args.url}: {exc}{RESET}")
        print("Start local server: .\\scripts\\start_server.ps1")
        print("Or pass --url http://<host>:<port> for a remote llama-server.")
        sys.exit(1)

    if args.prompt is not None:
        res = harness.run_turn(args.prompt)
        print_stats(res)
        return

    lora_str = ", ".join(f"id={a['id']} scale={a.get('scale', 1.0)}" for a in harness.loras) or "none"
    print(f"{BOLD}{CYAN}Inkling-2-Mini Abliterated — ML/AI & Systems Auditing Harness{RESET}")
    print(
        f"{DIM}URL: {harness.base_url} | ctx={harness.n_ctx} | LoRA: {lora_str}\n"
        f"mode={harness.mode} | effort={harness.effort} | tools={'on' if harness.use_tools else 'off'} | "
        f"rag={'on' if harness.auto_rag else 'off'} ({len(harness.kb.chunks)} KB chunks) | "
        f"verify={'on' if harness.verify else 'off'} | temp={harness.temperature}{RESET}"
    )
    print(f"{DIM}Trace log: {harness.trace_path} | Type /help for commands.{RESET}\n")

    while True:
        try:
            user_text = input(f"{GREEN}{BOLD}you[{harness.mode}]>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not user_text:
            continue
        if user_text.startswith("/"):
            parts = user_text.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/quit", "/exit", "/q"):
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/mode":
                if arg in MODE_PROMPTS:
                    harness.mode = arg
                    harness.use_tools = arg != "raw"
                    harness.auto_rag = arg != "raw"
                    print(f"{YELLOW}mode={arg} (tools={harness.use_tools}, rag={harness.auto_rag}){RESET}")
                else:
                    print(f"{RED}Choose: {', '.join(MODE_PROMPTS)}{RESET}")
            elif cmd == "/effort":
                if arg in VALID_EFFORTS:
                    harness.effort = arg
                    print(f"{YELLOW}reasoning_effort={arg}{RESET}")
                else:
                    print(f"{RED}Choose: {', '.join(VALID_EFFORTS)}{RESET}")
            elif cmd == "/verify":
                harness.verify = arg.lower() in ("on", "1", "true") if arg else not harness.verify
                print(f"{YELLOW}verify={'on' if harness.verify else 'off'}{RESET}")
            elif cmd == "/plato":
                harness.plato = arg.lower() in ("on", "1", "true") if arg else not harness.plato
                print(f"{YELLOW}plato={'on' if harness.plato else 'off'}{RESET}")
            elif cmd == "/contrast":
                harness.contrast = arg.lower() in ("on", "1", "true") if arg else not harness.contrast
                print(f"{YELLOW}contrast={'on' if harness.contrast else 'off'}{RESET}")
            elif cmd == "/ghc":
                harness.ghc = arg.lower() in ("on", "1", "true") if arg else not harness.ghc
                print(f"{YELLOW}ghc={'on' if harness.ghc else 'off'}{RESET}")
            elif cmd == "/remember":
                if "|" in arg:
                    t, body = [x.strip() for x in arg.split("|", 1)]
                else:
                    t, body = "Verified Note", arg.strip()
                if not body:
                    print(f"{RED}Usage: /remember <title> | <verified fact/finding>{RESET}")
                else:
                    harness.platonic_mem.add(t, body, source="user_verified")
                    print(f"{GREEN}Stored in PlatonicAuditMemory ({len(harness.platonic_mem.records)} entries).{RESET}")
            elif cmd == "/tools":
                harness.use_tools = arg.lower() in ("on", "1", "true") if arg else not harness.use_tools
                print(f"{YELLOW}tools={'on' if harness.use_tools else 'off'}{RESET}")
            elif cmd == "/rag":
                harness.auto_rag = arg.lower() in ("on", "1", "true") if arg else not harness.auto_rag
                print(f"{YELLOW}rag={'on' if harness.auto_rag else 'off'}{RESET}")
            elif cmd == "/think":
                harness.show_think = arg.lower() in ("on", "1", "true") if arg else not harness.show_think
                print(f"{YELLOW}show_think={'on' if harness.show_think else 'off'}{RESET}")
            elif cmd == "/audit":
                try:
                    added = harness.toolkit.add_audit_root(Path(arg))
                    print(f"{GREEN}Added audit root: {added}{RESET}")
                except Exception as exc:
                    print(f"{RED}{exc}{RESET}")
            elif cmd == "/kb":
                try:
                    n = harness.kb.add_path(Path(arg))
                    print(f"{GREEN}Indexed {n} chunks (total {len(harness.kb.chunks)}).{RESET}")
                except Exception as exc:
                    print(f"{RED}{exc}{RESET}")
            elif cmd == "/lora":
                try:
                    ok, msg = set_lora_scale(harness.base_url, float(arg))
                    print(f"{GREEN if ok else RED}{msg}{RESET}")
                except ValueError:
                    print(f"{RED}Usage: /lora <float>{RESET}")
            elif cmd == "/temp":
                try:
                    harness.temperature = float(arg)
                    print(f"{YELLOW}temperature={harness.temperature}{RESET}")
                except ValueError:
                    print(f"{RED}Usage: /temp <float>{RESET}")
            elif cmd == "/max":
                try:
                    harness.max_tokens = int(arg)
                    print(f"{YELLOW}max_tokens={harness.max_tokens}{RESET}")
                except ValueError:
                    print(f"{RED}Usage: /max <int>{RESET}")
            elif cmd == "/reset":
                harness.history.clear()
                harness.toolkit.scratchpad.clear()
                print(f"{YELLOW}History and scratchpad cleared.{RESET}")
            elif cmd == "/status":
                info = get_server_info(harness.base_url)
                print(json.dumps({
                    "health": info["health"],
                    "n_ctx": info["n_ctx"],
                    "loras": info["loras"],
                    "mode": harness.mode,
                    "effort": harness.effort,
                    "verify": harness.verify,
                    "kb_chunks": len(harness.kb.chunks),
                    "audit_roots": [str(r) for r in harness.toolkit.audit_roots],
                    "history_msgs": len(harness.history),
                    "est_tokens": estimate_tokens(harness.history),
                    "trace": str(harness.trace_path),
                }, indent=2))
            elif cmd == "/save":
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                out = Path(arg) if arg else (SCRIPT_DIR / "logs" / f"chat_{ts}.json")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({"history": harness.history, "scratchpad": harness.toolkit.scratchpad}, indent=2), encoding="utf-8")
                print(f"{GREEN}Saved to {out}{RESET}")
            else:
                print(f"{RED}Unknown command: {cmd} (try /help){RESET}")
            continue

        try:
            res = harness.run_turn(user_text)
            print_stats(res)
            print()
        except KeyboardInterrupt:
            print(f"\n{YELLOW}[interrupted]{RESET}\n")
        except urllib.error.URLError as exc:
            print(f"\n{RED}Server error: {exc}{RESET}\n")


if __name__ == "__main__":
    main()
