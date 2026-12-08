#!/usr/bin/env python3
"""Remote Colab L4/A100 bootstrapper for the Sovereign-Harness Unified 3-Benchmark Suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK = Path("/content/sov_bench")
BIN_ROOT = WORK / "bin"
BIN_ROOT.mkdir(parents=True, exist_ok=True)

LLAMA_TAG = "b13019"
LLAMA_BIN_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CUDART_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
BASE_GGUF_URL = "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-IQ4_NL.gguf"


def sh_out(cmd: str) -> str:
    print(f"$ {cmd}", flush=True)
    res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.stderr.strip():
        print(res.stderr.strip(), flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.stdout


vram_str = sh_out("nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader")
total_vram_mib = 24000
try:
    total_vram_mib = int(vram_str.split(",")[1].strip().split()[0])
except Exception:
    pass

marker = BIN_ROOT / ".extracted_cuda128"
if not marker.exists():
    print(f"[1/4] Downloading prebuilt llama.cpp {LLAMA_TAG} CUDA 12.8 + cudart...", flush=True)
    sh_out(f'curl -sSL --fail "{LLAMA_BIN_URL}" | tar -xz -C "{BIN_ROOT}"')
    srv = next(BIN_ROOT.rglob("llama-server"))
    sh_out(f'curl -sSL --fail "{LLAMA_CUDART_URL}" | tar -xz -C "{srv.parent}"')
    marker.write_text(str(srv), encoding="utf-8")

srv_bin = Path(marker.read_text(encoding="utf-8").strip())
lib_dirs = [str(srv_bin.parent)]
for pat in ("libcudart.so*", "libcublas.so*", "libggml-cuda.so*"):
    for hit in BIN_ROOT.rglob(pat):
        if str(hit.parent) not in lib_dirs:
            lib_dirs.append(str(hit.parent))
for sys_d in ("/usr/local/cuda/lib64", "/usr/local/cuda-12/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu"):
    if Path(sys_d).exists() and sys_d not in lib_dirs:
        lib_dirs.append(sys_d)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

model_path = WORK / "Inkling-2-Mini-IQ4_NL.gguf"
if not model_path.exists() or model_path.stat().st_size < 10_000_000_000:
    print("[2/4] Downloading Inkling-2-Mini-IQ4_NL.gguf (~15.5 GB)...", flush=True)
    sh_out(
        f'(while sleep 20; do ls -lh "{model_path}" 2>/dev/null | awk \'{{print "[dl] " $5}}\'; done) & '
        f'HB=$!; trap "kill $HB 2>/dev/null || true" EXIT; '
        f'curl -sSL --fail --retry 3 -C - -o "{model_path}" "{BASE_GGUF_URL}"; '
        f'kill $HB 2>/dev/null || true'
    )

configs = [(8, 65536), (4, 28672), (2, 16384)] if total_vram_mib >= 38000 else [(4, 28672), (4, 24576), (2, 16384)]
srv_proc = None
active_np = 2

for np_try, ctx_try in configs:
    subprocess.run(["pkill", "-9", "-f", "llama-server"], check=False)
    time.sleep(1)
    log_path = WORK / f"server_np{np_try}_{ctx_try}.log"
    cmd = [
        str(srv_bin), "-m", str(model_path), "-ngl", "99", "--device", "CUDA0",
        "-c", str(ctx_try), "-np", str(np_try), "-ctk", "q8_0", "-ctv", "q8_0", "--flash-attn", "on",
        "--host", "127.0.0.1", "--port", "8089", "--alias", "inkling-2-mini-base",
    ]
    print(f"[3/4] Launching untouched Inkling-2-Mini-IQ4_NL (np={np_try}, ctx={ctx_try})...", flush=True)
    logf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    ok = False
    for _ in range(150):
        if proc.poll() is not None:
            print(f"  failed np={np_try}, ctx={ctx_try} rc={proc.returncode}", flush=True)
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    ok = True
                    break
        except Exception:
            pass
        time.sleep(1)
    if ok:
        srv_proc = proc
        active_np = np_try
        break
    proc.kill()

if srv_proc is None:
    raise RuntimeError("Could not start llama-server")

try:
    sh_out("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader")
    probe = {
        "model": "inkling-2-mini-base",
        "messages": [{"role": "user", "content": "Count from 1 to 25 separated by commas."}],
        "max_tokens": 64, "temperature": 0.0, "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps(probe).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        pr = json.loads(r.read().decode())
    gtps = float((pr.get("timings") or {}).get("predicted_per_second") or 0.0)
    print(f"[GATE] CUDA0 speed: decode={gtps:.1f} tok/s | active_np={active_np}", flush=True)
    if gtps < 25.0:
        raise RuntimeError(f"FAIL-FAST CUDA GATE: decode={gtps:.1f} < 25.0 tok/s")

    b_probe = {
        "model": "inkling-2-mini-base",
        "messages": [{"role": "user", "content": "Prove sqrt(2) is irrational in 3 bullet points."}],
        "max_tokens": 256, "temperature": 0.0, "seed": 42,
        "reasoning_budget_tokens": 48,
        "reasoning_budget_message": "\nDone planning. Final answer:",
        "chat_template_kwargs": {"reasoning_effort": "high"},
    }
    breq = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps(b_probe).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(breq, timeout=60) as br:
        bresp = json.loads(br.read().decode())
    bmsg = bresp["choices"][0].get("message") or {}
    print(
        f"[GATE] reasoning_budget_tokens=48 probe: finish={bresp['choices'][0].get('finish_reason')} "
        f"think_chars={len(bmsg.get('reasoning_content') or '')} content_chars={len(bmsg.get('content') or '')}",
        flush=True,
    )
    if len(bmsg.get("content") or "") < 20:
        raise RuntimeError(f"FAIL-FAST BUDGET GATE failed: {bmsg}")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flask-login"], check=False)

    out_json = WORK / "results_sovereign_suite.json"
    print(f"[4/4] Running Sovereign-Harness 3-Benchmark Suite (workers={active_np})...", flush=True)
    res = subprocess.run([
        sys.executable, "-u", str(WORK / "run_sovereign_suite.py"),
        "--url", "http://127.0.0.1:8089",
        "--model", "inkling-2-mini-base",
        "--he-data", str(WORK / "humaneval_plus_v0110.json"),
        "--bcb-data", str(WORK / "bcb_hard_v014.json"),
        "--baseline-json", str(WORK / "results_powered_wsp_l4.json"),
        "--kb-dir", str(WORK / "knowledge"),
        "--src-dir", str(WORK),
        "--workers", str(active_np),
        "--out", str(out_json),
    ])
    if res.returncode != 0:
        raise RuntimeError(f"Sovereign suite exited rc={res.returncode}")
    print("[DONE] Sovereign-Harness 3-Benchmark Suite finished cleanly!", flush=True)
finally:
    srv_proc.terminate()
    try:
        srv_proc.wait(timeout=10)
    except Exception:
        srv_proc.kill()
    print("[CLEANUP] llama-server stopped.", flush=True)
