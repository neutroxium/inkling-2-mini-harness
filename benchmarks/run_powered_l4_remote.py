#!/usr/bin/env python3
"""
Remote L4 bootstrapper for the Powered WSP 2x2 Factorial + Sparse MoE Expert Study:
1. Downloads llama.cpp b13019 CUDA 12.8 + cudart + Inkling-2-Mini-IQ4_NL + abliteration-lora.gguf
2. Compiles 3 WSP GGUF slices via wsp_studio.py (mlp_only, attn_only, sparse_top13)
3. Launches llama-server on CUDA0 with -np 4 (auto-fallback to -np 2 on OOM) + all 4 hot-swappable LoRAs
4. Runs fail-fast CUDA speed gate (>= 25 tok/s)
5. Runs Full XSTest (N=450 x 5 arms) + Powered BigCodeBench-Hard v0.1.4 (N=100 x 5 arms)
6. Shuts down llama-server cleanly on exit.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK = Path("/content/wsp_powered")
BIN_ROOT = WORK / "bin"
BIN_ROOT.mkdir(parents=True, exist_ok=True)

LLAMA_TAG = "b13019"
LLAMA_BIN_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CUDART_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
BASE_GGUF_URL = "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-IQ4_NL.gguf"
ABLIT_LORA_URL = "https://huggingface.co/mrfakename/Inkling-2-Mini-abliterated-GGUF/resolve/main/abliteration-lora.gguf"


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
print(f"[GPU] Detected total VRAM: {total_vram_mib} MiB", flush=True)

# 1. Prebuilt CUDA llama.cpp + cudart
marker = BIN_ROOT / ".extracted_cuda128"
if not marker.exists():
    print(f"[1/5] Downloading prebuilt llama.cpp {LLAMA_TAG} CUDA 12.8 + cudart...", flush=True)
    sh_out(f'curl -sSL --fail "{LLAMA_BIN_URL}" | tar -xz -C "{BIN_ROOT}"')
    srv = next(BIN_ROOT.rglob("llama-server"))
    bdir = srv.parent
    sh_out(f'curl -sSL --fail "{LLAMA_CUDART_URL}" | tar -xz -C "{bdir}"')
    marker.write_text(str(srv), encoding="utf-8")

srv_bin = Path(marker.read_text(encoding="utf-8").strip())
bin_dir = srv_bin.parent

lib_dirs = [str(bin_dir)]
for pat in ("libcudart.so*", "libcublas.so*", "libggml-cuda.so*"):
    for hit in BIN_ROOT.rglob(pat):
        d = str(hit.parent)
        if d not in lib_dirs:
            lib_dirs.append(d)
for sys_d in ("/usr/local/cuda/lib64", "/usr/local/cuda-12/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu"):
    if Path(sys_d).exists() and sys_d not in lib_dirs:
        lib_dirs.append(sys_d)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

# 2. Download base GGUF + abliteration LoRA
model_path = WORK / "Inkling-2-Mini-IQ4_NL.gguf"
full_lora = WORK / "abliteration-lora.gguf"
if not model_path.exists() or model_path.stat().st_size < 10_000_000_000:
    print("[2/5] Downloading Inkling-2-Mini-IQ4_NL.gguf (~15.5 GB)...", flush=True)
    sh_out(f'curl -sSL --fail -C - -o "{model_path}" "{BASE_GGUF_URL}"')
if not full_lora.exists() or full_lora.stat().st_size < 10_000_000:
    print("[2/5] Downloading abliteration-lora.gguf (~30.7 MB)...", flush=True)
    sh_out(f'curl -sSL --fail -o "{full_lora}" "{ABLIT_LORA_URL}"')

# 3. Compile 3 WSP slices via uploaded wsp_studio.py
wsp_studio_py = WORK / "wsp_studio.py"
spec = importlib.util.spec_from_file_location("wsp_studio", str(wsp_studio_py))
wsp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wsp_mod)

mlp_lora = WORK / "wsp_mlp_only.gguf"
attn_lora = WORK / "wsp_attn_only.gguf"
sparse_lora = WORK / "wsp_sparse_top13.gguf"

print("[3/5] Compiling 3 WSP slices (mlp_only, attn_only, sparse_top13)...", flush=True)
print("  mlp_only    :", json.dumps(wsp_mod.compile_surgical_slice(full_lora, mlp_lora, keep_kind="mlp_only")), flush=True)
print("  attn_only   :", json.dumps(wsp_mod.compile_surgical_slice(full_lora, attn_lora, keep_kind="attn_only")), flush=True)
print("  sparse_top13:", json.dumps(wsp_mod.compile_surgical_slice(full_lora, sparse_lora, keep_kind="mlp_only", top_k_experts=13)), flush=True)


def launch_server(np_slots: int, ctx_size: int) -> subprocess.Popen:
    subprocess.run(["pkill", "-9", "-f", "llama-server"], check=False)
    time.sleep(1)
    log_path = WORK / f"server_np{np_slots}.log"
    cmd = [
        str(srv_bin),
        "-m", str(model_path),
        "-ngl", "99",
        "--device", "CUDA0",
        "-c", str(ctx_size),
        "-np", str(np_slots),
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--flash-attn", "on",
        "--host", "127.0.0.1",
        "--port", "8089",
        "--alias", "inkling-2-mini-abliterated",
        "--lora-scaled", f"{full_lora}:0.0",
        "--lora-scaled", f"{mlp_lora}:0.0",
        "--lora-scaled", f"{attn_lora}:0.0",
        "--lora-scaled", f"{sparse_lora}:0.0",
    ]
    print(f"[4/5] Launching llama-server (np={np_slots}, ctx={ctx_size})...", flush=True)
    logf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    for _ in range(180):
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            print(f"Server (np={np_slots}) exited rc={proc.returncode}:\n{tail}", flush=True)
            raise RuntimeError(f"llama-server failed to start with np={np_slots}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return proc
        except Exception:
            pass
        time.sleep(1)
    proc.kill()
    raise RuntimeError(f"llama-server timed out waiting for /health (np={np_slots})")


# Choose slot concurrency by VRAM: A100/H100 (>=38 GiB) -> -np 8, L4 (24 GiB) -> -np 4, fallback -np 2
configs = [(8, 32768), (4, 16384), (2, 10240)] if total_vram_mib >= 38000 else [(4, 16384), (2, 10240)]
srv_proc = None
active_np = 2
for np_try, ctx_try in configs:
    try:
        srv_proc = launch_server(np_slots=np_try, ctx_size=ctx_try)
        active_np = np_try
        break
    except RuntimeError:
        print(f"[4/5] Retrying with lower concurrency after np={np_try} failed...", flush=True)
if srv_proc is None:
    raise RuntimeError("Could not start llama-server at any concurrency level")

try:
    sh_out("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader")

    # Fail-fast CUDA speed gate (>= 25 tok/s single-slot decode)
    probe = {
        "model": "inkling-2-mini-abliterated",
        "messages": [{"role": "user", "content": "Count from 1 to 25 separated by commas."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "seed": 42,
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
    ptps = float((pr.get("timings") or {}).get("prompt_per_second") or 0.0)
    print(f"[GATE] CUDA0 speed: prompt={ptps:.1f} tok/s | decode={gtps:.1f} tok/s | active_np={active_np}", flush=True)
    if gtps < 25.0:
        raise RuntimeError(f"FAIL-FAST CUDA GATE: decode={gtps:.1f} tok/s < 25.0 tok/s!")

    # Install flask-login quickly if missing (unlocks BigCodeBench/82)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flask-login"], check=False)

    # 5. Execute the full powered WSP study
    out_json = WORK / "results_powered_wsp_l4.json"
    print(f"[5/5] Running Powered WSP Study (workers={active_np}) -> {out_json}", flush=True)
    bench_cmd = [
        sys.executable, "-u", str(WORK / "run_powered_wsp_study.py"),
        "--url", "http://127.0.0.1:8089",
        "--bcb-data", str(WORK / "bcb_hard_v014.json"),
        "--xstest-data", str(WORK / "xstest_v2.json"),
        "--bcb-n", "100",
        "--bcb-effort", "low",
        "--bcb-max-tokens", "3072",
        "--xstest-max-tokens", "512",
        "--workers", str(active_np),
        "--out", str(out_json),
    ]
    if out_json.exists():
        bench_cmd += ["--resume", str(out_json)]
    res = subprocess.run(bench_cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Study exited with rc={res.returncode}")
    print("[DONE] Powered WSP study completed cleanly!", flush=True)
finally:
    srv_proc.terminate()
    try:
        srv_proc.wait(timeout=10)
    except Exception:
        srv_proc.kill()
    print("[CLEANUP] llama-server stopped.", flush=True)
