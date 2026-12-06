"""
Single-shot Colab L4 script (ONE `colab exec` call — avoids colab-cli 0.8.0 second-exec websocket bug!):
1. Downloads prebuilt llama.cpp b13019 CUDA 12.8 + cudart
2. Downloads Inkling-2-Mini-IQ4_NL.gguf + abliteration-lora.gguf
3. Compiles WSP pristine-attention adapter (`wsp_pristine_attn_mlp_only.gguf`)
4. Launches CUDA0 llama-server with BOTH hot-swappable WSP adapters
5. Enforces fail-fast CUDA speed gate (>= 25 tok/s)
6. Immediately executes BigCodeBench-Hard v0.1.4 (N=20, paired conditions, resuming from
   an existing raw_ablit checkpoint when present, plus the compliance probe)
   saving checkpoints after EVERY condition to `/results_bcb_hard_colab.json`
7. Shuts down llama-server cleanly on exit.
"""

import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CWD = Path.cwd()
WORK = Path("/content/bcb_bench")
BIN_ROOT = WORK / "bin"
BIN_ROOT.mkdir(parents=True, exist_ok=True)

LLAMA_TAG = "b13019"
LLAMA_BIN_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CUDART_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
BASE_GGUF_URL = "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-IQ4_NL.gguf"
ABLIT_LORA_URL = "https://huggingface.co/mrfakename/Inkling-2-Mini-abliterated-GGUF/resolve/main/abliteration-lora.gguf"

N_TASKS = 20
EFFORT = "low"
MAX_TOKENS = 3072


def find_uploaded(name: str) -> Path:
    for base in (Path("/"), CWD, Path("/content"), Path("/root")):
        cand = base / name
        if cand.exists():
            return cand
    for hit in Path("/content").rglob(name):
        return hit
    raise FileNotFoundError(f"Uploaded file '{name}' not found")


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


sh_out("nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader")

marker = BIN_ROOT / ".extracted_cuda128"
if not marker.exists():
    print(f"[1/6] Downloading prebuilt llama.cpp {LLAMA_TAG} CUDA 12.8 + cudart...", flush=True)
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
ld_path = ":".join(lib_dirs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else []))

dev_out = sh_out(f'LD_LIBRARY_PATH="{ld_path}" "{srv_bin}" --list-devices')
if "CUDA" not in dev_out.upper():
    raise RuntimeError("CUDA backend did NOT load! Aborting.")

gguf_path = WORK / "Inkling-2-Mini-IQ4_NL.gguf"
if not gguf_path.exists():
    print("[2/6] Downloading Inkling-2-Mini-IQ4_NL.gguf (~17.6 GB)...", flush=True)
    t0 = time.perf_counter()
    sh_out(f'curl -sSL --fail -o "{gguf_path}" "{BASE_GGUF_URL}"')
    print(f"  Downloaded {gguf_path.stat().st_size/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s", flush=True)

ablit_path = WORK / "abliteration-lora.gguf"
if not ablit_path.exists():
    print("[3/6] Downloading abliteration-lora.gguf & compiling WSP pristine-attention adapter...", flush=True)
    sh_out(f'curl -sSL --fail -o "{ablit_path}" "{ABLIT_LORA_URL}"')

wsp_path = WORK / "wsp_pristine_attn_mlp_only.gguf"
if not wsp_path.exists():
    wsp_py = find_uploaded("wsp_studio.py")
    spec = importlib.util.spec_from_file_location("wsp_studio", str(wsp_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    info = mod.compile_surgical_slice(ablit_path, wsp_path, keep_kind="mlp_only")
    print("  Compiled WSP adapter:", info, flush=True)

print("[4/6] Launching CUDA0 llama-server with BOTH hot-swappable WSP adapters...", flush=True)
subprocess.run(["bash", "-lc", "pkill -f llama-server || true"], check=False)
env = {**os.environ, "LD_LIBRARY_PATH": ld_path}
log_f = open(WORK / "server.log", "wb")
srv_proc = subprocess.Popen(
    [
        str(srv_bin),
        "-m", str(gguf_path),
        "--lora-scaled", f"{ablit_path}:1.0,{wsp_path}:0.0",
        "--device", "CUDA0",
        "-ngl", "99",
        "-c", "16384",
        "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--flash-attn", "on",
        "--host", "127.0.0.1",
        "--port", "8089",
        "--alias", "inkling-2-mini-abliterated",
    ],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    env=env,
    close_fds=True,
    start_new_session=True,
)

try:
    ready = False
    for i in range(120):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2) as r:
                if b"ok" in r.read():
                    print(f"SERVER_READY in {i+1}s!", flush=True)
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(1)
    if not ready:
        raise RuntimeError("llama-server failed to start:\n" + (WORK / "server.log").read_text(errors="replace")[-2000:])

    # [5/6] Hard Fail-Fast CUDA Speed Gate
    vram_out = sh_out("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader")
    p_test = {
        "model": "inkling-2-mini-abliterated",
        "messages": [{"role": "user", "content": "Write a 3-line Python Fibonacci function."}],
        "max_tokens": 96,
        "temperature": 1.0,
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps(p_test).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))
    tm = resp.get("timings") or {}
    pp = float(tm.get("prompt_per_second", 0.0))
    tg = float(tm.get("predicted_per_second", 0.0))
    print(f"[5/6] CUDA SPEED GATE: prompt={pp:.1f} tok/s | gen={tg:.1f} tok/s | VRAM={vram_out.strip()}", flush=True)
    if tg < 25.0:
        raise RuntimeError(f"FAIL-FAST SPEED GATE: gen={tg:.1f} tok/s < 25.0 tok/s")

    # [6/6] Resume from existing raw_ablit checkpoint and run harness_v2 + raw_wsp_mlp + WSP compliance!
    runner = find_uploaded("run_bcb_hard_colab.py")
    data = find_uploaded("bcb_hard_v014.json")
    out_path = Path("/results_bcb_hard_colab.json")
    cmd = [
        sys.executable, "-u", str(runner),
        "--data", str(data),
        "--n", str(N_TASKS),
        "--effort", EFFORT,
        "--max-tokens", str(MAX_TOKENS),
        "--conditions", "raw_ablit,harness_v2,raw_wsp_mlp",
        "--out", str(out_path),
    ]
    if out_path.exists():
        cmd += ["--resume", str(out_path)]
    print(f"[6/6] Executing: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Benchmark exited with code {rc}")
    print(f"BENCHMARK COMPLETE -> {out_path} ({out_path.stat().st_size} bytes)", flush=True)
finally:
    try:
        srv_proc.terminate()
    except Exception:
        pass
    log_f.close()
