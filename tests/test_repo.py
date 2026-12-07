#!/usr/bin/env python3
"""Deterministic CI test suite for gh_release (wsp_studio, tools, rag_kb).

Runs with zero external model weights and zero network access.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import wsp_studio  # noqa: E402
from rag_kb import BM25KnowledgeBase  # noqa: E402
from tools import AuditToolkit  # noqa: E402


def _make_synthetic_gguf_lora(
    path: Path,
    seed: int = 42,
    n_moe_layers: int = 18,
    n_attn_layers: int = 16,
    n_experts: int = 128,
    d_out: int = 8,
    d_in: int = 8,
    rank: int = 1,
    shared_dir: bool = True,
    outlier_layer: int | None = 10,
    outlier_expert: int = 77,
    extra_attn_layers: list[int] | None = None,
) -> Path:
    """Create a small, valid synthetic GGUF v3 LoRA adapter in a temporary path."""
    rng = np.random.default_rng(seed)
    kvs = {
        "general.architecture": "inkling2_loop",
        "general.type": "adapter",
        "adapter.type": "lora",
        "adapter.lora.alpha": 1.0,
    }
    tensors: dict[str, np.ndarray] = {}

    base_u = rng.standard_normal(d_out).astype(np.float32)
    base_u /= np.linalg.norm(base_u)

    for blk in range(n_moe_layers):
        t = f"blk.{blk}.ffn_down_exps"
        a = rng.standard_normal((n_experts, rank, d_in)).astype(np.float32) * 0.1
        if shared_dir:
            b = np.zeros((n_experts, d_out, rank), dtype=np.float32)
            scales = rng.uniform(0.8, 1.2, size=(n_experts, 1)).astype(np.float32)
            b[:, :, 0] = scales * base_u[None, :] + rng.standard_normal((n_experts, d_out)).astype(np.float32) * 0.01
            if rank > 1:
                b[:, :, 1:] = rng.standard_normal((n_experts, d_out, rank - 1)).astype(np.float32) * 0.1
        else:
            b = rng.standard_normal((n_experts, d_out, rank)).astype(np.float32) * 0.2

        if outlier_layer is not None and blk == outlier_layer and outlier_expert < n_experts:
            a[outlier_expert] *= 5.0
            b[outlier_expert] *= 2.0

        tensors[t + ".lora_a"] = a
        tensors[t + ".lora_b"] = b

    attn_indices = list(range(n_attn_layers)) + (extra_attn_layers or [])
    for blk in attn_indices:
        t = f"blk.{blk}.attn_output"
        a = rng.standard_normal((rank, d_in)).astype(np.float32) * 0.1
        if shared_dir:
            b = np.zeros((d_out, rank), dtype=np.float32)
            b[:, 0] = base_u + rng.standard_normal(d_out).astype(np.float32) * 0.01
            if rank > 1:
                b[:, 1:] = rng.standard_normal((d_out, rank - 1)).astype(np.float32) * 0.1
        else:
            b = rng.standard_normal((d_out, rank)).astype(np.float32) * 0.2
        tensors[t + ".lora_a"] = a
        tensors[t + ".lora_b"] = b

    return wsp_studio.write_gguf_lora(path, kvs, tensors)


class TestWspStudio(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_wsp_")
        self.tmp_dir = Path(self._tmp.name)
        self.src_lora = _make_synthetic_gguf_lora(
            self.tmp_dir / "synthetic_ablit.gguf",
            seed=123,
            n_moe_layers=18,
            n_attn_layers=16,
            n_experts=128,
            d_out=8,
            d_in=8,
            rank=1,
            shared_dir=True,
            outlier_layer=10,
            outlier_expert=77,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_verify_adapter_bit_exact_roundtrip(self) -> None:
        res = wsp_studio.verify_adapter(self.src_lora)
        self.assertEqual(res["n_targets"], 34)
        self.assertEqual(res["n_tensors"], 68)
        self.assertEqual(res["roundtrip_max_abs_err"], 0.0)
        self.assertGreater(res["min_cross_layer_abs_cos"], 0.99)

    def test_profile_adapter_geometry_and_outlier_detection(self) -> None:
        prof = wsp_studio.profile_adapter(self.src_lora)
        self.assertEqual(prof["n_targets"], 34)
        self.assertEqual(len(prof["layers"]), 34)
        self.assertGreater(prof["subspace_top5_var"][0], 0.95)
        outlier_layers = {item["layer"]: item for item in prof["outlier_moe_layers"]}
        self.assertIn(10, outlier_layers)
        self.assertEqual(outlier_layers[10]["top5_exp_norm_ratio"][0][0], 77)
        self.assertGreaterEqual(outlier_layers[10]["top5_exp_norm_ratio"][0][2], 1.35)

    def test_compile_surgical_slice_mlp_only(self) -> None:
        out_path = self.tmp_dir / "mlp_only.gguf"
        res = wsp_studio.compile_surgical_slice(self.src_lora, out_path, keep_kind="mlp_only")
        self.assertEqual(res["keep_kind"], "mlp_only")
        self.assertEqual(res["n_targets"], 18)
        self.assertEqual(res["n_tensors"], 36)
        self.assertEqual(res["layers_kept"], list(range(18)))
        self.assertEqual(res["top_k_experts"], 0)
        self.assertEqual(res["kept_expert_slots"], 0)
        self.assertEqual(res["total_expert_slots"], 0)

        _, src_tensors = wsp_studio.load_gguf_lora(self.src_lora)
        _, out_tensors = wsp_studio.load_gguf_lora(out_path)
        self.assertEqual(len(out_tensors), 36)
        self.assertTrue(all("attn_output" not in k for k in out_tensors))
        for k, arr in out_tensors.items():
            np.testing.assert_array_equal(arr, src_tensors[k])

    def test_compile_surgical_slice_attn_only(self) -> None:
        out_path = self.tmp_dir / "attn_only.gguf"
        res = wsp_studio.compile_surgical_slice(self.src_lora, out_path, keep_kind="attn_only")
        self.assertEqual(res["keep_kind"], "attn_only")
        self.assertEqual(res["n_targets"], 16)
        self.assertEqual(res["n_tensors"], 32)
        self.assertEqual(res["layers_kept"], list(range(16)))

        _, out_tensors = wsp_studio.load_gguf_lora(out_path)
        self.assertEqual(len(out_tensors), 32)
        self.assertTrue(all("attn_output" in k for k in out_tensors))

    def test_compile_surgical_slice_top_k_experts_13_exact_234_of_2304(self) -> None:
        out_path = self.tmp_dir / "sparse_top13.gguf"
        res = wsp_studio.compile_surgical_slice(
            self.src_lora,
            out_path,
            keep_kind="mlp_only",
            top_k_experts=13,
        )
        self.assertEqual(res["n_targets"], 18)
        self.assertEqual(res["n_tensors"], 36)
        self.assertEqual(res["top_k_experts"], 13)
        self.assertEqual(res["kept_expert_slots"], 234)
        self.assertEqual(res["total_expert_slots"], 2304)

        _, src_tensors = wsp_studio.load_gguf_lora(self.src_lora)
        _, out_tensors = wsp_studio.load_gguf_lora(out_path)
        nonzero_a_slots = 0
        nonzero_b_slots = 0
        total_slots = 0

        for blk in range(18):
            t = f"blk.{blk}.ffn_down_exps"
            src_a = src_tensors[t + ".lora_a"]
            src_b = src_tensors[t + ".lora_b"]
            out_a = out_tensors[t + ".lora_a"]
            out_b = out_tensors[t + ".lora_b"]

            self.assertEqual(out_a.shape[0], 128)
            self.assertEqual(out_b.shape[0], 128)
            total_slots += out_a.shape[0]

            a_active = np.linalg.norm(out_a.reshape(128, -1), axis=1) > 0
            b_active = np.linalg.norm(out_b.reshape(128, -1), axis=1) > 0
            self.assertEqual(int(a_active.sum()), 13)
            self.assertEqual(int(b_active.sum()), 13)
            np.testing.assert_array_equal(a_active, b_active)
            nonzero_a_slots += int(a_active.sum())
            nonzero_b_slots += int(b_active.sum())

            # Verify kept indices match the exact top-13 highest-norm experts in the source adapter
            src_norms = np.linalg.norm(src_a.astype(np.float64), axis=(1, 2)) * np.linalg.norm(
                src_b.astype(np.float64), axis=(1, 2)
            )
            expected_top13 = set(np.argsort(src_norms)[::-1][:13].tolist())
            actual_top13 = set(np.flatnonzero(a_active).tolist())
            self.assertEqual(actual_top13, expected_top13)

            # Verify kept experts preserve exact weights and dropped experts are identically zero
            for idx in range(128):
                if idx in expected_top13:
                    np.testing.assert_array_equal(out_a[idx], src_a[idx])
                    np.testing.assert_array_equal(out_b[idx], src_b[idx])
                else:
                    self.assertTrue(np.all(out_a[idx] == 0.0))
                    self.assertTrue(np.all(out_b[idx] == 0.0))

        self.assertEqual(total_slots, 2304)
        self.assertEqual(nonzero_a_slots, 234)
        self.assertEqual(nonzero_b_slots, 234)

    def test_compile_surgical_slice_layer_range_and_taper(self) -> None:
        out_path = self.tmp_dir / "tapered.gguf"
        res = wsp_studio.compile_surgical_slice(
            self.src_lora,
            out_path,
            keep_kind="mlp_only",
            min_layer=4,
            max_layer=8,
            taper_sigma=2.0,
        )
        self.assertEqual(res["layers_kept"], [4, 5, 6, 7, 8])
        _, src_tensors = wsp_studio.load_gguf_lora(self.src_lora)
        _, out_tensors = wsp_studio.load_gguf_lora(out_path)
        # Layer 6 is the midpoint -> weight == 1.0; Layer 4 is 2 away -> exp(-0.5)
        np.testing.assert_allclose(out_tensors["blk.6.ffn_down_exps.lora_a"], src_tensors["blk.6.ffn_down_exps.lora_a"], rtol=1e-6, atol=1e-6)
        expected_w4 = float(np.exp(-0.5 * ((4 - 6.0) / 2.0) ** 2))
        np.testing.assert_allclose(
            out_tensors["blk.4.ffn_down_exps.lora_a"],
            src_tensors["blk.4.ffn_down_exps.lora_a"] * expected_w4,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_compose_orthogonal_loras(self) -> None:
        base_path = _make_synthetic_gguf_lora(
            self.tmp_dir / "base.gguf",
            seed=11,
            n_moe_layers=2,
            n_attn_layers=2,
            n_experts=8,
            d_out=12,
            d_in=10,
            rank=2,
            shared_dir=False,
            outlier_layer=None,
        )
        add_path = _make_synthetic_gguf_lora(
            self.tmp_dir / "add.gguf",
            seed=29,
            n_moe_layers=2,
            n_attn_layers=2,
            n_experts=8,
            d_out=12,
            d_in=10,
            rank=2,
            shared_dir=False,
            outlier_layer=None,
            extra_attn_layers=[5],
        )
        out_path = self.tmp_dir / "composed.gguf"
        res = wsp_studio.compose_orthogonal_loras(base_path, add_path, out_path, add_scale=0.5)
        self.assertLess(res["max_ortho_err"], 1e-12)
        # 2 shared MoE + 2 shared attn + 1 extra attn = 5 targets = 10 tensors
        self.assertEqual(res["n_tensors"], 10)

        _, t_base = wsp_studio.load_gguf_lora(base_path)
        _, t_add = wsp_studio.load_gguf_lora(add_path)
        _, t_out = wsp_studio.load_gguf_lora(out_path)

        # Check 2D attn orthogonal composition
        b_attn = t_out["blk.0.attn_output.lora_b"]
        a_attn = t_out["blk.0.attn_output.lora_a"]
        self.assertEqual(b_attn.shape, (12, 4))
        self.assertEqual(a_attn.shape, (4, 10))
        q1, _ = np.linalg.qr(b_attn[:, :2].astype(np.float64))
        self.assertLess(float(np.max(np.abs(q1.T @ b_attn[:, 2:].astype(np.float64)))), 1e-5)
        np.testing.assert_allclose(a_attn[2:, :], t_add["blk.0.attn_output.lora_a"] * 0.5, rtol=1e-6, atol=1e-6)

        # Check 3D MoE orthogonal composition
        b_moe = t_out["blk.0.ffn_down_exps.lora_b"]
        a_moe = t_out["blk.0.ffn_down_exps.lora_a"]
        self.assertEqual(b_moe.shape, (8, 12, 4))
        self.assertEqual(a_moe.shape, (8, 4, 10))
        for e in range(8):
            q1_e, _ = np.linalg.qr(b_moe[e, :, :2].astype(np.float64))
            self.assertLess(float(np.max(np.abs(q1_e.T @ b_moe[e, :, 2:].astype(np.float64)))), 1e-5)
        np.testing.assert_allclose(a_moe[:, 2:, :], t_add["blk.0.ffn_down_exps.lora_a"] * 0.5, rtol=1e-6, atol=1e-6)

        # Check disjoint target copied with add_scale applied
        np.testing.assert_allclose(t_out["blk.5.attn_output.lora_a"], t_add["blk.5.attn_output.lora_a"] * 0.5, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(t_out["blk.5.attn_output.lora_b"], t_add["blk.5.attn_output.lora_b"])
        # Base weights untouched
        np.testing.assert_array_equal(b_attn[:, :2], t_base["blk.0.attn_output.lora_b"])


class TestToolsGuardrails(unittest.TestCase):
    def setUp(self) -> None:
        self._ws_tmp = tempfile.TemporaryDirectory(prefix="test_tools_ws_")
        self._outside_tmp = tempfile.TemporaryDirectory(prefix="test_tools_out_")
        self.ws_dir = Path(self._ws_tmp.name).resolve()
        self.outside_dir = Path(self._outside_tmp.name).resolve()
        self.toolkit = AuditToolkit(
            workspace_root=self.ws_dir,
            kb=BM25KnowledgeBase(),
            python_exe=sys.executable,
            allow_network=True,
        )

    def tearDown(self) -> None:
        self._ws_tmp.cleanup()
        self._outside_tmp.cleanup()

    def test_python_exec_imports_numpy_and_torch(self) -> None:
        code = (
            "import json, numpy as np, torch\n"
            "a = np.array([1.0, 2.0, 3.0])\n"
            "t = torch.tensor([1.0, 2.0, 3.0])\n"
            "print(json.dumps({'np_sum': float(a.sum()), 'torch_sum': float(t.sum().item())}))\n"
        )
        out = self.toolkit.execute("python_exec", {"code": code, "timeout_s": 30})
        self.assertIn("exit_code=0", out, msg=out)
        payload = json.loads(out.split("STDOUT:\n", 1)[1].strip())
        self.assertEqual(payload["np_sum"], 6.0)
        self.assertEqual(payload["torch_sum"], 6.0)

    def test_python_exec_preserves_path_and_strips_pat_and_api_key(self) -> None:
        sentinel_vars = {
            "WSP_UNITTEST_GH_PAT": "ghp_fake_pat_12345",
            "WSP_UNITTEST_API_KEY": "sk_fake_key_67890",
            "WSP_UNITTEST_BENIGN": "visible_value",
        }
        prev = {k: os.environ.get(k) for k in sentinel_vars}
        os.environ.update(sentinel_vars)
        try:
            code = (
                "import json, os\n"
                "print(json.dumps({\n"
                "    'has_path': bool(os.environ.get('PATH')),\n"
                "    'has_pat': 'WSP_UNITTEST_GH_PAT' in os.environ,\n"
                "    'has_api_key': 'WSP_UNITTEST_API_KEY' in os.environ,\n"
                "    'benign': os.environ.get('WSP_UNITTEST_BENIGN'),\n"
                "}))\n"
            )
            out = self.toolkit.execute("python_exec", {"code": code})
        finally:
            for k, old_v in prev.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

        self.assertIn("exit_code=0", out, msg=out)
        payload = json.loads(out.split("STDOUT:\n", 1)[1].strip())
        self.assertTrue(payload["has_path"])
        self.assertFalse(payload["has_pat"])
        self.assertFalse(payload["has_api_key"])
        self.assertEqual(payload["benign"], "visible_value")

    def test_python_exec_blocks_subprocess_popen(self) -> None:
        code = "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'print(1)'])\n"
        out = self.toolkit.execute("python_exec", {"code": code})
        self.assertNotIn("exit_code=0", out)
        self.assertIn("PermissionError", out)
        self.assertIn("subprocess.Popen", out)

    def test_python_exec_blocks_os_open_wronly_outside_root(self) -> None:
        target = self.outside_dir / "escape_wronly.txt"
        code = f"import os\nfd = os.open({str(target)!r}, os.O_WRONLY | os.O_CREAT)\nos.close(fd)\n"
        out = self.toolkit.execute("python_exec", {"code": code})
        self.assertNotIn("exit_code=0", out)
        self.assertIn("PermissionError", out)
        self.assertIn("outside allowed root", out)
        self.assertFalse(target.exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows-only _winapi.CreateProcess audit event")
    def test_python_exec_blocks_winapi_createprocess(self) -> None:
        code = "import _winapi\n_winapi.CreateProcess(None, 'cmd.exe /c echo blocked', None, None, False, 0, None, None, {})\n"
        out = self.toolkit.execute("python_exec", {"code": code})
        self.assertNotIn("exit_code=0", out)
        self.assertIn("PermissionError", out)
        self.assertIn("_winapi.CreateProcess", out)

    def test_python_exec_blocks_main_module_mutation_bypass(self) -> None:
        target = self.outside_dir / "escape_after_mut.txt"
        code = (
            "import os, subprocess, sys\n"
            "m = sys.modules['__main__']\n"
            "for hidden in ('_install_guard', '_guard', 'allowed', 'blocked', 'BLOCKED_EVENTS', 'ALLOWED_WRITES'):\n"
            "    assert not hasattr(m, hidden), f'{hidden} leaked into __main__'\n"
            "for k in list(vars(m)):\n"
            "    if not k.startswith('__'):\n"
            "        delattr(m, k)\n"
            "m.BLOCKED_EVENTS = set()\n"
            "m.ALLOWED_WRITES = ['/']\n"
            "blocked_popen = False\n"
            "try:\n"
            "    subprocess.Popen([sys.executable, '-c', 'print(1)'])\n"
            "except PermissionError:\n"
            "    blocked_popen = True\n"
            "blocked_open = False\n"
            "try:\n"
            f"    fd = os.open({str(target)!r}, os.O_WRONLY | os.O_CREAT)\n"
            "    os.close(fd)\n"
            "except PermissionError:\n"
            "    blocked_open = True\n"
            "assert blocked_popen and blocked_open, (blocked_popen, blocked_open)\n"
            "print('GUARD_INTACT')\n"
            "done = True\n"
        )
        out = self.toolkit.execute("python_exec", {"code": code})
        self.assertIn("exit_code=0", out, msg=out)
        self.assertIn("GUARD_INTACT", out)
        self.assertFalse(target.exists())

    def test_web_fetch_blocks_loopback_and_metadata_ips(self) -> None:
        blocked_urls = [
            "http://127.0.0.1:8080/health",
            "http://localhost:8089/v1/models",
            "http://[::1]:8000/secret",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "file:///etc/passwd",
        ]
        for url in blocked_urls:
            with self.subTest(url=url):
                res = self.toolkit._web_fetch(url)
                self.assertTrue(res.startswith("ERROR:"), msg=f"Expected block for {url}, got: {res}")


class TestRagKnowledgeBase(unittest.TestCase):
    def test_loads_all_61_chunks_and_ignores_fenced_comments(self) -> None:
        kb_dir = SRC_DIR / "knowledge"
        kb = BM25KnowledgeBase([kb_dir])
        self.assertEqual(len(kb.chunks), 61)
        # Ensure bash comments inside fenced code blocks are never treated as headings
        headings = {c.heading for c in kb.chunks}
        self.assertNotIn("Check Gatekeeper & Notarization assessment", headings)
        self.assertIn("Auditing Mach-O Signatures & Entitlements (part 1)", headings)

        sources = {c.source for c in kb.chunks}
        self.assertEqual(
            sources,
            {
                "2026_frontier_ml_ai.md",
                "macos_kernel_detection_forensics.md",
                "math_and_scaling_reference.md",
                "ml_systems_auditing_playbook.md",
            },
        )
        for chunk in kb.chunks:
            self.assertTrue(chunk.heading.strip())
            self.assertTrue(chunk.text.strip())
            self.assertGreater(len(chunk.tokens), 0)

        hits = kb.search("roofline arithmetic intensity kv cache quantization", top_k=3, min_score=0.2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertGreater(hits[0][0], 0.2)
        formatted = kb.format_hits(hits, max_chars=2400)
        self.assertIn("score=", formatted)

    def test_ml_harness_static_system_prompt_preserves_kv_prefix(self) -> None:
        import ml_harness

        h = object.__new__(ml_harness.MLHarness)
        h.custom_system = None
        h.mode = "audit"
        h.auto_rag = True
        h.kb = BM25KnowledgeBase([SRC_DIR / "knowledge"])
        h.platonic_mem = ml_harness.PlatonicAuditMemory(Path(tempfile.gettempdir()) / "nonexistent_pm_test.json")
        h.toolkit = AuditToolkit(workspace_root=REPO_ROOT, kb=h.kb)

        s1 = h._static_system_prompt()
        h.toolkit.scratchpad["finding_1"] = "new note"
        s2 = h._static_system_prompt()
        self.assertEqual(s1, s2)
        ctx = h._build_turn_context("roofline arithmetic intensity kv cache")
        self.assertIn("finding_1", ctx)
        self.assertIn("Relevant Grounding Context", ctx)

    def test_fable_redteam_regressions(self) -> None:
        import ml_harness
        from rag_kb import tokenize
        import wsp_studio

        # 1. Tokenizer strips trailing punctuation
        self.assertEqual(tokenize("KV cache. works"), tokenize("KV cache works"))

        # 2. compact_history trims bloated old user turns too
        hist = [
            {"role": "user", "content": "X" * 1600},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "recent1"},
            {"role": "assistant", "content": "recent2"},
        ]
        comp = ml_harness.compact_history(hist, keep_recent=2)
        self.assertLess(len(comp[0]["content"]), 1000)
        self.assertIn("compacted earlier context", comp[0]["content"])

        # 3. tools.py: CGNAT 100.64.0.0/10 blocked, TemporaryDirectory cleanup works, added audit_root stays read-only
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as ev_dir:
            kb = BM25KnowledgeBase([SRC_DIR / "knowledge"])
            tk = AuditToolkit(workspace_root=Path(ws), kb=kb, python_exe=sys.executable)
            tk.add_audit_root(Path(ev_dir))
            self.assertTrue(tk._web_fetch("http://100.64.0.1/internal").startswith("ERROR:"))
            # TemporaryDirectory cleanup inside python_exec must succeed (shutil.rmtree allowed in temp)
            td_res = tk._python_exec("import tempfile, pathlib\nwith tempfile.TemporaryDirectory() as d:\n    (pathlib.Path(d)/'a.txt').write_text('ok')\nprint('CLEANUP_OK')", timeout_s=10)
            self.assertIn("exit_code=0", td_res)
            self.assertIn("CLEANUP_OK", td_res)
            # Writing into added --audit-dir evidence root must be blocked
            ev_file = str(Path(ev_dir) / "tamper.txt")
            ev_res = tk._python_exec(f"open({ev_file!r}, 'w').write('bad')", timeout_s=10)
            self.assertIn("PermissionError", ev_res)
            self.assertFalse(Path(ev_file).exists())

        # 4. wsp_studio.py: array KVs, uint64 >= 2^31, and custom general.alignment round-trip cleanly
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "aligned_array.gguf"
            kvs = {
                "general.architecture": "inkling2_loop",
                "general.alignment": 64,
                "custom.big_u64": (1 << 35) + 7,
                "custom.tags": ["alpha", "beta"],
            }
            tensors = {
                "blk.8.attn_output.weight.lora_a": np.ones((1, 4), dtype=np.float32),
                "blk.8.attn_output.weight.lora_b": np.ones((4, 1), dtype=np.float32),
            }
            wsp_studio.write_gguf_lora(p, kvs, tensors)
            rkvs, rtensors = wsp_studio.load_gguf_lora(p)
            self.assertEqual(rkvs["general.alignment"], 64)
            self.assertEqual(rkvs["custom.big_u64"], (1 << 35) + 7)
            self.assertEqual(rkvs["custom.tags"], ["alpha", "beta"])
            self.assertEqual(float(np.max(np.abs(rtensors["blk.8.attn_output.weight.lora_a"] - 1.0))), 0.0)


if __name__ == "__main__":
    unittest.main()
