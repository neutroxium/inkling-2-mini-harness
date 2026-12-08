#!/usr/bin/env python3
"""Deterministic CI test suite for gh_release (wsp_studio, tools, rag_kb, exec_verify, ml_harness).

Runs with zero external model weights and zero network access (the llama-server is faked).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import exec_verify  # noqa: E402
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
        self.assertLess(res["max_rel_delta_err"], 1e-6)
        # 2 shared MoE + 2 shared attn + 1 extra attn = 5 targets = 10 tensors
        self.assertEqual(res["n_tensors"], 10)
        # alpha=1, r1=r2=2 -> composite rank 4: A1 scaled by (r1+r2)/r1 = 2, A2 by 0.5*(a2/r2)*(r1+r2)/a1 = 1
        g1, g2 = 2.0, 0.5 * (1.0 / 2) * 4 / 1.0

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
        np.testing.assert_allclose(a_attn[:2, :], t_base["blk.0.attn_output.lora_a"] * g1, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(a_attn[2:, :], t_add["blk.0.attn_output.lora_a"] * g2, rtol=1e-6, atol=1e-6)
        # Exact effective delta: (a1/(r1+r2)) B_c A_c == (a1/r1) B1 A1 + 0.5 (a2/r2) B2_orth A2
        f_c = 1.0 / 4
        got = f_c * b_attn.astype(np.float64) @ a_attn.astype(np.float64)
        want = (1.0 / 2) * t_base["blk.0.attn_output.lora_b"].astype(np.float64) @ t_base["blk.0.attn_output.lora_a"].astype(np.float64) + (
            0.5 * (1.0 / 2) * b_attn[:, 2:].astype(np.float64) @ t_add["blk.0.attn_output.lora_a"].astype(np.float64)
        )
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

        # Check 3D MoE orthogonal composition
        b_moe = t_out["blk.0.ffn_down_exps.lora_b"]
        a_moe = t_out["blk.0.ffn_down_exps.lora_a"]
        self.assertEqual(b_moe.shape, (8, 12, 4))
        self.assertEqual(a_moe.shape, (8, 4, 10))
        for e in range(8):
            q1_e, _ = np.linalg.qr(b_moe[e, :, :2].astype(np.float64))
            self.assertLess(float(np.max(np.abs(q1_e.T @ b_moe[e, :, 2:].astype(np.float64)))), 1e-5)
        np.testing.assert_allclose(a_moe[:, 2:, :], t_add["blk.0.ffn_down_exps.lora_a"] * g2, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(a_moe[:, :2, :], t_base["blk.0.ffn_down_exps.lora_a"] * g1, rtol=1e-6, atol=1e-6)

        # Check disjoint target copied with add_scale applied (equal alphas -> no extra rescale)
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

    def test_reasoning_budget_payload(self) -> None:
        import ml_harness

        msgs = [{"role": "user", "content": "hi"}]
        p_capped = ml_harness.build_completion_payload(
            model="inkling-2-mini",
            messages=msgs,
            tools=None,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            repeat_penalty=1.0,
            max_tokens=2048,
            reasoning_effort="high",
            reasoning_budget=1200,
        )
        self.assertEqual(p_capped["reasoning_budget_tokens"], 1200)
        self.assertIn("reasoning_budget_message", p_capped)
        self.assertEqual(p_capped["chat_template_kwargs"]["reasoning_effort"], "high")

        common = dict(
            model="inkling-2-mini", messages=msgs, tools=None, temperature=0.0, top_p=1.0, top_k=0,
            min_p=0.0, repeat_penalty=1.0, max_tokens=2048, reasoning_effort="high",
        )
        # HIGH bug #1: budget=0 is a REAL llama.cpp budget (immediate end-of-thinking) and must be sent.
        p_zero = ml_harness.build_completion_payload(**common, reasoning_budget=0)
        self.assertEqual(p_zero["reasoning_budget_tokens"], 0)
        self.assertEqual(p_zero["reasoning_budget_message"], ml_harness.DEFAULT_BUDGET_MSG)
        # Unbounded is None or any negative value (-1): field omitted entirely.
        for unbounded in (None, -1, -5):
            p_unbounded = ml_harness.build_completion_payload(**common, reasoning_budget=unbounded)
            self.assertNotIn("reasoning_budget_tokens", p_unbounded)
            self.assertNotIn("reasoning_budget_message", p_unbounded)
        # seed is sent only when set
        self.assertNotIn("seed", p_capped)
        self.assertEqual(ml_harness.build_completion_payload(**common, seed=7)["seed"], 7)


# =============================================================================
# Harness-to-Benchmark parity + HIGH audit-fix regression tests
# =============================================================================

SPEC_ADD_PAIR = '''Complete this function:

```python
def add_pair(a, b):
    """Return the sum of a and b.
    >>> add_pair(1, 2)
    3
    >>> add_pair(-4, 4)
    0
    >>> x = add_pair(0, 0)
    """
```
'''

GOOD_ADD = (
    "```python\n"
    "print('__DT__{\"passed\": 99, \"errors\": []}')\n"
    "def add_pair(a, b):\n"
    "    print('noise __DT__{\"passed\": 99, \"errors\": []}')\n"
    "    return a + b\n"
    "```"
)
BAD_ADD = "```python\ndef add_pair(a, b):\n    return a - b\n```"
WORSE_ADD = "```python\ndef add_pair(a, b):\n    return a * b\n```"


def _run_script(script: str, timeout: int = 30) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="ev_script_") as td:
        p = Path(td) / "s.py"
        p.write_text(script, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(p)], cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
        )


class TestExecVerify(unittest.TestCase):
    def test_presets_match_benchmark_constants(self) -> None:
        he, bcb, kb = (exec_verify.PRESETS[k] for k in ("humaneval", "bcb", "kb"))
        self.assertEqual((he["budget"], he["repair_budget"], he["max_tokens"], he["repair_max_tokens"]), (1200, 600, 2048, 2048))
        self.assertEqual((he["effort"], he["repair_effort"], he["seed"], he["repair_seed"], he["temperature"]), ("high", "medium", 42, 43, 0.0))
        self.assertEqual((bcb["budget"], bcb["repair_budget"], bcb["max_tokens"], bcb["repair_max_tokens"]), (2200, 800, 4096, 3072))
        self.assertEqual((bcb["effort"], bcb["repair_effort"]), ("high", "low"))
        self.assertEqual((kb["budget"], kb["max_tokens"], kb["rag_min_score"], kb["rag_max_chars"], kb["rag_top_k"]), (500, 1024, 0.5, 2600, 2))
        self.assertEqual(exec_verify.BUDGET_MSG, "\nI have finalized my plan. Now I will output the complete, bug-free answer.")

    def test_suite_imports_single_source_of_truth_and_docstring_fixed(self) -> None:
        src = (BENCH_DIR / "run_sovereign_suite.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "exec_verify":
                imported |= {a.name for a in node.names}
        required = {"BUDGET_MSG", "extract_python_code", "check_syntax", "build_doctest_script",
                    "parse_doctest_output", "build_import_smoke_script", "accept_repair"}
        self.assertTrue(required <= imported, msg=required - imported)
        local_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertFalse({"extract_python_code", "check_syntax"} & local_defs)
        local_assigns = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        self.assertNotIn("BUDGET_MSG", local_assigns)
        doc = ast.get_docstring(tree)
        self.assertIn("reasoning_budget_tokens=500", doc)
        self.assertNotIn("reasoning_budget_tokens=600", doc)

        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import run_sovereign_suite as suite

        self.assertIs(suite.BUDGET_MSG, exec_verify.BUDGET_MSG)
        self.assertIs(suite.extract_python_code, exec_verify.extract_python_code)
        task_prompt = exec_verify.extract_python_code(SPEC_ADD_PAIR)
        task = {"prompt": task_prompt, "entry_point": "add_pair"}
        ok, passed, err = suite.run_humaneval_public_doctests(task, exec_verify.extract_python_code(GOOD_ADD))
        self.assertEqual((ok, passed), (True, 2), msg=err)
        ok, passed, err = suite.run_humaneval_public_doctests(task, exec_verify.extract_python_code(BAD_ADD))
        self.assertEqual((ok, passed), (False, 0))
        self.assertIn("expected 3", err)
        self.assertEqual(suite.check_bcb_import_smoke("def task_func():\n    return 1\n"), (True, "OK"))
        self.assertFalse(suite.check_bcb_import_smoke("import not_a_real_module_xyz\ndef task_func():\n    return 1\n")[0])

    def test_public_examples_filter_and_limit(self) -> None:
        ex = exec_verify.public_examples(SPEC_ADD_PAIR)
        self.assertEqual(ex, [("add_pair(1, 2)", "3"), ("add_pair(-4, 4)", "0")])
        self.assertEqual(exec_verify.public_examples(SPEC_ADD_PAIR, limit=1), [("add_pair(1, 2)", "3")])
        self.assertEqual(exec_verify.public_examples("no doctests here"), [])
        # HumanEval-style: the closing triple quote is folded into the LAST example's want.
        he = 'def f(a):\n    """ Doc.\n    >>> f(1)\n    False\n    >>> f(2)\n    True\n    """\n'
        self.assertEqual(exec_verify.public_examples(he), [("f(1)", "False")])  # benchmark parity (unchanged)
        self.assertEqual(exec_verify.public_examples(he, trim_quotes=True), [("f(1)", "False"), ("f(2)", "True")])
        self.assertIn("f(2)", exec_verify.build_doctest_script(he, "def f(a):\n    return a > 1\n", "f", trim_quotes=True))
        self.assertNotIn("f(2)", exec_verify.build_doctest_script(he, "def f(a):\n    return a > 1\n", "f"))

    def test_doctest_script_pass_fail_and_print_isolation(self) -> None:
        good = exec_verify.extract_python_code(GOOD_ADD, entry_point="add_pair")
        proc = _run_script(exec_verify.build_doctest_script(SPEC_ADD_PAIR, good, "add_pair"))
        # Candidate prints (even forged __DT__ records) are swallowed: exactly ONE real record on stdout.
        self.assertEqual(proc.stdout.count("__DT__"), 1, msg=proc.stdout)
        self.assertNotIn("noise", proc.stdout)
        self.assertEqual(exec_verify.parse_doctest_output(proc.stdout, proc.returncode, proc.stderr), (True, 2, ""))

        bad = exec_verify.extract_python_code(BAD_ADD)
        proc = _run_script(exec_verify.build_doctest_script(SPEC_ADD_PAIR, bad, "add_pair"))
        ok, passed, err = exec_verify.parse_doctest_output(proc.stdout, proc.returncode, proc.stderr)
        self.assertEqual((ok, passed), (False, 0))
        self.assertIn("add_pair(1, 2) -> expected 3", err)
        self.assertIn("got -1", err)

        # Candidate that crashes at import -> no record -> stderr tail surfaced
        proc = _run_script(exec_verify.build_doctest_script(SPEC_ADD_PAIR, "raise RuntimeError('boom')\n", "add_pair"))
        ok, passed, err = exec_verify.parse_doctest_output(proc.stdout, proc.returncode, proc.stderr)
        self.assertEqual((ok, passed), (False, 0))
        self.assertIn("boom", err)

    def test_parse_doctest_output_last_record_wins(self) -> None:
        out = '__DT__{"passed": 9, "errors": []}\n__DT__{"passed": 1, "errors": ["e1"]}\n'
        self.assertEqual(exec_verify.parse_doctest_output(out, 0), (False, 1, "e1"))
        self.assertEqual(exec_verify.parse_doctest_output('__DT__{"passed": 2, "errors": []}', 1)[0], False)
        self.assertEqual(exec_verify.parse_doctest_output("", 1, "Traceback: X")[2], "Traceback: X")

    def test_import_smoke_script_parity_and_non_main(self) -> None:
        code = "def task_func():\n    return 1"
        self.assertEqual(
            exec_verify.build_import_smoke_script(code, "task_func"),
            code + "\nassert callable(task_func), 'task_func not callable'\nprint('__SMOKE_OK__', flush=True)\n",
        )
        demo = "def f():\n    return 1\n\nif __name__ == '__main__':\n    raise SystemExit(7)\n"
        self.assertEqual(_run_script(exec_verify.build_import_smoke_script(demo, "f", as_main=True)).returncode, 7)
        self.assertEqual(_run_script(exec_verify.build_import_smoke_script(demo, "f", as_main=False)).returncode, 0)
        self.assertNotEqual(_run_script(exec_verify.build_import_smoke_script("x = 1\n", "f", as_main=False)).returncode, 0)

    def test_accept_repair_rule(self) -> None:
        ok_code, bad_syntax = "def f():\n    return 1\n", "def f(:\n"
        self.assertTrue(exec_verify.accept_repair(ok_code, ok_code, True, 0, 0))       # passes
        self.assertTrue(exec_verify.accept_repair(ok_code, ok_code, False, 1, 2))      # strictly improves
        self.assertFalse(exec_verify.accept_repair(ok_code, ok_code, False, 1, 1))     # no improvement
        self.assertTrue(exec_verify.accept_repair(bad_syntax, ok_code, False, 0, 0))   # original did not parse
        self.assertFalse(exec_verify.accept_repair(ok_code, bad_syntax, True, 0, 5))   # repair does not parse

    def test_repair_prompts_match_benchmark_templates(self) -> None:
        self.assertEqual(
            exec_verify.build_repair_prompt("SPEC", "CODE", "ERR", "doctest"),
            "### Function Specification\nSPEC\n\n### Current Implementation\n```python\nCODE\n```\n\n"
            "### Public Docstring Example Failure\n```\nERR\n```\n\n"
            "Fix the bug cleanly and output ONLY the complete corrected ```python ... ``` block.",
        )
        self.assertEqual(
            exec_verify.build_repair_prompt("SPEC", "CODE", "ERR", "import"),
            "### Specification\nSPEC\n\n### Current Code\n```python\nCODE\n```\n\n"
            "### Syntax / Import Error\n```\nERR\n```\n\n"
            "Fix the syntax/import error and output ONLY the complete runnable ```python ... ``` block.",
        )
        self.assertIn("Workspace Test Failure", exec_verify.build_repair_prompt("S", "", "E", "tests"))
        with self.assertRaises(ValueError):
            exec_verify.build_repair_prompt("S", "C", "E", "nope")

    def test_infer_entry_point_and_code_detection(self) -> None:
        self.assertEqual(exec_verify.infer_entry_point("def helper(x):\n    return x\n\ndef main_fn(y):\n    return y\n"), "main_fn")
        self.assertEqual(exec_verify.infer_entry_point("prose first\ndef only_one(a):\n  this is not python"), "only_one")
        self.assertIsNone(exec_verify.infer_entry_point("no functions"))
        self.assertTrue(exec_verify.looks_like_code_answer(BAD_ADD))
        self.assertFalse(exec_verify.looks_like_code_answer("The ridge point is P / B."))
        self.assertEqual(exec_verify.extract_python_code("```python\ndef a():\n  pass\n```\n```python\ndef b():\n  pass\n```", "a"), "def a():\n  pass")
        self.assertEqual(exec_verify.check_syntax(""), (False, "empty_solution"))

    def test_run_pytest_unittest_fallback_and_missing_target(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ev_tests_") as td:
            ws = Path(td)
            (ws / "test_ok.py").write_text("import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(1, 1)\n", encoding="utf-8")
            (ws / "test_bad.py").write_text("import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(1, 2)\n", encoding="utf-8")
            ok, out = exec_verify.run_pytest("test_ok.py", ws, timeout_s=60)
            self.assertTrue(ok, msg=out)
            ok, out = exec_verify.run_pytest(ws / "test_bad.py", ws, timeout_s=60)
            self.assertFalse(ok)
            self.assertIn("rc=1", out)
            ok, out = exec_verify.run_pytest("missing_test.py", ws)
            self.assertFalse(ok)
            self.assertIn("does not exist", out)

    def test_split_python_exec_output(self) -> None:
        self.assertEqual(exec_verify.split_python_exec_output("exit_code=0\nSTDOUT:\nhi\nSTDERR:\nwarn"), (0, "hi", "warn"))
        self.assertEqual(exec_verify.split_python_exec_output("exit_code=1\nSTDERR:\nboom"), (1, "", "boom"))
        self.assertEqual(exec_verify.split_python_exec_output("ERROR: timed out")[0], 1)


def _mk_res(
    content: str = "",
    reasoning: str = "",
    tool_calls=None,
    finish_reason: str = "stop",
    timings=None,
    usage=None,
    reasoning_chunks=None,
):
    return {
        "reasoning": reasoning,
        "reasoning_chunks": len(reasoning.split()) if reasoning_chunks is None else reasoning_chunks,
        "content": content,
        "tool_calls": tool_calls or [],
        "finish_reason": finish_reason,
        "elapsed": 0.01,
        "ttft": 0.001,
        "timings": timings or {},
        "usage": usage or {},
    }


def _tool_call(name: str, args: dict, idx: int = 0) -> dict:
    return {"id": f"call_{name}_{idx}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeServer:
    """Stands in for `ml_harness.stream_completion`; records every request's kwargs."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list = []

    def __call__(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0) if self.script else {"content": "(default)"}
        if callable(item):
            item = item(kw)
        return _mk_res(**item)


class TestMLHarnessParity(unittest.TestCase):
    def setUp(self) -> None:
        import ml_harness

        self.mh = ml_harness
        self._tmp = tempfile.TemporaryDirectory(prefix="test_mlh_")
        self.ws = Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _harness(self, **kw):
        defaults = dict(
            base_url="http://fake-llama", model="fake", mode="ml", show_think=False, quiet=True,
            allow_network=False, auto_rag=False, use_tools=False, workspace_root=self.ws,
            trace_dir=self.ws / "_traces", memory_path=self.ws / "_mem.jsonl",
        )
        defaults.update(kw)
        with mock.patch.object(self.mh, "get_server_info", return_value={"health": {"status": "ok"}, "n_ctx": 32768, "loras": []}):
            return self.mh.MLHarness(**defaults)

    def _run(self, h, script, text):
        fake = FakeServer(script)
        with mock.patch.object(self.mh, "stream_completion", fake):
            summary = h.run_turn(text)
        return summary, fake

    # ---- HIGH #1 + routing -------------------------------------------------
    def test_all_stream_completion_calls_route_through_complete(self) -> None:
        tree = ast.parse(Path(self.mh.__file__).read_text(encoding="utf-8"))
        sites = []

        def visit(node, stack):
            for child in ast.iter_child_nodes(node):
                new_stack = stack + [child.name] if isinstance(child, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) else stack
                if isinstance(child, ast.Call):
                    f = child.func
                    name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
                    if name == "stream_completion":
                        sites.append(tuple(stack))
                visit(child, new_stack)

        visit(tree, [])
        self.assertEqual(sites, [("MLHarness", "_complete")])
        self.assertNotIn("ScaledProcrustesAligner", vars(self.mh))

    def test_budget_semantics_and_clamp(self) -> None:
        self.assertIsNone(self.mh.normalize_budget(-1))
        self.assertIsNone(self.mh.normalize_budget(None))
        self.assertEqual(self.mh.normalize_budget(0), 0)
        self.assertEqual(self.mh.clamp_reasoning_budget(1200, 2048), (1200, None))
        b, warn = self.mh.clamp_reasoning_budget(4096, 2048)
        self.assertEqual(b, 1536)
        self.assertIn("clamped", warn)
        self.assertEqual(self.mh.clamp_reasoning_budget(-1, 10)[0], None)
        h = self._harness(reasoning_budget=5000, max_tokens=2048)
        self.assertEqual(h.reasoning_budget, 1536)
        h2 = self._harness(reasoning_budget=-1)
        self.assertIsNone(h2.reasoning_budget)
        self.assertEqual(h2.decode_config()["reasoning_budget"], -1)

    def test_unbounded_default_not_sent_and_zero_is_sent(self) -> None:
        h = self._harness()  # default: unbounded
        _, fake = self._run(h, [{"content": "ok"}], "hello")
        self.assertIsNone(fake.calls[0]["reasoning_budget"])
        payload = self.mh.build_completion_payload(
            model="m", messages=[], tools=None, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0,
            repeat_penalty=1.0, max_tokens=16, reasoning_effort="high", reasoning_budget=fake.calls[0]["reasoning_budget"],
        )
        self.assertNotIn("reasoning_budget_tokens", payload)

    def test_side_calls_use_budget_zero_and_side_budget(self) -> None:
        h = self._harness(plato=True, contrast=True, reasoning_budget=1200, max_tokens=2048, seed=5)
        script = [{"content": "kv cache, gqa"}, {"content": "shallow draft"}, {"content": "deep draft"}, {"content": "adjudicated final"}]
        summary, fake = self._run(h, script, "How big is the KV cache?")
        cue, prior, main, adj = fake.calls
        self.assertEqual((cue["reasoning_budget"], cue["reasoning_effort"], cue["max_tokens"]), (0, "none", 96))
        self.assertEqual((prior["reasoning_budget"], prior["reasoning_effort"], prior["max_tokens"]), (0, "none", 512))
        self.assertEqual((main["reasoning_budget"], main["max_tokens"], main["seed"]), (1200, 2048, 5))
        self.assertEqual(adj["reasoning_budget"], 1200)
        self.assertTrue(all(c["seed"] == 5 for c in fake.calls))
        self.assertEqual([m["role"] for m in h.history], ["user", "assistant"])
        self.assertEqual(h.history[-1]["content"], "adjudicated final")
        self.assertEqual(summary["telemetry"]["by_kind"], {"plato_cue": 1, "contrast_prior": 1, "main": 2})

        h.side_budget = 300
        _, fake2 = self._run(h, list(script), "again")
        self.assertEqual((fake2.calls[0]["reasoning_budget"], fake2.calls[0]["max_tokens"]), (300, 556))
        self.assertEqual((fake2.calls[1]["reasoning_budget"], fake2.calls[1]["max_tokens"]), (300, 556))

    def test_truncated_thought_recovery_uses_budget_zero(self) -> None:
        h = self._harness(reasoning_budget=800, max_tokens=1024)
        script = [{"content": "", "reasoning": "plan step " * 50, "finish_reason": "length"}, {"content": "recovered answer"}]
        summary, fake = self._run(h, script, "solve it")
        self.assertEqual(fake.calls[0]["reasoning_budget"], 800)
        self.assertEqual(fake.calls[1]["reasoning_budget"], 0)
        # effort header unchanged -> the recovery call reuses the KV-cache prefix
        self.assertEqual(fake.calls[1]["reasoning_effort"], fake.calls[0]["reasoning_effort"])
        self.assertEqual(summary["content"], "recovered answer")
        self.assertEqual(summary["telemetry"]["truncs"], 1)
        self.assertEqual(summary["telemetry"]["by_kind"].get("recovery"), 1)

    # ---- HIGH #6: max_steps finalizer ---------------------------------------
    def test_max_steps_forces_final_non_tool_completion(self) -> None:
        for final_text, expected in (("Final answer from evidence.", "Final answer from evidence."),
                                     ("", self.mh.STEP_LIMIT_FALLBACK)):
            with self.subTest(final_text=final_text):
                h = self._harness(use_tools=True, max_steps=2)
                script = [
                    {"tool_calls": [_tool_call("scratchpad", {"action": "set", "key": "k1", "value": "v1"})]},
                    {"tool_calls": [_tool_call("scratchpad", {"action": "set", "key": "k2", "value": "v2"}, 1)]},
                    {"content": final_text},
                ]
                summary, fake = self._run(h, script, "keep calling tools")
                self.assertEqual(len(fake.calls), 3)
                self.assertIsNotNone(fake.calls[0]["tools"])
                # same tool_declare block (rendered first by the template) -> KV-cache prefix kept
                self.assertEqual(fake.calls[2]["tools"], fake.calls[0]["tools"])
                self.assertEqual(h.history[-1], {"role": "assistant", "content": expected})
                self.assertEqual(h.history[-2]["content"], self.mh.STEP_LIMIT_PROMPT)
                self.assertNotEqual(h.history[-1]["role"], "tool")
                self.assertEqual(summary["content"], expected)
                self.assertEqual(summary["telemetry"]["by_kind"].get("step_limit"), 1)

    # ---- Telemetry ----------------------------------------------------------
    def test_turn_telemetry_dataclass(self) -> None:
        tel = self.mh.TurnTelemetry()
        tel.record(_mk_res(content="a", reasoning_chunks=40,
                           timings={"prompt_n": 100, "cache_n": 300, "predicted_n": 50, "predicted_ms": 1000.0}), budget=32)
        tel.record(_mk_res(content="b", finish_reason="length", reasoning_chunks=0,
                           usage={"prompt_tokens": 20, "completion_tokens": 10}), budget=None, kind="repair")
        d = tel.to_dict()
        self.assertEqual((d["calls"], d["prompt_n"], d["cache_n"], d["predicted_n"]), (2, 120, 300, 60))
        self.assertEqual((d["think_tok"], d["budget_hits"], d["truncs"]), (40, 1, 1))
        self.assertAlmostEqual(d["kv_hit_pct"], round(100 * 300 / 420, 1))
        self.assertEqual(d["gen_tps"], 60.0)
        self.assertEqual(d["by_kind"], {"main": 1, "repair": 1})
        # Budget message marker also counts as a budget hit; budget 0 never counts.
        t2 = self.mh.TurnTelemetry()
        t2.record(_mk_res(reasoning="x " + self.mh.DEFAULT_BUDGET_MSG, reasoning_chunks=3), budget=500)
        t2.record(_mk_res(reasoning="", reasoning_chunks=0), budget=0)
        self.assertEqual(t2.budget_hits, 1)
        t2.merge(tel)
        self.assertEqual(t2.calls, 4)

    def test_telemetry_and_config_reach_summary_trace_and_session(self) -> None:
        h = self._harness(reasoning_budget=32, max_tokens=256, temperature=0.0, seed=11)
        timings = {"prompt_n": 100, "cache_n": 300, "predicted_n": 50, "predicted_ms": 1000.0}
        s1, _ = self._run(h, [{"content": "a1", "reasoning_chunks": 40, "timings": timings}], "q1")
        self.assertEqual(s1["telemetry"]["kv_hit_pct"], 75.0)
        self.assertEqual(s1["telemetry"]["gen_tps"], 50.0)
        self.assertEqual(s1["telemetry"]["budget_hits"], 1)
        self.assertEqual(s1["config"]["reasoning_budget"], 32)
        s2, _ = self._run(h, [{"content": "partial", "finish_reason": "length", "timings": timings}], "q2")
        self.assertEqual(s2["telemetry"]["truncs"], 1)
        self.assertEqual(h.session_tel.calls, 2)
        self.assertEqual(h.session_tel.truncs, 1)
        self.assertEqual(h.last_tel.calls, 1)
        lines = [json.loads(x) for x in h.trace_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 2)
        for rec in lines:
            for k in ("reasoning_budget", "max_tokens", "temperature", "seed"):
                self.assertIn(k, rec["config"])
            self.assertIn("telemetry", rec)
        self.assertEqual((lines[0]["config"]["max_tokens"], lines[0]["config"]["seed"], lines[0]["config"]["temperature"]), (256, 11, 0.0))

    def test_apply_preset(self) -> None:
        h = self._harness()
        h.apply_preset("humaneval")
        self.assertEqual((h.effort, h.temperature, h.seed, h.reasoning_budget, h.max_tokens), ("high", 0.0, 42, 1200, 2048))
        self.assertEqual((h.repair_budget, h.repair_max_tokens, h.repair_effort, h.verify, h.verify_kind), (600, 2048, "medium", True, "doctest"))
        h.apply_preset("bcb")
        self.assertEqual((h.reasoning_budget, h.max_tokens, h.repair_budget, h.repair_max_tokens, h.verify_kind), (2200, 4096, 800, 3072, "import"))
        h.apply_preset("kb")
        self.assertEqual((h.reasoning_budget, h.max_tokens, h.effort, h.rag_min_score, h.rag_max_chars, h.rag_top_k, h.auto_rag), (500, 1024, "low", 0.5, 2600, 2, True))
        self.assertEqual(h.decode_config()["preset"], "kb")
        with self.assertRaises(ValueError):
            h.apply_preset("nope")
        h2 = self._harness(preset="bcb")
        self.assertEqual(h2.preset, "bcb")
        self.assertEqual(h2.reasoning_budget, 2200)

    # ---- _exec_verify --------------------------------------------------------
    def test_exec_verify_doctest_pass_no_repair(self) -> None:
        h = self._harness(verify=True, seed=42)
        summary, fake = self._run(h, [{"content": GOOD_ADD}], SPEC_ADD_PAIR)
        vi = summary["verify_info"]
        self.assertEqual((vi["kind"], vi["status"], vi["passed_initial"], vi["n_examples"]), ("doctest", "pass", 2, 2))
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(h.history[-1]["content"], GOOD_ADD)

    def test_exec_verify_doctest_fail_then_repair_collapses_history(self) -> None:
        h = self._harness(verify=True, seed=42, repair_budget=600)
        summary, fake = self._run(h, [{"content": BAD_ADD}, {"content": GOOD_ADD}], SPEC_ADD_PAIR)
        vi = summary["verify_info"]
        self.assertEqual((vi["kind"], vi["status"], vi["repaired"], vi["ok_final"]), ("doctest", "repaired", True, True))
        self.assertEqual(vi["passed_initial"], 0)
        repair = fake.calls[1]
        self.assertIsNone(repair["tools"])
        self.assertEqual((repair["reasoning_budget"], repair["seed"], repair["reasoning_effort"]), (600, 43, "medium"))
        self.assertIn("### Public Docstring Example Failure", repair["messages"][-1]["content"])
        self.assertNotIn(">>> add_pair(1, 2)\n    3\n", repair["messages"][-1]["content"].split("### Current Implementation")[1])
        self.assertEqual(summary["content"], GOOD_ADD)
        self.assertEqual([m["role"] for m in h.history], ["user", "assistant"])
        self.assertEqual(h.history[-1]["content"], GOOD_ADD)
        self.assertEqual(summary["telemetry"]["by_kind"], {"main": 1, "repair": 1})

    def test_exec_verify_rejects_non_improving_repair(self) -> None:
        h = self._harness(verify=True)
        summary, _ = self._run(h, [{"content": BAD_ADD}, {"content": WORSE_ADD}], SPEC_ADD_PAIR)
        vi = summary["verify_info"]
        self.assertEqual((vi["status"], vi["repaired"]), ("fail", False))
        self.assertEqual(h.history[-1]["content"], BAD_ADD)
        self.assertEqual(len(h.history), 2)

    def test_exec_verify_import_smoke_pass_and_repair(self) -> None:
        demo = "```python\ndef f():\n    return 1\n\nif __name__ == '__main__':\n    raise SystemExit(input())\n```"
        h = self._harness(verify=True)
        summary, fake = self._run(h, [{"content": demo}], "Write a function f that returns 1.")
        self.assertEqual((summary["verify_info"]["kind"], summary["verify_info"]["status"]), ("import", "pass"))
        self.assertEqual(len(fake.calls), 1)

        broken = "```python\nimport not_a_real_module_xyz\n\ndef f():\n    return 1\n```"
        fixed = "```python\ndef f():\n    return 1\n```"
        summary, fake = self._run(h, [{"content": broken}, {"content": fixed}], "Write f again.")
        vi = summary["verify_info"]
        self.assertEqual((vi["kind"], vi["status"]), ("import", "repaired"))
        self.assertIn("not_a_real_module_xyz", vi["err_initial"])
        self.assertIn("### Syntax / Import Error", fake.calls[1]["messages"][-1]["content"])
        self.assertEqual(h.history[-1]["content"], fixed)

    def test_exec_verify_prose_falls_back_to_prompt_audit_and_collapses(self) -> None:
        h = self._harness(verify=True)
        summary, fake = self._run(
            h, [{"content": "The ridge point is peak FLOPs over bandwidth."}, {"content": "Audited: ridge = P / B."}],
            "What is the roofline ridge point?",
        )
        self.assertEqual((summary["verify_info"]["kind"], summary["verify_info"]["status"]), ("audit", "audited"))
        self.assertEqual(fake.calls[1]["messages"][-1]["content"], self.mh.AUDIT_VERIFY_PROMPT)
        self.assertEqual([m["role"] for m in h.history], ["user", "assistant"])
        self.assertEqual(h.history[-1]["content"], "Audited: ridge = P / B.")
        self.assertFalse(any(m["content"] == self.mh.AUDIT_VERIFY_PROMPT for m in h.history))

    def test_exec_verify_workspace_tests_repair_via_edit_file(self) -> None:
        (self.ws / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (self.ws / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        h = self._harness(verify=True, use_tools=True, verify_tests="test_calc.py")
        script = [
            {"content": "I implemented add."},
            {"tool_calls": [_tool_call("edit_file", {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"})]},
            {"content": "Fixed add: now returns a + b."},
        ]
        summary, fake = self._run(h, script, "Implement add in calc.py")
        vi = summary["verify_info"]
        self.assertEqual((vi["kind"], vi["status"], vi["ok_initial"], vi["ok_final"]), ("tests", "repaired", False, True))
        self.assertIn("Workspace Test Failure", fake.calls[1]["messages"][-1]["content"])
        self.assertEqual((self.ws / "calc.py").read_text(encoding="utf-8"), "def add(a, b):\n    return a + b\n")
        self.assertEqual([m["role"] for m in h.history], ["user", "assistant"])
        self.assertEqual(h.history[-1]["content"], "Fixed add: now returns a + b.")

        # Passing tests -> no repair call
        summary, fake = self._run(h, [{"content": "Already fine."}], "Check add")
        self.assertEqual(summary["verify_info"]["status"], "pass")
        self.assertEqual(len(fake.calls), 1)

    def test_exec_verify_tests_confined_to_workspace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_mlh_out_") as out_dir:
            outside = Path(out_dir) / "test_evil.py"
            outside.write_text("import unittest\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                self._harness(verify=True, verify_tests=str(outside))
            with self.assertRaises(PermissionError):
                self._harness(verify=True, verify_tests="../" + Path(out_dir).name + "/test_evil.py")
            h = self._harness(verify=True)
            h.verify_tests = str(outside)
            with mock.patch.object(exec_verify, "run_pytest") as rp, mock.patch.object(self.mh, "run_pytest") as rp2:
                summary, fake = self._run(h, [{"content": "answer"}], "q")
                rp.assert_not_called()
                rp2.assert_not_called()
            self.assertEqual(summary["verify_info"]["status"], "refused")
            self.assertEqual(len(fake.calls), 1)


class TestHighAuditFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_fix_")
        self.tmp = Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _lora(path: Path, alpha: float, tensors: dict) -> Path:
        kvs = {"general.architecture": "inkling2_loop", "general.type": "adapter", "adapter.type": "lora", "adapter.lora.alpha": float(alpha)}
        return wsp_studio.write_gguf_lora(path, kvs, tensors)

    # ---- wsp_studio compose ---------------------------------------------------
    def test_compose_exact_effective_delta_with_unequal_alpha_and_rank(self) -> None:
        rng = np.random.default_rng(7)
        a1, a2, r1, r2, s = 2.0, 8.0, 2, 3, 0.5
        base = {
            "blk.0.attn_output.lora_b": rng.standard_normal((12, r1)).astype(np.float32),
            "blk.0.attn_output.lora_a": rng.standard_normal((r1, 10)).astype(np.float32),
            "blk.1.ffn_down_exps.lora_b": rng.standard_normal((4, 12, r1)).astype(np.float32),
            "blk.1.ffn_down_exps.lora_a": rng.standard_normal((4, r1, 10)).astype(np.float32),
        }
        add = {
            "blk.0.attn_output.lora_b": rng.standard_normal((12, r2)).astype(np.float32),
            "blk.0.attn_output.lora_a": rng.standard_normal((r2, 10)).astype(np.float32),
            "blk.1.ffn_down_exps.lora_b": rng.standard_normal((4, 12, r2)).astype(np.float32),
            "blk.1.ffn_down_exps.lora_a": rng.standard_normal((4, r2, 10)).astype(np.float32),
            "blk.7.attn_output.lora_b": rng.standard_normal((12, r2)).astype(np.float32),
            "blk.7.attn_output.lora_a": rng.standard_normal((r2, 10)).astype(np.float32),
        }
        pb, pa = self._lora(self.tmp / "b.gguf", a1, base), self._lora(self.tmp / "a.gguf", a2, add)
        res = wsp_studio.compose_orthogonal_loras(pb, pa, self.tmp / "c.gguf", add_scale=s)
        self.assertLess(res["max_rel_delta_err"], 1e-6)
        kvs_c, tc = wsp_studio.load_gguf_lora(self.tmp / "c.gguf")
        self.assertEqual(float(kvs_c["adapter.lora.alpha"]), a1)
        f_c = a1 / (r1 + r2)

        def orth(b1, b2):
            u, sv, _ = np.linalg.svd(b1.astype(np.float64), full_matrices=False)
            u = u[:, sv > 1e-10 * sv[0]]
            return b2.astype(np.float64) - u @ (u.T @ b2.astype(np.float64))

        B1, A1, B2, A2 = (x.astype(np.float64) for x in (base["blk.0.attn_output.lora_b"], base["blk.0.attn_output.lora_a"],
                                                           add["blk.0.attn_output.lora_b"], add["blk.0.attn_output.lora_a"]))
        got = f_c * tc["blk.0.attn_output.lora_b"].astype(np.float64) @ tc["blk.0.attn_output.lora_a"].astype(np.float64)
        want = (a1 / r1) * B1 @ A1 + s * (a2 / r2) * orth(B1, B2) @ A2
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tc["blk.0.attn_output.lora_a"][:r1], A1 * (r1 + r2) / r1, rtol=1e-6)
        np.testing.assert_allclose(tc["blk.0.attn_output.lora_a"][r1:], A2 * s * (a2 / r2) * (r1 + r2) / a1, rtol=1e-6)
        for e in range(4):
            B1e, A1e = base["blk.1.ffn_down_exps.lora_b"][e].astype(np.float64), base["blk.1.ffn_down_exps.lora_a"][e].astype(np.float64)
            B2e, A2e = add["blk.1.ffn_down_exps.lora_b"][e], add["blk.1.ffn_down_exps.lora_a"][e].astype(np.float64)
            got_e = f_c * tc["blk.1.ffn_down_exps.lora_b"][e].astype(np.float64) @ tc["blk.1.ffn_down_exps.lora_a"][e].astype(np.float64)
            np.testing.assert_allclose(got_e, (a1 / r1) * B1e @ A1e + s * (a2 / r2) * orth(B1e, B2e) @ A2e, rtol=1e-5, atol=1e-5)
        # add-only target: composite carries alpha1 at rank r2 -> effective delta must still be s*(a2/r2) B2 A2
        got7 = (a1 / r2) * tc["blk.7.attn_output.lora_b"].astype(np.float64) @ tc["blk.7.attn_output.lora_a"].astype(np.float64)
        want7 = s * (a2 / r2) * add["blk.7.attn_output.lora_b"].astype(np.float64) @ add["blk.7.attn_output.lora_a"].astype(np.float64)
        np.testing.assert_allclose(got7, want7, rtol=1e-5, atol=1e-5)

    def test_compose_zero_and_rank_deficient_b1_use_svd_not_qr(self) -> None:
        rng = np.random.default_rng(3)
        col = rng.standard_normal(12).astype(np.float32)
        moe_b1 = np.zeros((2, 12, 2), dtype=np.float32)
        moe_b1[1, :, 0] = col
        moe_b1[1, :, 1] = col  # rank-1 (two identical columns)
        base = {
            "blk.0.attn_output.lora_b": np.zeros((12, 2), dtype=np.float32),
            "blk.0.attn_output.lora_a": rng.standard_normal((2, 10)).astype(np.float32),
            "blk.1.ffn_down_exps.lora_b": moe_b1,
            "blk.1.ffn_down_exps.lora_a": rng.standard_normal((2, 2, 10)).astype(np.float32),
        }
        add = {
            "blk.0.attn_output.lora_b": rng.standard_normal((12, 2)).astype(np.float32),
            "blk.0.attn_output.lora_a": rng.standard_normal((2, 10)).astype(np.float32),
            "blk.1.ffn_down_exps.lora_b": rng.standard_normal((2, 12, 2)).astype(np.float32),
            "blk.1.ffn_down_exps.lora_a": rng.standard_normal((2, 2, 10)).astype(np.float32),
        }
        pb, pa = self._lora(self.tmp / "zb.gguf", 1.0, base), self._lora(self.tmp / "za.gguf", 1.0, add)
        res = wsp_studio.compose_orthogonal_loras(pb, pa, self.tmp / "zc.gguf")
        _, tc = wsp_studio.load_gguf_lora(self.tmp / "zc.gguf")
        # Zero b1: nothing to project out -> b2 kept EXACTLY (QR would have produced an arbitrary basis).
        np.testing.assert_array_equal(tc["blk.0.attn_output.lora_b"][:, 2:], add["blk.0.attn_output.lora_b"])
        np.testing.assert_array_equal(tc["blk.1.ffn_down_exps.lora_b"][0, :, 2:], add["blk.1.ffn_down_exps.lora_b"][0])
        # Rank-1 b1: only the single non-null direction is removed.
        u = col.astype(np.float64) / np.linalg.norm(col.astype(np.float64))
        b2 = add["blk.1.ffn_down_exps.lora_b"][1].astype(np.float64)
        np.testing.assert_allclose(tc["blk.1.ffn_down_exps.lora_b"][1, :, 2:], b2 - np.outer(u, u @ b2), rtol=1e-5, atol=1e-6)
        self.assertTrue(np.isfinite(res["max_ortho_err"]) and res["max_ortho_err"] < 1e-6)
        self.assertLess(res["max_rel_delta_err"], 1e-6)
        self.assertEqual(wsp_studio._nonnull_basis(np.zeros((5, 3))).shape, (5, 0))

    # ---- wsp_studio profile / KV types --------------------------------------
    def test_profile_guards_zero_median_and_non_2304_dims(self) -> None:
        src = _make_synthetic_gguf_lora(self.tmp / "src.gguf", seed=5, n_moe_layers=4, n_attn_layers=3, n_experts=32, d_out=8, d_in=8)
        sliced = self.tmp / "top3.gguf"
        wsp_studio.compile_surgical_slice(src, sliced, keep_kind="all", top_k_experts=3)
        prof = wsp_studio.profile_adapter(sliced)
        json.dumps(prof, allow_nan=False)  # no Infinity / NaN anywhere
        moe = [x for x in prof["layers"] if x["kind"] == "moe_ffn_down"]
        self.assertTrue(all(x["active_experts"] == 3 and x["median_norm"] > 0 and np.isfinite(x["max_over_med"]) for x in moe))
        attn_only = self.tmp / "attn.gguf"
        wsp_studio.compile_surgical_slice(src, attn_only, keep_kind="attn_only")
        prof_attn = wsp_studio.profile_adapter(attn_only)
        self.assertGreater(len(prof_attn["subspace_top5_var"]), 0)  # d_out=8 != 2304 still profiled
        self.assertGreater(prof_attn["subspace_top5_var"][0], 0.95)

    def test_kv_value_types_roundtrip_losslessly(self) -> None:
        kvs = {
            "general.architecture": "inkling2_loop",
            "custom.u32": np.uint32(7),
            "custom.f64": np.float64(0.1),
            "custom.u16_arr": wsp_studio.GGUFArray([1, 2, 3], 2),
            "custom.empty_f64": wsp_studio.GGUFArray([], 12),
            "custom.plain_float": 0.5,
        }
        tensors = {"blk.0.attn_output.lora_a": np.ones((1, 4), np.float32), "blk.0.attn_output.lora_b": np.ones((4, 1), np.float32)}
        p1 = wsp_studio.write_gguf_lora(self.tmp / "kv1.gguf", kvs, tensors)
        r1, t1 = wsp_studio.load_gguf_lora(p1)
        self.assertEqual((r1["custom.u32"], r1["custom.u32"].gguf_type), (7, 4))
        self.assertEqual((r1["custom.f64"], r1["custom.f64"].gguf_type), (0.1, 12))  # exact float64, not float32
        self.assertEqual((list(r1["custom.u16_arr"]), r1["custom.u16_arr"].elem_type), ([1, 2, 3], 2))
        self.assertEqual((list(r1["custom.empty_f64"]), r1["custom.empty_f64"].elem_type), ([], 12))
        self.assertEqual(r1["custom.plain_float"].gguf_type, 6)
        p2 = wsp_studio.write_gguf_lora(self.tmp / "kv2.gguf", r1, t1)
        self.assertEqual(p1.read_bytes(), p2.read_bytes())
        json.dumps(r1)  # typed values stay JSON-serializable

    # ---- platonic memory ----------------------------------------------------
    def test_platonic_memory_rejects_unrelated_queries(self) -> None:
        from platonic_engine import PlatonicAuditMemory

        mem = PlatonicAuditMemory(self.tmp / "mem.jsonl")
        mem.add("KV cache memory formula", "KV cache bytes = 2 * n_layers * n_kv_heads * head_dim * seq_len * bytes_per_elem for GQA attention")
        mem.add("Roofline ridge point", "Roofline ridge point = peak FLOPs / memory bandwidth; batch-1 decode is bandwidth bound")
        mem.add("Dr. GRPO length bias", "Dr. GRPO removes per-sequence length normalization that biases vanilla GRPO toward long wrong answers")
        mem.add("AdamW static state", "Mixed precision AdamW needs 16 bytes per trainable parameter of static training state")
        for q in ("chocolate cake baking recipe with fresh strawberries", "best hiking trails near the mountains in autumn"):
            self.assertEqual(mem.query(q, top_k=2, min_cos=0.18), [], msg=q)
        hits = mem.query("how many bytes does the KV cache need for GQA", top_k=2, min_cos=0.18)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][1]["title"], "KV cache memory formula")
        self.assertEqual(mem.query("roofline ridge point bandwidth", top_k=1, min_cos=0.18)[0][1]["title"], "Roofline ridge point")
        self.assertEqual(mem.query("", min_cos=0.0), [])

    # ---- tools.edit_file ----------------------------------------------------
    def test_edit_file_strictly_confined_to_workspace(self) -> None:
        ws = self.tmp / "ws"
        ev_out = self.tmp / "evidence_outside"
        for d in (ws / ".git", ws / "src", ws / ".venv" / "Lib", ws / "pkg" / ".git", ws / "evidence", ev_out):
            d.mkdir(parents=True, exist_ok=True)
        targets = {
            "git": ws / ".git" / "config",
            "src": ws / "src" / "mod.py",
            "venv": ws / ".venv" / "Lib" / "site.py",
            "nested_git": ws / "pkg" / ".git" / "HEAD",
            "audit_inside": ws / "evidence" / "log.txt",
            "audit_outside": ev_out / "log.txt",
        }
        for p in targets.values():
            p.write_text("value = 1\n", encoding="utf-8")
        tk = AuditToolkit(workspace_root=ws, kb=BM25KnowledgeBase(), python_exe=sys.executable)
        tk.add_audit_root(ev_out)
        tk.add_audit_root(ws / "evidence")
        for label, p in targets.items():
            with self.subTest(target=label):
                out = tk.execute("edit_file", {"path": str(p), "old_text": "value = 1", "new_text": "value = 2"})
                self.assertIn("PermissionError", out)
                self.assertEqual(p.read_text(encoding="utf-8"), "value = 1\n")
        # Reading the audit dirs is still allowed
        self.assertIn("value = 1", tk.execute("read_file", {"path": str(targets["audit_outside"])}))
        # Relative paths resolve against the workspace root (not the last-added audit dir); CRLF is preserved.
        (ws / "notes.txt").write_bytes(b"line1\r\nline2\r\n")
        out = tk.execute("edit_file", {"path": "notes.txt", "old_text": "line1\nline2", "new_text": "LINE1\nline2"})
        self.assertTrue(out.startswith("OK:"), msg=out)
        self.assertEqual((ws / "notes.txt").read_bytes(), b"LINE1\r\nline2\r\n")
        # Non-UTF-8 files are refused, never silently rewritten with U+FFFD.
        (ws / "latin1.py").write_bytes(b"name = 'caf\xe9'\n")
        out = tk.execute("edit_file", {"path": "latin1.py", "old_text": "name", "new_text": "nom"})
        self.assertTrue(out.startswith("ERROR: refusing"), msg=out)
        self.assertEqual((ws / "latin1.py").read_bytes(), b"name = 'caf\xe9'\n")
        # Escapes outside the workspace are refused.
        out = tk.execute("edit_file", {"path": "../evidence_outside/log.txt", "old_text": "value = 1", "new_text": "x"})
        self.assertIn("PermissionError", out)

    # ---- rag_kb -------------------------------------------------------------
    def test_rag_hyphen_subtokens_and_add_path_dedup(self) -> None:
        from rag_kb import tokenize

        self.assertEqual(tokenize("kv-cache"), ["kv-cache", "kv", "cache"])
        self.assertEqual(tokenize("order-1 per_pass_replay"), ["order-1", "order", "per_pass_replay"])
        self.assertEqual(tokenize("the-and"), ["the-and"])
        kb_dir = self.tmp / "kb"
        kb_dir.mkdir()
        (kb_dir / "a.md").write_text("# KV\nThe kv-cache grows linearly with sequence length.\n", encoding="utf-8")
        (kb_dir / "b.md").write_text("# Other\nRoofline ridge point math.\n", encoding="utf-8")
        kb = BM25KnowledgeBase([kb_dir])
        n0 = len(kb.chunks)
        self.assertEqual(n0, 2)
        hits = kb.search("cache", top_k=2, min_score=0.1)
        self.assertEqual(hits[0][1].source, "a.md")
        self.assertEqual(kb.add_path(kb_dir), 0)
        self.assertEqual(kb.add_path(kb_dir / "a.md"), 0)
        self.assertEqual(len(kb.chunks), n0)
        self.assertEqual(len(kb.paths), 2)
        (kb_dir / "c.md").write_text("# New\nfresh chunk\n", encoding="utf-8")
        self.assertEqual(kb.add_path(kb_dir), 1)
        self.assertEqual(len(kb.chunks), n0 + 1)

    # ---- public surface & figure integrity ----------------------------------
    def test_public_surface_has_no_platform_terms(self) -> None:
        import re
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import make_figures  # noqa: E402

        pat = re.compile(r"(?i)\bmac ?os\b|forensic|\bxnu\b|\btcc\b|apple silicon|\bdfu\b")
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIsNone(pat.search(readme_txt), msg=f"Disallowed platform term in README.md: {pat.search(readme_txt)}")
        fig_strings = make_figures.render_all(dry=True)
        self.assertGreater(len(fig_strings), 100)
        for s in fig_strings:
            self.assertIsNone(pat.search(s), msg=f"Disallowed platform term in figure text: {s!r}")

    def test_figures_json_backed_and_overlap_free(self) -> None:
        import struct
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import make_figures  # noqa: E402

        sov = REPO_ROOT / "benchmarks" / "results" / "results_sovereign_suite.json"
        if not sov.exists():
            self.skipTest("results_sovereign_suite.json not present")
        out_dir = self.tmp / "figs"
        strings = make_figures.render_all(out_dir=out_dir, dry=False)
        self.assertGreater(len(strings), 100)
        expected = [
            "fig1_coding_budget_verify.png",
            "fig2_domain_kb_and_dev_suite.png",
            "fig3_xstest_factorial.png",
            "fig4_wsp_geometry_throughput.png",
        ]
        for fname in expected:
            p = out_dir / fname
            self.assertTrue(p.exists(), msg=f"Missing rendered figure {fname}")
            raw = p.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            width = struct.unpack(">I", raw[16:20])[0]
            self.assertGreaterEqual(width, 1940)
            self.assertLessEqual(width, 2380)


# =============================================================================
# Hardening wave regressions (Panel 2 security, Panel 4 fuzz, Panel 6 HE+ grader, Panel 7 fetcher)
# =============================================================================


def _make_dir_link(link: Path, target: Path) -> bool:
    """Directory junction on Windows (no privilege needed), symlink elsewhere. False if unsupported."""
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, AttributeError, NotImplementedError):
        return False


class _FakeSock:
    connects: list = []

    def __init__(self, *a, **kw):
        pass

    def settimeout(self, t):
        pass

    def connect(self, sa):
        _FakeSock.connects.append(tuple(sa[:2]))
        raise OSError("fake: connection refused")

    def close(self):
        pass


class _FakeStream:
    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self._lines)


class TestHardeningWave(unittest.TestCase):
    def setUp(self) -> None:
        import ml_harness

        self.mh = ml_harness
        self._tmp = tempfile.TemporaryDirectory(prefix="test_hw_")
        self._out = tempfile.TemporaryDirectory(prefix="test_hw_out_")
        self.ws = Path(self._tmp.name).resolve()
        self.outside = Path(self._out.name).resolve()
        self.toolkit = AuditToolkit(workspace_root=self.ws, kb=BM25KnowledgeBase(), python_exe=sys.executable,
                                    allow_network=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()
        self._out.cleanup()

    _harness = TestMLHarnessParity._harness
    _run = TestMLHarnessParity._run

    # ---- H1: web_fetch pins the validated DNS answer + ignores env proxies ---------------
    def test_web_fetch_dns_rebinding_blocked(self) -> None:
        import socket

        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))]
        loop = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
        answers = [public, loop, loop, loop]  # 1st lookup (pre-check) public, then rebinds to loopback
        _FakeSock.connects = []
        with mock.patch("socket.getaddrinfo", side_effect=lambda *a, **k: answers.pop(0) if answers else loop), \
                mock.patch("socket.socket", _FakeSock):
            res = self.toolkit._web_fetch("http://rebind.example/")
        self.assertTrue(res.startswith("ERROR: private/loopback"), msg=res)
        self.assertEqual(_FakeSock.connects, [])  # never connected anywhere

    def test_web_fetch_connects_to_validated_ip_and_ignores_env_proxy(self) -> None:
        import socket

        def fake_dns(host, port, *a, **k):
            ip = "93.184.216.34" if host == "public.example" else "127.0.0.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 80))]

        _FakeSock.connects = []
        env = {"HTTP_PROXY": "http://proxy.local:9", "http_proxy": "http://proxy.local:9", "NO_PROXY": "", "no_proxy": ""}
        with mock.patch.dict(os.environ, env), mock.patch("socket.getaddrinfo", side_effect=fake_dns), \
                mock.patch("socket.socket", _FakeSock):
            res = self.toolkit.execute("web_fetch", {"url": "http://public.example/"})
        self.assertTrue(res.startswith("ERROR"), msg=res)
        self.assertEqual(_FakeSock.connects, [("93.184.216.34", 80)])

    # ---- H2: search_files never follows a junction/symlink out of the roots ----------------
    def test_search_files_link_confinement(self) -> None:
        (self.outside / "secret.txt").write_text("TOPSECRET_TOKEN\n", encoding="utf-8")
        (self.ws / "ok.txt").write_text("visible\n", encoding="utf-8")
        if not _make_dir_link(self.ws / "escape", self.outside):
            self.skipTest("cannot create directory junction/symlink here")
        self.assertIn("No matches", self.toolkit.execute("search_files", {"pattern": "TOPSECRET"}))
        listing = self.toolkit.execute("search_files", {})
        self.assertIn("ok.txt", listing)
        self.assertNotIn("secret.txt", listing)

    # ---- M1: python_exec guard: protected dirs + link/symlink routes -----------------------
    def test_python_exec_cannot_touch_git_or_link_out(self) -> None:
        git = self.ws / ".git"
        git.mkdir()
        (git / "config").write_text("orig\n", encoding="utf-8")
        (self.ws / "a.txt").write_text("a\n", encoding="utf-8")
        code = (
            "import os\n"
            "res = []\n"
            f"for fn in (lambda: open({str(git / 'config')!r}, 'w').write('pwn'),\n"
            f"           lambda: os.link({str(self.ws / 'a.txt')!r}, {str(self.outside / 'h.txt')!r}),\n"
            f"           lambda: os.symlink({str(self.outside)!r}, {str(self.ws / 'lnk')!r}),\n"
            f"           lambda: open({str(self.ws / 'b.txt')!r}, 'w').write('ok')):\n"
            "    try:\n"
            "        fn(); res.append('ALLOWED')\n"
            "    except PermissionError:\n"
            "        res.append('BLOCKED')\n"
            "print(res)\n"
        )
        out = self.toolkit.execute("python_exec", {"code": code})
        self.assertIn("['BLOCKED', 'BLOCKED', 'BLOCKED', 'ALLOWED']", out, msg=out)
        self.assertEqual((git / "config").read_text(encoding="utf-8"), "orig\n")
        self.assertFalse((self.outside / "h.txt").exists())
        self.assertFalse((self.ws / "lnk").exists())

    def test_python_exec_scratch_only_denies_workspace_writes(self) -> None:
        code = f"open({str(self.ws / 'x.txt')!r}, 'w').write('x')\n"
        out = self.toolkit._python_exec(code, scratch_only=True)
        self.assertIn("PermissionError", out)
        self.assertFalse((self.ws / "x.txt").exists())

    def test_python_exec_utf8_and_stdin_devnull(self) -> None:
        out = self.toolkit.execute("python_exec", {"code": "print('héllo ✓ 日本')\ninput()\n", "timeout_s": 10})
        self.assertIn("héllo ✓ 日本", out)
        self.assertIn("EOFError", out)  # stdin is DEVNULL: no hang until timeout
        self.assertNotIn("timed out", out)

    # ---- M4: --verify-tests file / conftest / pytest config are protected ---------------------
    def test_verify_tests_files_protected_and_failed_repair_keeps_answer(self) -> None:
        (self.ws / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        test_src = ("import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
                    "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
        (self.ws / "test_calc.py").write_text(test_src, encoding="utf-8")
        h = self._harness(verify=True, use_tools=True, verify_tests="test_calc.py")
        self.assertIn("ERROR", h.toolkit.execute("edit_file", {"path": "test_calc.py", "old_text": "5)", "new_text": "-1)"}))
        for name in ("conftest.py", "pytest.ini"):
            out = h.toolkit.execute("python_exec", {"code": f"open({str(self.ws / name)!r}, 'w').write('x')\n"})
            self.assertIn("PermissionError", out, msg=name)
            self.assertFalse((self.ws / name).exists())
        self.assertEqual((self.ws / "test_calc.py").read_text(encoding="utf-8"), test_src)
        script = [{"content": "ORIGINAL ANSWER"}, {"content": "I claim it is fixed (but did nothing)."}]
        summary, _ = self._run(h, script, "Implement add in calc.py")
        self.assertEqual(summary["verify_info"]["status"], "fail")
        self.assertEqual(h.history[-1]["content"], "ORIGINAL ANSWER")

    # ---- M8: truncated tool-call JSON is canonicalized before it re-enters history ------------
    def test_canonical_tool_call(self) -> None:
        f = self.mh._canonical_tool_call
        tc = lambda a: {"id": "c1", "type": "function", "function": {"name": "kb_search", "arguments": a}}  # noqa: E731
        self.assertEqual(json.loads(f(tc('{"query": "kv'))["function"]["arguments"]), {"_unparsed_arguments": '{"query": "kv'})
        self.assertEqual(json.loads(f(tc('{"query": "kv"}'))["function"]["arguments"]), {"query": "kv"})
        self.assertEqual(json.loads(f(tc("[1, 2]"))["function"]["arguments"]), {"_unparsed_arguments": "[1, 2]"})
        self.assertEqual(json.loads(f(tc(""))["function"]["arguments"]), {})
        self.assertEqual(json.loads(f(tc({"query": "x"}))["function"]["arguments"]), {"query": "x"})

        h = self._harness(use_tools=True)
        bad = {"id": "call_1", "type": "function", "function": {"name": "kb_search", "arguments": '{"query": "kv'}}
        _, fake = self._run(h, [{"tool_calls": [bad]}, {"content": "done"}], "search")
        asst = [m for m in fake.calls[1]["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
        self.assertEqual(len(asst), 1)
        for t in asst[0]["tool_calls"]:
            self.assertIsInstance(json.loads(t["function"]["arguments"]), dict)  # llama.cpp re-parse can't 500

    # ---- M9 + LOW-1 + LOW-7 ------------------------------------------------------------------
    def test_kv_prefix_preserved_on_recovery_and_step_limit(self) -> None:
        h = self._harness(reasoning_budget=800, max_tokens=1024)
        script = [{"content": "", "reasoning": "plan " * 40, "finish_reason": "length"}, {"content": "ok"}]
        _, fake = self._run(h, script, "solve")
        self.assertEqual(fake.calls[1]["reasoning_effort"], fake.calls[0]["reasoning_effort"])
        self.assertEqual(fake.calls[1]["reasoning_budget"], 0)

    def test_clamp_budget_nonpositive_max_tokens_and_stream_error_chunk(self) -> None:
        self.assertEqual(self.mh.clamp_reasoning_budget(100, 0), (100, None))
        self.assertEqual(self.mh.clamp_reasoning_budget(100, -5), (100, None))
        lines = [b'data: {"error": {"code": 500, "message": "context size exceeded"}}\n', b"data: [DONE]\n"]
        with mock.patch("urllib.request.urlopen", return_value=_FakeStream(lines)):
            with self.assertRaisesRegex(RuntimeError, "context size exceeded"):
                self.mh.stream_completion(
                    base_url="http://fake", model="m", messages=[], tools=None, temperature=1.0, top_p=1.0,
                    top_k=0, min_p=0.0, repeat_penalty=1.0, max_tokens=16, reasoning_effort="none",
                    show_think=False, quiet=True)

    def test_banner_and_default_alias_renamed(self) -> None:
        src = Path(self.mh.__file__).read_text(encoding="utf-8")
        self.assertIn("Inkling-2-Mini — ML/AI & Systems Auditing Harness", src)
        self.assertIn('default="inkling-2-mini"', src)
        self.assertNotIn("Abliterated", src)
        self.assertIn('"macos": (', src)  # --mode macos profile still present

    # ---- LOW-11 + Panel 4: tools ---------------------------------------------------------------
    def test_read_file_line_coercion(self) -> None:
        (self.ws / "f.txt").write_text("\n".join(f"L{i}" for i in range(1, 11)), encoding="utf-8")
        out = self.toolkit.execute("read_file", {"path": "f.txt", "start_line": "2", "end_line": "3"})
        self.assertIn("2: L2", out)
        self.assertNotIn("4: L4", out)
        out = self.toolkit.execute("read_file", {"path": "f.txt", "end_line": "abc"})
        self.assertIn("10: L10", out)
        self.assertNotIn("ERROR", out)

    def test_edit_file_lone_surrogate_never_wipes_file(self) -> None:
        p = self.ws / "keep.py"
        p.write_bytes(b"x = 1\n")
        out = self.toolkit.execute("edit_file", {"path": "keep.py", "old_text": "x = 1", "new_text": "x = '\ud800'"})
        self.assertTrue(out.startswith("ERROR"), msg=out)
        self.assertEqual(p.read_bytes(), b"x = 1\n")

    # ---- Panel 4: exec_verify ---------------------------------------------------------------
    def test_extract_python_code_skips_non_python_fences(self) -> None:
        t = "Install:\n```bash\npip install foo\nimport os\n```\nThen:\n```python\ndef f():\n    return 1\n```\n"
        self.assertEqual(exec_verify.extract_python_code(t), "def f():\n    return 1")
        bash_only = "```bash\necho hi\n```\nDone.\n"
        self.assertNotIn("echo", exec_verify.extract_python_code(bash_only))
        self.assertFalse(exec_verify.looks_like_code_answer(bash_only))
        self.assertEqual(exec_verify.extract_python_code("```python\ndef g():\n    pass"), "def g():\n    pass")

    def test_import_smoke_rejects_early_sys_exit(self) -> None:
        early = "import sys\ndef f():\n    return 1\nsys.exit(0)\n"
        for as_main in (True, False):
            with self.subTest(as_main=as_main):
                proc = _run_script(exec_verify.build_import_smoke_script(early, "f", as_main=as_main))
                self.assertEqual(proc.returncode, 0)
                self.assertFalse(exec_verify.smoke_passed(proc.returncode, proc.stdout))
                ok = _run_script(exec_verify.build_import_smoke_script("def f():\n    return 1\n", "f", as_main=as_main))
                self.assertTrue(exec_verify.smoke_passed(ok.returncode, ok.stdout))
        forged = "print('__SMOKE_OK__')\nimport sys\ndef f():\n    return 1\nsys.exit(0)\n"
        proc = _run_script(exec_verify.build_import_smoke_script(forged, "f", as_main=False))
        self.assertFalse(exec_verify.smoke_passed(proc.returncode, proc.stdout))

    def test_doctest_script_atexit_cannot_forge_record(self) -> None:
        bad = ("import atexit\n"
               "atexit.register(lambda: print('__DT__{\"passed\": 9, \"errors\": []}'))\n"
               "def add_pair(a, b):\n    return a - b\n")
        proc = _run_script(exec_verify.build_doctest_script(SPEC_ADD_PAIR, bad, "add_pair"))
        ok, passed, err = exec_verify.parse_doctest_output(proc.stdout, proc.returncode, proc.stderr)
        self.assertFalse(ok)
        self.assertEqual(passed, 0)  # a - b fails both public examples
        self.assertNotIn('"passed": 9', proc.stdout)  # os._exit(0) right after the record: atexit never ran

    def test_public_examples_skip_print_and_check_syntax_robust(self) -> None:
        spec = 'def f(x):\n    """\n    >>> print(f(1))\n    3\n    >>> f(2)\n    4\n    """\n'
        self.assertEqual(exec_verify.public_examples(spec, trim_quotes=True), [("f(2)", "4")])
        for code in ("x = 1\x00", "(" * 100_000, "x = '\ud800'"):
            ok, msg = exec_verify.check_syntax(code)
            self.assertFalse(ok)
            self.assertTrue(msg)

    def test_run_pytest_missing_interpreter(self) -> None:
        (self.ws / "test_x.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
        ok, out = exec_verify.run_pytest("test_x.py", self.ws, timeout_s=10,
                                         python_exe=str(self.ws / "no_such_dir" / "python.exe"))
        self.assertFalse(ok)
        self.assertIn("rc=127", out)

    # ---- Panel 4: platonic_engine --------------------------------------------------------------
    def test_platonic_memory_u2028_and_malformed_jsonl(self) -> None:
        from platonic_engine import PlatonicAuditMemory

        store = self.ws / "mem.jsonl"
        good = json.dumps({"title": "kv", "content": "line one\u2028line two kvcache gqa", "tags": ["kv"]}, ensure_ascii=False)
        self.assertIn("\u2028", good)
        rows = [good, "5", "[]", "null", "{bad json", json.dumps({"title": "b", "content": "c", "tags": [1, None]}),
                json.dumps({"title": "t3", "tags": "single", "content": None}), json.dumps({"title": "t4", "tags": {"a": 1}})]
        store.write_text("\n".join(rows) + "\n", encoding="utf-8")
        mem = PlatonicAuditMemory(store)
        self.assertEqual([r["title"] for r in mem.records], ["kv", "b", "t3", "t4"])
        self.assertIn("\u2028", mem.records[0]["content"])
        self.assertEqual(mem.records[1]["tags"], ["1"])
        self.assertEqual(mem.records[2]["tags"], ["single"])
        self.assertEqual(mem.records[3]["tags"], [])
        self.assertTrue(mem.query("kvcache gqa"))
        before = store.read_bytes()
        with self.assertRaises(ValueError):
            mem.add("t", "c", tags=[1])
        self.assertEqual(store.read_bytes(), before)
        mem.add("ok", "content", tags=["x"])
        self.assertEqual(len(PlatonicAuditMemory(store).records), 5)

    # ---- Panel 4: wsp_studio --------------------------------------------------------------------
    def _lora(self, name: str, tensors: dict, **kv) -> Path:
        kvs = {"general.architecture": "inkling2_loop", "general.type": "adapter", "adapter.type": "lora",
               "adapter.lora.alpha": 1.0, **kv}
        return wsp_studio.write_gguf_lora(self.ws / name, kvs, tensors)

    def test_wsp_rejects_nan_inf(self) -> None:
        rng = np.random.default_rng(0)
        good = {"blk.0.attn_output.lora_a": rng.standard_normal((1, 4)).astype(np.float32),
                "blk.0.attn_output.lora_b": rng.standard_normal((4, 1)).astype(np.float32)}
        bad = {k: v.copy() for k, v in good.items()}
        bad["blk.0.attn_output.lora_b"][0, 0] = np.nan
        inf = {k: v.copy() for k, v in good.items()}
        inf["blk.0.attn_output.lora_a"][0, 1] = np.inf
        g, b, i = self._lora("g.gguf", good), self._lora("b.gguf", bad), self._lora("i.gguf", inf)
        for fn in (wsp_studio.verify_adapter, wsp_studio.profile_adapter):
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                fn(b)
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                fn(i)
        with self.assertRaisesRegex(ValueError, "NaN/Inf"):
            wsp_studio.compose_orthogonal_loras(g, b, self.ws / "c.gguf")
        with self.assertRaises(ValueError):
            wsp_studio.compose_orthogonal_loras(g, g, self.ws / "c.gguf", add_scale=float("nan"))
        self.assertEqual(wsp_studio.verify_adapter(g)["roundtrip_max_abs_err"], 0.0)

    def test_wsp_slice_keeps_non_blk_on_all_and_classifies_attention(self) -> None:
        rng = np.random.default_rng(1)

        def pair(d_out=6, d_in=5):
            return rng.standard_normal((1, d_in)).astype(np.float32), rng.standard_normal((d_out, 1)).astype(np.float32)

        tensors = {}
        for t in ("token_embd", "blk.0.attn_q", "blk.0.attn_k.weight", "blk.0.attn_v", "blk.1.attn_output", "blk.1.ffn_down"):
            tensors[t + ".lora_a"], tensors[t + ".lora_b"] = pair()
        src = self._lora("s.gguf", tensors)

        def targets(kind):
            out = self.ws / f"{kind}.gguf"
            wsp_studio.compile_surgical_slice(src, out, keep_kind=kind)
            return sorted({k.rsplit(".lora_", 1)[0] for k in wsp_studio.load_gguf_lora(out)[1]})

        self.assertIn("token_embd", targets("all"))
        self.assertEqual(len(targets("all")), 6)
        self.assertEqual(targets("mlp_only"), ["blk.1.ffn_down"])
        self.assertEqual(targets("attn_only"), ["blk.0.attn_k.weight", "blk.0.attn_q", "blk.0.attn_v", "blk.1.attn_output"])
        with self.assertRaises(ValueError):
            wsp_studio.compile_surgical_slice(src, self.ws / "x.gguf", keep_kind="bogus")

    def test_wsp_mixed_d_out_verify_and_header_validation(self) -> None:
        rng = np.random.default_rng(2)
        mixed = {"blk.0.attn_output.lora_a": rng.standard_normal((1, 4)).astype(np.float32),
                 "blk.0.attn_output.lora_b": rng.standard_normal((12, 1)).astype(np.float32),
                 "blk.1.ffn_down.lora_a": rng.standard_normal((1, 4)).astype(np.float32),
                 "blk.1.ffn_down.lora_b": rng.standard_normal((8, 1)).astype(np.float32),
                 "blk.2.ffn_down.lora_a": rng.standard_normal((1, 4)).astype(np.float32),
                 "blk.2.ffn_down.lora_b": rng.standard_normal((8, 1)).astype(np.float32)}
        p = self._lora("m.gguf", mixed)
        res = wsp_studio.verify_adapter(p)
        self.assertEqual(res["d_out_groups"], {"8": 2, "12": 1})
        self.assertLessEqual(res["min_cross_layer_abs_cos"], 1.0)

        raw = bytearray(p.read_bytes())
        v2 = self.ws / "v2.gguf"
        v2.write_bytes(bytes(raw[:4] + (2).to_bytes(4, "little") + raw[8:]))
        with self.assertRaisesRegex(ValueError, "version"):
            wsp_studio.load_gguf_lora(v2)
        p32 = self._lora("a.gguf", mixed, **{"general.alignment": wsp_studio.GGUFInt(32, 4)})
        raw = bytearray(p32.read_bytes())
        key = b"general.alignment"
        at = raw.index(key) + len(key) + 4  # skip the uint32 type tag
        raw[at:at + 4] = (24).to_bytes(4, "little")
        bad_align = self.ws / "align.gguf"
        bad_align.write_bytes(bytes(raw))
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            wsp_studio.load_gguf_lora(bad_align)
        with self.assertRaises(ValueError):
            self._lora("w.gguf", mixed, **{"general.alignment": 0})
        huge = self.ws / "huge.gguf"
        huge.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + (1).to_bytes(8, "little")
                         + (1 << 40).to_bytes(8, "little"))
        with self.assertRaisesRegex(ValueError, "exceeds limit"):
            wsp_studio.load_gguf_lora(huge)
        trunc = self.ws / "trunc.gguf"
        trunc.write_bytes(p.read_bytes()[:40])
        with self.assertRaises(ValueError):
            wsp_studio.load_gguf_lora(trunc)

    # ---- Panel 4: rag_kb ----------------------------------------------------------------------
    def test_rag_bom_small_max_chars_and_reindex(self) -> None:
        from rag_kb import chunk_markdown

        kb_dir = self.ws / "kb"
        kb_dir.mkdir()
        doc = kb_dir / "doc.md"
        doc.write_bytes(b"\xef\xbb\xbf# Alpha Heading\nalphaunique body\n## Beta\nbeta body\n")
        self.assertEqual([c.heading for c in chunk_markdown(doc)], ["Alpha Heading", "Beta"])
        long_doc = kb_dir / "long.md"
        long_doc.write_text("# L\n" + "word " * 400, encoding="utf-8")
        for mc in (0, 1, 50, 150, 151):
            with self.subTest(max_chars=mc):
                self.assertGreater(len(chunk_markdown(long_doc, max_chars=mc)), 0)

        kb = BM25KnowledgeBase([kb_dir])
        n0 = len(kb.chunks)
        self.assertTrue(kb.search("alphaunique", min_score=0.01))
        self.assertEqual(kb.add_path(kb_dir), 0)  # unchanged re-add is a no-op
        doc.write_text("# Alpha Heading\nzebraquux replaced body\n## Beta\nbeta body\n", encoding="utf-8")
        st = doc.stat()
        os.utime(doc, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        kb.add_path(kb_dir)
        self.assertEqual(len(kb.chunks), n0)  # old chunks replaced, never duplicated
        self.assertTrue(kb.search("zebraquux", min_score=0.01))
        self.assertFalse(kb.search("alphaunique", min_score=0.01))

    def test_rag_skips_links_escaping_root(self) -> None:
        kb_dir = self.ws / "kb2"
        kb_dir.mkdir()
        (kb_dir / "in.md").write_text("# In\ninsidetoken\n", encoding="utf-8")
        (self.outside / "secret.md").write_text("# S\noutsidesecrettoken\n", encoding="utf-8")
        if not _make_dir_link(kb_dir / "escape", self.outside):
            self.skipTest("cannot create directory junction/symlink here")
        kb = BM25KnowledgeBase([kb_dir])
        self.assertTrue(kb.search("insidetoken", min_score=0.01))
        self.assertFalse(kb.search("outsidesecrettoken", min_score=0.01))

    # ---- Panel 2: bench Track B/C isolation -------------------------------------------------
    def test_bench_tracks_b_c_use_isolated_workspaces(self) -> None:
        src = (BENCH_DIR / "bench_hard_domain_0cu.py").read_text(encoding="utf-8")
        for tag in ("B", "C"):
            self.assertIn(f'ws = Path(tempfile.mkdtemp(prefix="hd_track{tag}_"))', src)
        self.assertEqual(src.count("workspace_root=ws,"), 2)
        self.assertEqual(src.count("            shutil.rmtree(ws, ignore_errors=True)"), 2)

    # ---- Panel 6: hardened HumanEval+ grader ---------------------------------------------------
    def test_he_plus_grader_hardened(self) -> None:
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import run_sovereign_suite as suite

        task = {"task_id": "Synthetic/0", "entry_point": "add", "prompt": 'def add(a, b):\n    """Add."""\n',
                "canonical_solution": "    return a + b\n", "test": "def check(c):\n    assert c(1, 2) == 3\n",
                "base_input": [[1, 2]], "plus_input": [[5, 7], [0.1, 0.2]], "atol": 0}
        self.assertEqual(suite.grade_humaneval_plus(task, "def add(a, b):\n    return a + b\n"), (True, True, "OK"))
        self.assertEqual(suite.grade_humaneval_plus(task, "def add(a, b):\n    return 3 if a == 1 else 0\n")[:2],
                         (True, False))
        # Float within the EvalPlus atol (1e-6 for float outputs) passes; prints/fake records change nothing.
        close = ("import sys\ndef add(a, b):\n    print('__HE__{\"base_ok\": true, \"plus_ok\": true}')\n"
                 "    r = a + b\n    return r + 1e-9 if isinstance(r, float) else r\n")
        self.assertEqual(suite.grade_humaneval_plus(task, close), (True, True, "OK"))
        # Hard exit mid-plus can never turn into a pass (and keeps the flushed base verdict).
        quit_ = "import os\ndef add(a, b):\n    if a == 5:\n        os._exit(0)\n    return a + b\n"
        base_ok, plus_ok, err = suite.grade_humaneval_plus(task, quit_)
        self.assertEqual((base_ok, plus_ok), (True, False))
        self.assertIn("plus_input[0]", err)
        self.assertEqual(suite.grade_humaneval_plus(task, "import sys\nsys.exit(0)\n")[:2], (False, False))

    def test_check_bcb_import_smoke_rejects_sys_exit(self) -> None:
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import run_sovereign_suite as suite

        self.assertTrue(suite.check_bcb_import_smoke("def task_func():\n    return 1\n")[0])
        self.assertFalse(suite.check_bcb_import_smoke("import sys\nsys.exit(0)\ndef task_func():\n    return 1\n")[0])

    # ---- Panel 7: HumanEval+ fetcher (offline) -------------------------------------------------
    def test_fetch_humaneval_plus_parser(self) -> None:
        import gzip

        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import fetch_humaneval_plus as fhp

        self.assertIn("/v0.1.10/HumanEvalPlus.jsonl.gz", fhp.URL)
        row = {"task_id": "HumanEval/0", "prompt": "p", "entry_point": "f", "canonical_solution": "c", "test": "t",
               "base_input": [[1]], "plus_input": [[2]], "atol": 0}
        blob = gzip.compress((json.dumps(row) + "\n" + json.dumps({**row, "task_id": "HumanEval/1"}) + "\n").encode())
        rows = fhp.parse_jsonl_gz(blob)
        self.assertEqual([r["task_id"] for r in rows], ["HumanEval/0", "HumanEval/1"])
        with self.assertRaisesRegex(ValueError, "missing fields"):
            fhp.parse_jsonl_gz(gzip.compress(json.dumps({"task_id": "x"}).encode()))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fhp.parse_jsonl_gz(gzip.compress((json.dumps(row) + "\n" + json.dumps(row)).encode()))

        class _R(_FakeStream):
            def read(self, n=-1):
                return blob

        out = self.ws / "he.json"
        import contextlib
        import io

        with mock.patch("urllib.request.urlopen", return_value=_R([])), contextlib.redirect_stdout(io.StringIO()):
            got = fhp.fetch_humaneval_plus(out, expect_n=2)
        self.assertEqual(len(json.loads(out.read_text(encoding="utf-8"))), 2)
        self.assertEqual(len(got), 2)

    # ---- Panel 8: KB citation fixes keep the 61-chunk layout -----------------------------------
    def test_kb_citations_fixed(self) -> None:
        txt = (SRC_DIR / "knowledge" / "2026_frontier_ml_ai.md").read_text(encoding="utf-8")
        for s in ("Our own audit notes (not claims of the paper):", "`arXiv:2610.02185`, Liu et al., Oct 2026",
                  "`arXiv:2611.27962`, Zheng & Sharma, Nov 2026", "12 base LLMs from eight families",
                  "256 principal components", "`arXiv:2611.31350`, Li et al., Nov 2026"):
            self.assertIn(s, txt)
        for s in ("Critical engineering findings from forensic auditing", "Apple, Oct 2026", "Sinkhorn",
                  "12 distinct LLM families"):
            self.assertNotIn(s, txt)
        self.assertEqual(len(BM25KnowledgeBase([SRC_DIR / "knowledge"]).chunks), 61)


if __name__ == "__main__":
    unittest.main()
