import importlib.util
import json
import os
import stat
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "inference-optimisation" / "scripts"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ceiling = load_mod("ceiling", SCRIPTS / "ceiling.py")
model_inventory = load_mod("model_inventory", SCRIPTS / "model_inventory.py")
MEM_SH = SCRIPTS / "mem.sh"


def _write_safetensors(path, tensors):
    hdr = {}
    offset = 0
    for name, n_bytes in tensors:
        hdr[name] = {"dtype": "F16", "shape": [n_bytes // 2], "data_offsets": [offset, offset + n_bytes]}
        offset += n_bytes
    raw = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(b"\x00" * offset)


def _pack_gguf_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_gguf_v3(path):
    kvs = [
        ("general.architecture", 8, _pack_gguf_str("llama")),
        ("llama.block_count", 4, struct.pack("<I", 4)),
        ("llama.attention.head_count", 4, struct.pack("<I", 8)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 2)),
        ("llama.embedding_length", 4, struct.pack("<I", 512)),
    ]
    tensors = [
        ("blk.0.attn_q.weight", [512, 512], 1),       # F16: 524,288 B
        ("blk.0.ffn_gate_exps.weight", [256, 256], 8), # Q8_0: 69,632 B
        ("output.weight", [512, 512], 1),              # F16: 524,288 B
    ]
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for k, vtype, raw in kvs:
            f.write(_pack_gguf_str(k) + struct.pack("<I", vtype) + raw)
        offset = 0
        for name, dims, ttype in tensors:
            f.write(_pack_gguf_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", ttype, offset))
            offset += 1024


class CeilingTest(unittest.TestCase):
    def setUp(self):
        with open(ROOT / "skills" / "inference-optimisation" / "examples" / "ceiling-ornith-b390.json") as f:
            self.b390 = json.load(f)

    def test_b390_c4_not_inflated_by_n(self):
        c1 = ceiling.decode_ceiling(self.b390, drafts=0, accept=1.0, ctx=4096, n=1)
        c4 = ceiling.decode_ceiling(self.b390, drafts=0, accept=1.0, ctx=4096, n=4)
        self.assertGreater(c4, c1)
        self.assertLess(c4, 160)
        self.assertAlmostEqual(c4, 141.7, delta=2.0)

    def test_batched_draft_weights_shared(self):
        m = {
            "bandwidth_gbs": 100.0, "peak_tflops": 1000.0, "mfu": 0.5,
            "dense_gb": 1.0, "experts_gb": 0.0, "lm_head_gb": 0.0,
            "draft_layer_gb": 0.5, "draft_head_gb": 0.5,
            "active_params_b": 1.0, "attn_layers": 0, "attn_heads": 0, "head_dim": 0,
        }
        # Verify = 1.0 GB, draft = 1.0 GB (shared once across n=4), accept=2.0
        # Aggregate tok/s = 100 / (2.0 / (2.0 * 4)) = 400.0
        self.assertAlmostEqual(ceiling.decode_ceiling(m, drafts=1, accept=2.0, ctx=0, n=4), 400.0, places=5)

    def test_recurrent_state_reduces_decode_ceiling(self):
        base = dict(self.b390)
        with_state = dict(self.b390, recurrent_state_gb=0.05)
        self.assertLess(
            ceiling.decode_ceiling(with_state, 0, 1.0, 4096, 4),
            ceiling.decode_ceiling(base, 0, 1.0, 4096, 4),
        )

    def test_compute_ridge_point_caps_decode(self):
        m = {
            "bandwidth_gbs": 10000.0, "peak_tflops": 1.0, "mfu": 0.5,
            "dense_gb": 0.1, "experts_gb": 0.0, "lm_head_gb": 0.0,
            "active_params_b": 10.0, "attn_layers": 0, "attn_heads": 0, "head_dim": 0,
        }
        # 2 * 10e9 = 20 GFLOP/tok -> 0.5 TFLOP/s / 20 GFLOP/tok = 25 tok/s
        self.assertAlmostEqual(ceiling.decode_ceiling(m, 0, 1.0, 0, 1), 25.0, places=5)

    def test_mla_asymmetric_dims(self):
        m = {
            "bandwidth_gbs": 100.0, "peak_tflops": 100.0, "mfu": 0.5,
            "dense_gb": 1.0, "experts_gb": 0.0, "lm_head_gb": 0.0,
            "active_params_b": 1.0, "attn_layers": 10, "attn_heads": 16,
            "head_dim_qk": 192, "head_dim_v": 128,
        }
        self.assertEqual(ceiling.attn_flops_per_token(m, 1000), 2 * 10 * 16 * (192 + 128) * 1000)


class ModelInventoryTest(unittest.TestCase):
    def test_safetensors_inventory(self):
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", [
                ("model.layers.0.self_attn.q_proj.weight", 2000),
                ("model.layers.0.mlp.experts.0.gate_proj.weight", 4000),
                ("lm_head.weight", 1000),
                ("mtp.layers.0.weight", 500),
            ])
            (Path(td) / "config.json").write_text(json.dumps({
                "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "hidden_size": 256,
                "num_experts_per_tok": 2, "num_local_experts": 8,
            }))
            inv = model_inventory.inventory(td)
            self.assertEqual(inv["format"], "safetensors")
            self.assertAlmostEqual(inv["dense_gb"], 2e-6, places=6)
            self.assertAlmostEqual(inv["experts_gb"], 4e-6, places=6)
            self.assertAlmostEqual(inv["lm_head_gb"], 1e-6, places=6)
            self.assertAlmostEqual(inv["draft_layer_gb"], 5e-7, places=6)
            self.assertEqual(inv["kv_bytes_per_token"], 2 * 2 * 2 * 64 * 2)

    def test_gguf_v3_inventory(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.gguf"
            _write_gguf_v3(p)
            inv = model_inventory.inventory(p)
            self.assertEqual(inv["format"], "gguf-v3")
            self.assertAlmostEqual(inv["dense_gb"], 524288 / 1e9, places=6)
            self.assertAlmostEqual(inv["experts_gb"], 69632 / 1e9, places=6)
            self.assertAlmostEqual(inv["lm_head_gb"], 524288 / 1e9, places=6)
            self.assertEqual(inv["kv_bytes_per_token"], 4 * 2 * 2 * 64 * 2)


class MemShTest(unittest.TestCase):
    def _make_exec(self, path, body):
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def test_drm_unit_scaling_and_dedup(self):
        with tempfile.TemporaryDirectory() as td:
            proc = Path(td) / "proc"
            fdinfo = proc / "4242" / "fdinfo"
            fdinfo.mkdir(parents=True)
            # Duplicate client id 7 (should count once) + client id 8 with MiB and B units
            (fdinfo / "1").write_text("drm-client-id: 7\ndrm-resident-memory0: 100 KiB\n")
            (fdinfo / "2").write_text("drm-client-id: 7\ndrm-resident-memory0: 100 KiB\n")
            (fdinfo / "3").write_text("drm-client-id: 8\ndrm-resident-system0: 2 MiB\ndrm-resident-vram0: 512 B\n")
            env = dict(os.environ, MEM_SH_PROC_ROOT=str(proc))
            out = subprocess.check_output(["bash", str(MEM_SH), "--pid", "4242", "drm"], env=env, text=True).strip()
            expected = 100 * 1024 + 2 * 1048576 + 512
            self.assertEqual(int(out), expected)

    def test_nvidia_multi_gpu_and_gb10_na_resilience(self):
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td) / "bin"
            bindir.mkdir()
            # Multi-GPU numeric output for pid 9999 -> 100 + 250 = 350 MiB
            self._make_exec(bindir / "nvidia-smi", "echo '9999, 100'\necho '9999, 250'\necho '1111, 500'")
            env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
            out = subprocess.check_output(["bash", str(MEM_SH), "--pid", "9999", "auto"], env=env, text=True).strip()
            self.assertEqual(int(out), 350 * 1048576)

            # Unified memory GB10 [N/A] must not crash arithmetic
            self._make_exec(bindir / "nvidia-smi", "echo '9999, [N/A]'")
            out_na = subprocess.check_output(["bash", str(MEM_SH), "--pid", "9999", "auto"], env=env, text=True).strip()
            self.assertEqual(int(out_na), 0)

    def test_pid_self_smoke(self):
        out = subprocess.check_output(["bash", str(MEM_SH), "--pid", str(os.getpid()), "auto"], text=True).strip()
        self.assertGreater(int(out), 0)


if __name__ == "__main__":
    unittest.main()
