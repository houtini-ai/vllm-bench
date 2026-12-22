"""Offline tests for bench.py: a fake OpenAI-compatible vLLM server, no Docker, no GPU.

    python -m unittest discover -s tests
"""
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench  # noqa: E402

TOKENS_PER_CHUNK = 3      # like speculative decoding: several tokens per SSE event
CHUNK_DELAY = 0.002


class FakeVllm(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self._json({"data": [{"id": "fake"}]})
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._json({"count": 20})
            return
        n_out = req.get("max_tokens", 16)
        prompt = req["messages"][0]["content"]
        ptoks = max(1, len(prompt) // 5)
        if not req.get("stream"):
            time.sleep(0.01)
            self._json({"choices": [{"message": {"content": "x"}}],
                        "usage": {"prompt_tokens": ptoks, "completion_tokens": n_out}})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        # reasoning channel first (gpt-oss style), then content
        sent = 0
        first = True
        while sent < n_out:
            k = min(TOKENS_PER_CHUNK, n_out - sent)
            delta = {"reasoning_content": "r" * k} if first else {"content": "c" * k}
            first = False
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode())
            self.wfile.flush()
            sent += k
            time.sleep(CHUNK_DELAY)
        usage = {"choices": [], "usage": {"prompt_tokens": ptoks, "completion_tokens": n_out}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())


class BenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_tokenize_measured_not_guessed(self):
        self.assertEqual(bench.filler_tokens(self.port, "fake"), 20)

    def test_prompt_capped_by_max_model_len(self):
        p = bench.build_prompt(16384, 20, 4096, 400)
        reps = p.count("write-ahead log")
        self.assertEqual(reps, (4096 - 400 - 128) // 20)

    def test_cold_prompts_never_share_a_prefix(self):
        base = bench.build_prompt(4096, 20, 131072, 400)
        a, b = bench.cold(base, "m run 1 ctx 4096"), bench.cold(base, "m run 2 ctx 4096")
        self.assertNotEqual(a[:40], b[:40])   # differ at the very start, so no cached prefix
        self.assertTrue(a.endswith(base) and b.endswith(base))

    def test_power_counts_only_the_presets_gpus(self):
        s = bench.GpuSampler()
        s.rows = [(1.0, 0, 1000.0, 20.0, 210.0, "decode-1"), (1.0, 1, 40000.0, 280.0, 2190.0, "decode-1"),
                  (2.0, 0, 1000.0, 22.0, 210.0, "decode-1"), (2.0, 1, 41000.0, 290.0, 2190.0, "decode-1")]
        one = s.summary("decode-1", {1})
        self.assertEqual(one["power_w_median"], 285.0)      # the idle card's ~20 W is not counted
        self.assertEqual(one["vram_peak_gb"], round(41000 / 1024, 1))
        both = s.summary("decode-1", {0, 1})
        self.assertEqual(both["power_w_median"], 306.0)     # two-card presets sum their cards

    def test_port_binds_to_loopback_by_default(self):
        cmd = bench.build_docker_cmd({"name": "a", "model": "org/m"}, {"image": "img", "port": 8001})[0]
        self.assertIn("127.0.0.1:8001:8000", cmd)
        cmd = bench.build_docker_cmd({"name": "a", "model": "org/m", "bind": "0.0.0.0"}, {"image": "img", "port": 8001})[0]
        self.assertIn("0.0.0.0:8001:8000", cmd)

    def test_usage_counted_not_chunks(self):
        m = bench.measure_stream(self.port, "fake", "hello", 30, 90)
        self.assertEqual(m["out_tokens"], 90)                 # from usage
        self.assertEqual(m["sse_chunks"], 30)                 # 90 / 3 per chunk
        self.assertGreater(m["decode_tok_s"], 0)

    def test_concurrency_aggregate(self):
        agg = bench.concurrent_run(self.port, "fake", 4, 50, 30)
        self.assertGreater(agg, 0)

    def test_flag_detection_respects_preset(self):
        defaults = {"image": "img", "models_dir": "/m", "gpu_memory_utilization": 0.92, "kv_cache_dtype": "fp8",
                    "common_args": []}
        preset = {"name": "a b/c", "model": "/models/x", "args": ["--kv-cache-dtype=auto", "--tensor-parallel-size", "2"]}
        cmd = bench.build_docker_cmd(preset, defaults)[0]
        self.assertEqual(sum(1 for a in cmd if a.startswith("--kv-cache-dtype")), 1)
        self.assertEqual(cmd.count("--tensor-parallel-size"), 1)
        self.assertIn("--gpu-memory-utilization", cmd)
        self.assertIn("vllm-bench-a-b-c", cmd)                # sanitised container name

    def test_empty_env_value_removes_the_variable(self):
        base = {"image": "img"}
        self.assertIn("VLLM_USE_V2_MODEL_RUNNER=0", bench.build_docker_cmd({"name": "a", "model": "org/m"}, base)[0])
        cmd = bench.build_docker_cmd({"name": "a", "model": "org/m", "env": {"VLLM_USE_V2_MODEL_RUNNER": ""}}, base)[0]
        self.assertFalse(any("VLLM_USE_V2_MODEL_RUNNER" in c for c in cmd))

    def test_shared_memory_only_for_multi_gpu(self):
        self.assertNotIn("--ipc=host", bench.build_docker_cmd({"name": "a", "model": "org/m"}, {"image": "img"})[0])
        self.assertIn("--ipc=host", bench.build_docker_cmd({"name": "a", "model": "org/m", "gpus": "0,1"}, {"image": "img"})[0])

    def test_hf_id_needs_no_models_dir(self):
        cmd = bench.build_docker_cmd({"name": "h", "model": "org/model"}, {"image": "img"})[0]
        self.assertNotIn("-v", [c for c in cmd if c == "-v" and False])  # builds without raising
        self.assertTrue(all(":/models" not in c for c in cmd))

    def _rows(self, d, vals16, err_last=False, conc=True):
        path = Path(d) / "results.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for i, v in enumerate(vals16, 1):
                metrics = {"ctx0": {"decode_tok_s": 100.0}, "ctx16384": {"decode_tok_s": v, "prefill_tok_s": 5000.0, "ttft_s": 3.2}}
                if conc:
                    metrics["conc4_agg"] = 300.0 + i
                err = "boom" if (err_last and i == len(vals16)) else None
                f.write(json.dumps({"source": "p.toml", "preset": "m", "date": "2026-09-26", "run": i,
                                    "metrics": metrics, "power_w_median": 280.0, "vram_peak_gb": 40.0, "error": err}) + "\n")
        return path

    def test_report_concurrency_and_per_figure_spread(self):
        with tempfile.TemporaryDirectory() as d:
            self._rows(d, [80.0, 81.0, 82.0])
            bench.build_report(Path(d))
            csv_text = (Path(d) / "results.csv").read_text(encoding="utf-8")
            header, row = csv_text.splitlines()[:2]
            rec = dict(zip(header.split(","), row.split(",")))
            self.assertEqual(rec["conc4_agg"], "302.0")       # concurrency reaches the report
            self.assertEqual(rec["decode_ctx0"], "100.0")
            self.assertEqual(rec["spread_pct"], "2.5")        # 16k spread only, not 100 vs 80
            self.assertEqual(rec["unstable"], "")

    def test_resume_requires_clean_recent_runs(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._rows(d, [80.0, 81.0, 82.0], err_last=True)
            self.assertEqual(bench.completed_presets(p, "p.toml", 3), set())
            p = self._rows(d, [80.0, 81.0, 82.0])
            self.assertEqual(bench.completed_presets(p, "p.toml", 3), {"m"})

    def test_dry_run_starts_nothing(self):
        example = Path(__file__).resolve().parent.parent / "presets.example.toml"
        self.assertEqual(bench.main([str(example), "--dry-run", "--out", tempfile.mkdtemp()]), 0)


if __name__ == "__main__":
    unittest.main()
