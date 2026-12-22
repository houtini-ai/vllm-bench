#!/usr/bin/env python3
# vllm-bench - single-file LLM serving benchmark harness
# Standard library only, Python 3.11+
#
# Section comments mark WHY for each non-obvious trap, each one learned the
# hard way on our own benchmark rig.  Read them before changing behaviour.

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shlex
import statistics
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

FILLER = ("The write-ahead log records every mutation before it is applied to the heap, "
          "so recovery can replay committed work and discard the rest. ")

PREFIX = "vllm-bench-"


def log(msg: str = "") -> None:
    line = f"{dt.datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)


def sh(args: list[str], **kw: Any) -> subprocess.CompletedProcess:
    # Git Bash on Windows mangles paths such as /models; this env disables that.
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    kw.setdefault("encoding", "utf-8")
    kw.setdefault("errors", "replace")
    return subprocess.run(args, env=env, **kw)


def ctx_label(ctx: int) -> str:
    # Output columns use ctx0, ctx4k, ctx16k; arbitrary contexts keep raw numbers
    # so the CSV remains readable for custom --contexts values.
    if ctx == 0:
        return "ctx0"
    if ctx == 4096:
        return "ctx4k"
    if ctx == 16384:
        return "ctx16k"
    return f"ctx{ctx}"


def ctx_order(label: str) -> int:
    # Sort labels numerically so report columns are stable and 0/4k/16k appear
    # in the order users expect.
    if label == "ctx0":
        return 0
    if label == "ctx4k":
        return 4096
    if label == "ctx16k":
        return 16384
    try:
        return int(label[3:])
    except ValueError:
        return 10**9


def teardown_containers() -> None:
    # Remove ONLY containers whose names start with vllm-bench-.  Never use a
    # broad docker filter such as name=vllm-bench- because Docker name filters
    # are substring matches and would also delete e.g. my-vllm-bench-helper.
    # -a: an exited container still holds its name and blocks the next docker run.
    r = sh(["docker", "ps", "-a", "--format", "{{.ID}}\t{{.Names}}"])
    for line in r.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1].startswith(PREFIX):
            sh(["docker", "rm", "-f", parts[0]])


def exact_container_exists(container: str) -> bool:
    # Exact name match.  A plain --filter name=<name> would also match
    # <name>b, which can report a dead container as alive when both exist.
    r = sh(["docker", "ps", "-q", "--filter", f"name=^{container}$"])
    return bool(r.stdout.strip())


def error_summary(container: str) -> str:
    # Save the full log elsewhere; this is only the deduplicated headline that
    # goes into results.jsonl and results.csv.
    try:
        r = sh(["docker", "logs", "--tail", "400", container])
        lines = [ln.strip() for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip()]
        dedup: list[str] = []
        for ln in lines:
            if not dedup or dedup[-1] != ln:
                dedup.append(ln)
        if not dedup:
            return ""
        return " | ".join(dedup[-3:])[:300]
    except Exception:
        return ""


def save_failure_log(container: str, out_dir: Path, preset_name: str) -> None:
    # Never discard the log on a failed start or load timeout.  Keep full
    # stdout+stderr so the user can diagnose after the harness moves on.
    log_dir = out_dir / "failure-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = log_dir / f"{preset_name}-{ts}.log"
    try:
        r = sh(["docker", "logs", "--tail", "400", container])
        data = (r.stdout or "") + "\n" + (r.stderr or "")
        path.write_text(data, encoding="utf-8", errors="replace")
        log(f"failure log saved: {path}")
    except Exception as e:
        log(f"could not save failure log: {e}")


def compute_load_timeout(model: str, models_dir: str, gpus: str) -> int:
    # Loading time scales with checkpoint size on disk.  90 s per GB, floor 1200 s, and 3600 s for multi-GPU.
    timeout = 1200
    if len([x for x in gpus.split(",") if x.strip()]) > 1:
        timeout = 3600
    if model.startswith("/models/"):
        host = Path(models_dir) / model[len("/models/"):].lstrip("/")
        if host.exists():
            try:
                size = sum(f.stat().st_size for f in host.rglob("*") if f.is_file())
                timeout = max(timeout, 90 * (size / 1e9))
            except OSError:
                pass
    else:
        # HF repo id: size is not easily available locally; use a generous
        # multi-GPU-scale cap until more is known.
        timeout = max(timeout, 3600)
    return int(timeout)


def filler_tokens(port: int, served: str) -> int:
    # Ask the SERVER how many tokens the filler is, per model.  The old
    # character/guess approach was wrong enough to make labels useless.
    # vLLM serves POST /tokenize; one call per model replaces a guess with a
    # measured fact.  usage.prompt_tokens is still captured per request.
    body = json.dumps({"model": served, "prompt": FILLER}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            n = json.loads(r.read()).get("count")
            if n:
                return int(n)
    except Exception:
        pass
    return 32


def build_prompt(approx: int, ftok: int, model_max: int | None, out_tokens: int) -> str:
    if approx == 0:
        return "Explain in detail how crash recovery works in a database."
    target = approx
    if model_max:
        # Never build a prompt the model cannot hold alongside its fixed output.
        target = min(target, model_max - out_tokens - 128)
    reps = max(1, target // max(ftok, 1))
    return (FILLER * reps) + chr(10) + chr(10) + "Summarise the mechanism above in detail."


def cold(prompt: str, tag: str) -> str:
    # With --enable-prefix-caching, a repeated prompt is served from cache and its TTFT
    # is a cache hit, not a prefill.  A unique marker at the very START of the prompt
    # makes every run a genuine cache miss, so TTFT and prefill tok/s stay cold.
    return f"[{tag} {time.time_ns()}]\n" + prompt


def measure_stream(port: int, served: str, prompt: str, timeout: float, n_out: int) -> dict[str, Any]:
    # Deliberately no sampling parameters.  The model's generation_config
    # applies and thinking toggles belong in server args, not here.
    payload = {
        "model": served,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n_out,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
    )
    t0 = time.perf_counter()
    first: float | None = None
    last = t0
    n = 0
    ptok: int | None = None
    ctok: int | None = None

    # Per-request timeout, not just a readiness check.  A wedged engine can
    # keep /health and /v1/models answering 200 while a request never returns.
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                ptok = ev["usage"].get("prompt_tokens")
                ctok = ev["usage"].get("completion_tokens")
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                # ANY channel counts for timing.  gpt-oss harmony streams an
                # analysis channel first; content-only timing would make decode
                # read 2-3x too high with huge run-to-run spread.
                if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    n += 1

    if first is None or n < 2:
        raise RuntimeError("no tokens generated")

    # Completion tokens come from usage, NEVER from counting SSE chunks.
    # Speculative decoding (MTP) bursts multiple tokens per chunk; counting
    # chunks under-reads MTP by half or more.
    tokens = ctok or n
    ttft = first - t0
    return {
        "prompt_tokens": ptok,
        "ttft_s": round(ttft, 3),
        "out_tokens": tokens,
        "sse_chunks": n,
        "decode_tok_s": round((tokens - 1) / (last - first), 1),
    }


def warm_up(port: int, served: str) -> None:
    # A discarded warm-up request.  Its only purpose is to shake out lazy
    # engine initialisation before we start the clock.
    payload = {
        "model": served,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
    except Exception as e:
        log(f"warm-up request failed (continuing): {e}")


def concurrent_run(port: int, served: str, n_requests: int, n_out: int, timeout: float) -> float:
    # N identical short-context requests at once.  Aggregate output tok/s is
    # total completion tokens / wall time from first start to last finish.
    prompt = "Explain in three paragraphs how a hash table works."
    toks: list[int] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def one() -> None:
        payload = {
            "model": served,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n_out,
            "ignore_eos": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
            usage = data.get("usage") or {}
            with lock:
                toks.append(usage.get("completion_tokens") or n_out)
        except Exception as e:  # noqa: BLE001
            with lock:
                errors.append(e)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=one) for _ in range(n_requests)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t0

    if errors:
        raise RuntimeError(f"{len(errors)} concurrent requests failed: {errors[0]}")
    total = sum(toks)
    if total == 0:
        raise RuntimeError("no completion tokens returned")
    return round(total / elapsed, 1)


class GpuSampler(threading.Thread):
    """nvidia-smi at ~2 Hz; tags samples with the current benchmark phase."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.rows: list[tuple[float, int, float, float, float, str | None]] = []
        self.stop = threading.Event()
        self.mark: str | None = None

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                r = sh(["nvidia-smi",
                        "--query-gpu=index,memory.used,power.draw,clocks.gr",
                        "--format=csv,noheader,nounits"])
            except OSError:
                break  # nvidia-smi not installed: power/VRAM stay null
            if r.returncode != 0:
                # nvidia-smi missing: record nulls and carry on, per spec.
                break
            t = time.time()
            for ln in r.stdout.strip().splitlines():
                try:
                    i, mem, pw, clk = [x.strip() for x in ln.split(",")]
                    self.rows.append((t, int(i), float(mem), float(pw), float(clk), self.mark))
                except ValueError:
                    pass
            time.sleep(0.5)

    def summary(self, mark: str | None, gpus: set[int] | None = None) -> dict[str, float | None]:
        # Only the preset's own GPUs count: an idle card still draws ~15-30 W and
        # would inflate a one-card model's power figure.
        if not self.rows:
            return {"power_w_median": None, "vram_peak_gb": None}
        by_time: dict[float, list[tuple[float, float]]] = {}
        for t, i, mem, pw, _clk, m in self.rows:
            if m != mark or (gpus is not None and i not in gpus):
                continue
            by_time.setdefault(t, []).append((mem, pw))
        if not by_time:
            return {"power_w_median": None, "vram_peak_gb": None}

        total_power: list[float] = []
        peak_mem = 0.0
        for vals in by_time.values():
            total_power.append(sum(v[1] for v in vals))
            # VRAM is the highest single-card peak (what decides whether a model fits a card)
            peak_mem = max(peak_mem, max(v[0] for v in vals))
        return {
            "power_w_median": round(statistics.median(total_power), 1),
            "vram_peak_gb": round(peak_mem / 1024, 1),
        }


def has_flag(args_list: list[str], flag: str) -> bool:
    # Detect --flag=value or --flag as a separate arg.  vLLM takes the LAST
    # occurrence, so we must not append a trailing default if the preset or
    # common_args already contain the flag.
    for a in args_list:
        if a == flag or (a.startswith(flag) and len(a) > len(flag) and a[len(flag)] == "="):
            return True
    return False


def build_docker_cmd(preset: dict[str, Any], defaults: dict[str, Any]) -> tuple[list[str], str, int, str, str, str, str, int | None]:
    name = str(preset.get("name", "unnamed"))
    container = PREFIX + "".join(c if c.isalnum() or c in "_.-" else "-" for c in name)
    model = preset.get("model")
    served = preset.get("served_name") or name
    max_len = preset.get("max_model_len")

    image = preset.get("image", defaults.get("image"))
    gpus = str(preset.get("gpus", defaults.get("gpus", "0")))
    port = int(preset.get("port", defaults.get("port", 8001)))
    # Loopback by default: a benchmark server has no business listening on the network.
    bind = str(preset.get("bind", defaults.get("bind", "127.0.0.1")))
    models_dir = str(preset.get("models_dir", defaults.get("models_dir", "")))
    hf_cache_volume = preset.get("hf_cache_volume", defaults.get("hf_cache_volume"))
    gpu_mem = preset.get("gpu_memory_utilization", defaults.get("gpu_memory_utilization"))
    kv = preset.get("kv_cache_dtype", defaults.get("kv_cache_dtype"))

    if not model or not image:
        raise ValueError("preset must define model and image")
    if str(model).startswith("/models/") and not models_dir:
        raise ValueError("a /models/ path needs models_dir set")

    preset_args = list(preset.get("args", []))
    common_args = list(defaults.get("common_args", []))
    all_existing_flags = preset_args + common_args

    # Base env established by the harness.  [defaults.env] / [preset.env]
    # are merged over it so users can override CUDA_VISIBLE_DEVICES or the
    # WSL2 UVA workaround if they know better.
    env: dict[str, str] = {
        # PCI bus order, so CUDA's device ids match nvidia-smi's (CUDA defaults to fastest-first)
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpus),
        "VLLM_USE_V2_MODEL_RUNNER": "0",
    }
    for key, value in (defaults.get("env") or {}).items():
        env[str(key)] = str(value)
    for key, value in (preset.get("env") or {}).items():
        env[str(key)] = str(value)
    # An empty string removes a variable: engines after 0.26 refuse to start with VLLM_USE_V2_MODEL_RUNNER set at all.
    env = {k: v for k, v in env.items() if v != ""}

    cmd = [
        "docker", "run", "-d",
        "--name", container,
        "--gpus", "all",
    ]
    if "," in gpus:
        # Tensor-parallel workers share memory through /dev/shm, and Docker's 64 MB default is too small.
        cmd += ["--ipc=host"]
    for key, value in env.items():
        cmd += ["-e", f"{key}={value}"]
    cmd += ["-p", f"{bind}:{port}:8000"]
    if models_dir:
        # read-only: a benchmark has no business writing to your model store
        cmd += ["-v", f"{models_dir}:/models:ro"]
    if hf_cache_volume:
        cmd += ["-v", f"{hf_cache_volume}:/root/.cache/huggingface"]

    cmd += [str(image)]
    cmd += ["--model", str(model)]
    cmd += ["--served-model-name", str(served)]
    if max_len is not None:
        cmd += ["--max-model-len", str(max_len)]

    cmd += preset_args
    cmd += common_args

    # Defaults only if the preset/common args don't already carry the flag.
    # Appending them blindly would create a trailing default that overrides a
    # preset's deliberate setting, because vLLM takes the last occurrence.
    if gpu_mem is not None and not has_flag(all_existing_flags, "--gpu-memory-utilization"):
        cmd += ["--gpu-memory-utilization", str(gpu_mem)]
    if kv is not None and str(kv) and not has_flag(all_existing_flags, "--kv-cache-dtype"):
        cmd += ["--kv-cache-dtype", str(kv)]
    if not has_flag(all_existing_flags, "--tensor-parallel-size"):
        cmd += ["--tensor-parallel-size", "1"]

    return cmd, container, port, str(served), str(model), str(gpus), str(image), max_len


def wait_ready(container: str, port: int, timeout_s: float) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not exact_container_exists(container):
            raise RuntimeError(f"{container} exited during load: {error_summary(container)}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=4):
                return time.time() - t0
        except Exception:
            time.sleep(15)
    raise TimeoutError(f"{container} not ready after {timeout_s}s")


def base_row(preset: dict[str, Any], defaults: dict[str, Any], run_idx: int, source: str) -> dict[str, Any]:
    now = dt.datetime.now()
    return {
        "source": source,
        "timestamp": now.isoformat(timespec="seconds"),
        "date": now.strftime("%Y-%m-%d"),
        "preset": preset.get("name"),
        "model": preset.get("model"),
        "gpus": preset.get("gpus", defaults.get("gpus")),
        "image": preset.get("image", defaults.get("image")),
        "run": run_idx,
        "metrics": {},
        "power_w_median": None,
        "vram_peak_gb": None,
        "error": None,
    }


def append_row(results_path: Path, row: dict[str, Any]) -> None:
    with open(results_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def run_preset(
    preset: dict[str, Any],
    defaults: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    results_path: Path,
    source: str,
    teardown_after: bool,
) -> bool:
    name = str(preset.get("name", "unnamed"))
    sampler: GpuSampler | None = None
    had_error = False

    try:
        # Protocol step 1: tear down any previous bench container.
        teardown_containers()

        try:
            cmd, container, port, served, model, gpus, image, max_len = build_docker_cmd(preset, defaults)
        except Exception as e:
            log(f"{name}: invalid preset: {e}")
            row = base_row(preset, defaults, 1, source)
            row["error"] = f"invalid preset: {e}"
            append_row(results_path, row)
            return True

        # Step 2: start the one container.  Never two at once.
        r = sh(cmd)
        if r.returncode != 0:
            log(f"{name}: docker run failed: {r.stderr.strip()[:400]}")
            row = base_row(preset, defaults, 1, source)
            row["error"] = f"docker run failed: {r.stderr.strip()[:300]}"
            append_row(results_path, row)
            save_failure_log(container, out_dir, name)
            return True

        # Step 3: wait for /v1/models with load budget scaling with checkpoint
        # size.  A timeout is a harness timeout, never "model failed".
        timeout_s = compute_load_timeout(model, preset.get("models_dir", defaults.get("models_dir", "")), gpus)
        try:
            elapsed = wait_ready(container, port, timeout_s)
            log(f"{name}: ready in {elapsed:.0f}s")
        except Exception as e:
            log(f"{name}: load failed: {e}")
            save_failure_log(container, out_dir, name)
            row = base_row(preset, defaults, 1, source)
            row["error"] = f"load failed: {e} | logs: {error_summary(container)}"
            append_row(results_path, row)
            return True

        # Warm-up, discarded.
        try:
            warm_up(port, served)
        except Exception as e:
            log(f"{name}: warm-up issue (continuing): {e}")

        # One tokenizer measurement per model.  It is the difference between a
        # label and a fact.
        ftok = filler_tokens(port, served)
        log(f"{name}: filler token count = {ftok}")

        sampler = GpuSampler()
        sampler.start()

        for run_idx in range(1, args.runs + 1):
            mark = f"decode-{run_idx}"
            sampler.mark = mark
            row = base_row(preset, defaults, run_idx, source)
            metrics: dict[str, Any] = {}
            failed: str | None = None

            # Step 4: single-stream measurement for each context length.
            for ctx in args.contexts:
                try:
                    prompt = cold(build_prompt(ctx, ftok, max_len, args.out_tokens), f"{name} run {run_idx} ctx {ctx}")
                    m = measure_stream(port, served, prompt, args.request_timeout, args.out_tokens)
                    label = ctx_label(ctx)
                    metrics[label] = {
                        "prompt_tokens": m["prompt_tokens"],
                        "completion_tokens": m["out_tokens"],
                        "ttft_s": m["ttft_s"],
                        "prefill_tok_s": round(m["prompt_tokens"] / m["ttft_s"], 1) if m["ttft_s"] and m["prompt_tokens"] else None,
                        "decode_tok_s": m["decode_tok_s"],
                    }
                    log(f"{name} run {run_idx} {label}: ttft={m['ttft_s']}s "
                        f"decode={m['decode_tok_s']} tok/s prefill={metrics[label]['prefill_tok_s']} tok/s")
                except Exception as e:
                    failed = f"ctx {ctx}: {type(e).__name__}: {e}"
                    log(f"{name} run {run_idx}: {failed}")
                    save_failure_log(container, out_dir, name)
                    break

            # Step 5: concurrency, if enabled.  Power/VRAM are tagged to the
            # single-stream phase only, so stop tagging before the burst.
            sampler.mark = None
            if failed is None and args.concurrency > 0:
                try:
                    agg = concurrent_run(port, served, args.concurrency, args.out_tokens, args.request_timeout)
                    metrics[f"conc{args.concurrency}_agg"] = agg
                    log(f"{name} run {run_idx} conc{args.concurrency}: {agg} tok/s")
                except Exception as e:
                    failed = f"concurrency: {type(e).__name__}: {e}"
                    log(f"{name} run {run_idx}: {failed}")
                    save_failure_log(container, out_dir, name)

            # Step 6: power summary for the decode phase of this run.
            summ = sampler.summary(mark, {int(g) for g in gpus.split(",") if g.strip().isdigit()})
            row["metrics"] = metrics
            row["power_w_median"] = summ.get("power_w_median")
            row["vram_peak_gb"] = summ.get("vram_peak_gb")
            if failed is None and not metrics:
                failed = "no metrics collected"
            row["error"] = failed
            append_row(results_path, row)

            # Per-run row written immediately, so a crash preserves completed
            # runs.  Report is rebuilt after the whole bench invocation.
            if failed:
                had_error = True
                log(f"{name}: stopping after failure in run {run_idx}")
                break

    finally:
        if sampler is not None:
            sampler.stop.set()
            sampler.join(timeout=1)
        # Step 9: tear down, unless --keep is asking for the last container.
        if teardown_after:
            teardown_containers()

    return had_error


def completed_presets(results_path: Path, source: str, runs: int) -> set[str]:
    # Resume skips presets already present with NO error in results.jsonl,
    # unless --force is supplied.  Failed rows do not count as completed.
    if not results_path.exists():
        return set()
    # A preset is done when its LAST `runs` rows are all error-free: a run 1
    # pass followed by a run 2 failure is not done.
    by_preset: dict[str, list[dict[str, Any]]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("source") == source and r.get("preset"):
            by_preset.setdefault(r["preset"], []).append(r)
    return {name for name, rs in by_preset.items()
            if len(rs) >= runs and not any(x.get("error") for x in rs[-runs:])}


def read_rows(results_path: Path) -> list[dict[str, Any]]:
    if not results_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def median_or_none(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    if not clean:
        return None
    return round(statistics.median(clean), 2)


def build_report(out_dir: Path) -> None:
    results_path = out_dir / "results.jsonl"
    rows = read_rows(results_path)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        preset = row.get("preset") or "(unknown)"
        grouped.setdefault(preset, []).append(row)

    # Collect every context label and concurrency key seen in any row, so a
    # custom --contexts or --concurrency run produces the correct report.
    ctx_labels: set[str] = set()
    conc_keys: set[str] = set()
    for row in rows:
        for key in row.get("metrics", {}):
            if key.startswith("ctx"):
                ctx_labels.add(key)
            if key.startswith("conc") and key.endswith("_agg"):
                conc_keys.add(key)

    ordered_ctx = sorted(ctx_labels, key=ctx_order)
    fieldnames = ["preset", "model", "gpus", "image", "date", "runs"]
    for label in ordered_ctx:
        fieldnames.append(f"decode_{label}")
    # Spec's required columns for prefill/TTFT are 16k-specific.
    fieldnames += ["prefill_16k", "ttft_16k_s"]
    fieldnames += sorted(conc_keys)
    fieldnames += ["power_w_median", "vram_peak_gb", "spread_pct", "unstable", "error"]

    out_rows: list[dict[str, Any]] = []
    for preset, group in grouped.items():
        base = group[0]
        row: dict[str, Any] = {
            "preset": preset,
            "model": base.get("model"),
            "gpus": base.get("gpus"),
            "image": base.get("image"),
            "date": base.get("date"),
            "runs": len(group),
        }

        for label in ordered_ctx:
            vals = []
            for r in group:
                if r.get("error"):
                    continue
                m = (r.get("metrics") or {}).get(label) or {}
                v = m.get("decode_tok_s")
                if v is not None:
                    vals.append(v)
            row[f"decode_{label}"] = median_or_none(vals)

        # Prefill/TTFT from the 16k context only, matching the spec columns.
        vals_prefill = []
        vals_ttft = []
        if "ctx16k" in ctx_labels:
            for r in group:
                if r.get("error"):
                    continue
                m = (r.get("metrics") or {}).get("ctx16k") or {}
                if m.get("prefill_tok_s") is not None:
                    vals_prefill.append(m["prefill_tok_s"])
                if m.get("ttft_s") is not None:
                    vals_ttft.append(m["ttft_s"])
        row["prefill_16k"] = median_or_none(vals_prefill)
        row["ttft_16k_s"] = median_or_none(vals_ttft)

        for key in sorted(conc_keys):
            vals = []
            for r in group:
                if r.get("error"):
                    continue
                v = (r.get("metrics") or {}).get(key)
                if v is not None:
                    vals.append(v)
            row[key] = median_or_none(vals)

        # Power median across runs; VRAM peak is the max across runs.
        power_vals = [r.get("power_w_median") for r in group if r.get("power_w_median") is not None]
        row["power_w_median"] = median_or_none(power_vals)
        vram_vals = [r.get("vram_peak_gb") for r in group if r.get("vram_peak_gb") is not None]
        row["vram_peak_gb"] = round(max(vram_vals), 1) if vram_vals else None

        # Spread ((max-min)/median %) is per figure ACROSS RUNS - decode at one
        # context length - and the worst figure is reported.  Mixing context
        # lengths would call the normal short-vs-16k drop "unstable".
        spreads: list[float] = []
        for label in ordered_ctx:
            vals = [((r.get("metrics") or {}).get(label) or {}).get("decode_tok_s")
                    for r in group if not r.get("error")]
            vals = [v for v in vals if v is not None]
            if len(vals) > 1 and statistics.median(vals):
                spreads.append((max(vals) - min(vals)) / statistics.median(vals) * 100)
        row["spread_pct"] = round(max(spreads), 1) if spreads else None
        row["unstable"] = "yes" if spreads and max(spreads) > 3 else ""

        # Deduplicate error summaries; multiple failures produce one concise
        # headline for the CSV while full logs live in results/failure-logs.
        errs = [r.get("error") for r in group if r.get("error")]
        row["error"] = " | ".join(dict.fromkeys(str(e) for e in errs))[:300]

        out_rows.append(row)

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

    md_path = out_dir / "results.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(fieldnames) + " |\n")
        f.write("|" + "---|" * len(fieldnames) + "\n")
        for row in out_rows:
            vals = []
            for key in fieldnames:
                v = row.get(key)
                vals.append("" if v is None else str(v).replace("|", "\\|"))
            f.write("| " + " | ".join(vals) + " |\n")

    log(f"wrote {csv_path} and {md_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="vllm-bench: single-file LLM serving benchmark harness")
    ap.add_argument("presets", nargs="?", help="TOML preset file")
    ap.add_argument("--only", action="append", default=[], help="run only these preset names (repeatable)")
    ap.add_argument("--runs", type=int, default=3, help="measurement iterations per preset (default 3)")
    ap.add_argument("--contexts", default="0,4096,16384", help="comma-separated context lengths (default 0,4096,16384)")
    ap.add_argument("--concurrency", type=int, default=4, help="number of concurrent requests; 0 disables (default 4)")
    ap.add_argument("--out-tokens", type=int, default=400, help="fixed output token count (default 400)")
    ap.add_argument("--request-timeout", type=float, default=300.0, help="per-request timeout in seconds (default 300)")
    ap.add_argument("--keep", action="store_true", help="leave the last bench container running")
    ap.add_argument("--out", default="results", help="output directory (default results)")
    ap.add_argument("--report", action="store_true", help="rebuild results.csv/results.md from results.jsonl only")
    ap.add_argument("--dry-run", action="store_true", help="print docker run commands and protocol plan, start nothing")
    ap.add_argument("--force", action="store_true", help="re-run presets even if they already have no error")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.report:
        build_report(out_dir)
        return 0

    if not args.presets:
        log("error: presets.toml path is required unless --report is used")
        return 2

    presets_path = Path(args.presets)
    with open(presets_path, "rb") as f:
        data = tomllib.load(f)
    defaults = data.get("defaults", {})
    presets = data.get("preset", [])
    if not presets:
        log("error: no [[preset]] sections found")
        return 2

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    if not contexts:
        log("error: --contexts must contain at least one integer")
        return 2
    args.contexts = contexts

    if args.dry_run:
        log("dry-run: no containers will be started")
        for preset in presets:
            name = preset.get("name")
            if args.only and name not in args.only:
                continue
            try:
                cmd, _container, _port, _served, _model, _gpus, _image, _max_len = build_docker_cmd(preset, defaults)
                print(shlex.join(cmd))
            except Exception as e:
                print(f"# {name}: invalid preset: {e}")
        print(f"# protocol plan: runs={args.runs} contexts={args.contexts} concurrency={args.concurrency} "
              f"out_tokens={args.out_tokens} request_timeout={args.request_timeout}")
        print("# steps: teardown previous -> start container -> wait ready -> warm-up -> "
              "for each run: single-stream per context + concurrency + nvidia-smi -> teardown (unless --keep)")
        return 0

    results_path = out_dir / "results.jsonl"
    done = completed_presets(results_path, str(presets_path), args.runs)

    any_error = False
    filtered = [p for p in presets if not args.only or p.get("name") in args.only]

    for idx, preset in enumerate(filtered):
        name = str(preset.get("name", "unnamed"))
        if name in done and not args.force:
            log(f"skip {name}: already completed (use --force to re-run)")
            continue
        is_last = idx == len(filtered) - 1
        teardown_after = not (args.keep and is_last)
        log(f"running preset: {name}")
        had = run_preset(preset, defaults, args, out_dir, results_path, str(presets_path), teardown_after)
        if had:
            any_error = True

    # Always write the report, even when some presets failed.
    build_report(out_dir)
    if any_error:
        log("one or more presets failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
