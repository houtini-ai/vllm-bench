<p align="center">
  <img src="https://raw.githubusercontent.com/houtini-ai/vllm-bench/main/assets/logo.png" width="120" height="120" alt="vllm-bench" />
</p>

# vllm-bench

`vllm-bench` is a single-file, standard-library-only Python 3.11+ harness that benchmarks open-weight LLMs served by vLLM in Docker, one configuration at a time, under one fixed protocol. It records decode speed, prefill speed, time to first token, concurrent throughput, power draw, and peak VRAM, so you can compare weights, quantisations, and vLLM flags on your own GPU.

## Why

Make the most of the GPU you have. The harness runs every preset under the same protocol, so you can change one variable at a time - weights, quantisation, context length, serving flags - and trust that the numbers are comparable. It measures what vLLM actually produces, not what a client-side chunk counter guesses.

## Requirements

- Python 3.11+
- Docker with NVIDIA GPU support
- NVIDIA GPUs
- Linux, or Windows with Docker Desktop and a WSL2 backend
- No Python packages outside the standard library

## Quick start

```bash
cp presets.example.toml presets.toml
# edit presets.toml to point at your models and GPUs
python bench.py presets.toml
```

Run a subset, or change the protocol defaults:

```bash
python bench.py presets.toml --only qwen3.6-27b-awq --only qwen3.6-27b-awq-mtp
python bench.py presets.toml --runs 3 --contexts 0,4096,16384 --concurrency 4 --out results/
```

Output appears in `results/` as JSONL, CSV, and a Markdown table.

## Preset format

Presets live in a TOML file. `[defaults]` applies to every preset unless overridden. Per-preset keys override `gpus`, `port`, `gpu_memory_utilization`, `kv_cache_dtype`, and `image`.

```toml
[defaults]
image = "vllm/vllm-openai:v0.26.0"   # PIN IT. :latest self-upgrades between runs.
gpus = "0"                          # device ids for docker --gpus "device=0"
port = 8001
models_dir = "/path/to/models"      # mounted at /models
hf_cache_volume = "vllm_hf-cache"   # docker volume for the HF cache, so HF-id models don't re-download
gpu_memory_utilization = 0.92
kv_cache_dtype = "fp8"
common_args = ["--enable-prefix-caching", "--max-num-batched-tokens", "8192", "--max-num-seqs", "16"]

[[preset]]
name = "qwen3.6-27b-awq"            # label in results
model = "/models/Qwen3.6-27B-AWQ"   # /models path or HF repo id
served_name = "qwen3.6-27b"
max_model_len = 131072
args = ["--default-chat-template-kwargs", '{"enable_thinking": false}']

[[preset]]
name = "qwen3.6-27b-awq-mtp"
model = "/models/Qwen3.6-27B-AWQ"
served_name = "qwen3.6-27b"
max_model_len = 131072
args = ["--default-chat-template-kwargs", '{"enable_thinking": false}',
        "--speculative-config.method", "mtp", "--speculative-config.num_speculative_tokens", "2"]

[[preset]]
name = "nemotron-super-120b-tp2"
model = "/models/Nemotron-3-Super-120B-AWQ"
served_name = "nemotron-super"
gpus = "0,1"
args = ["--tensor-parallel-size", "2"]
```

## CLI reference

```text
python bench.py presets.toml
python bench.py presets.toml --only preset-a --only preset-b
python bench.py presets.toml --runs 3 --contexts 0,4096,16384 --concurrency 4 --out results/
python bench.py presets.toml --report
```

| Flag | Default | Description |
|---|---|---|
| `--only NAME` | none | Run one preset only; repeat the flag to run multiple named presets |
| `--runs N` | 3 | Number of times to repeat each context/concurrency measurement per preset |
| `--contexts C1,C2,...` | 0,4096,16384 | Context lengths to benchmark |
| `--concurrency N` | 4 | Number of identical short-context requests to run at once; `0` disables concurrent measurement |
| `--out-tokens N` | 400 | Output token count for single-stream decode measurements |
| `--request-timeout S` | 300 | Per-request timeout in seconds |
| `--keep` | off | Leave the last container running instead of tearing down |
| `--report` | off | Rebuild `results.csv` and `results.md` from `results.jsonl` only |
| `--dry-run` | off | Print each `docker run` command and the protocol plan, start nothing |
| `--force` | off | Re-measure presets already in `results.jsonl` (by default they are skipped, so a crashed run resumes) |

## The protocol

1. Tear down any previous bench container. Start one container, never two at once: concurrent vLLM init at 0.92 utilisation is what crashes.
2. Wait for `/v1/models`, with a load budget that scales with the checkpoint size on disk: 90 s per GB, floor 1200 s, and 3600 s for multi-GPU. A timeout is recorded as a harness timeout, never as "model failed".
3. Send a warm-up request and discard it.
4. For each context length, build a prompt from filler text. The prompt length is measured by the server via `POST /tokenize`, never guessed. The prompt is capped at `max_model_len` minus the output length. Stream a chat completion with `ignore_eos` and a fixed output length. Record TTFT, prefill tok/s as `prompt_tokens / TTFT`, and decode tok/s as `(completion_tokens - 1) / (last token time - first token time)`. `completion_tokens` comes from the engine's usage block, never from counting stream chunks: speculative decoding sends bursts per chunk, and chunk-counting under-reads MTP by half or more.
5. Concurrency: send N identical short-context requests at once. Aggregate output tok/s is `total completion tokens / wall time`.
6. Power: sample `nvidia-smi` once a second during decode. Record median watts, peak VRAM, and per-GPU clocks or memory where available.
7. Repeat steps 4-6 for the requested `--runs` count. Report the median and the spread as `(max - min) / median %`. Flag a spread above 3%.
8. Per-request timeout: a wedged engine can keep answering `/health` while a request never returns. This was seen with MTP on a cold 16k prefill. A trip is recorded as `"timeout"`, not as a speed.
9. Tear down.

What the harness deliberately does not do: set sampling from the client (the model's `generation_config` applies), send any model-specific parameter from the client (thinking toggles and similar belong in the server args, via `--default-chat-template-kwargs`), or run quality evals. It measures speed only; pair it with your own task gates.

## Traps this harness avoids

- Measures prompt length with the server's tokeniser, not a client-side guess.
- Counts completion tokens from the engine's usage block, so speculative decoding numbers are not under-read.
- Starts one container at a time, so two vLLM instances never fight for VRAM during init.
- Uses a per-request timeout, so a green `/health` endpoint cannot hide a wedged request.
- Keeps model-specific behaviour such as thinking toggles on the server side.
- Pins the vLLM image by default, so an untagged `:latest` cannot self-upgrade between runs.
- Scales the startup load budget to checkpoint size, so large models are not written off as failures while they are still loading.

## Tests

The tests run offline against a fake OpenAI-compatible server: no Docker, no GPU. They check the traps above - server-measured prompts, usage-counted tokens when a stream sends several tokens per chunk, the flag rules, the report and resume logic.

```bash
python -m unittest discover -s tests
```

## Output files and columns

- `results/results.jsonl` - one row per preset per run
- `results/results.csv` - medians
- `results/results.md` - Markdown table

Columns in `results.csv`:

```text
preset, model, gpus, image, date, runs, decode_ctx0, decode_ctx4k, decode_ctx16k, prefill_16k, ttft_16k_s, conc4_agg, power_w_median, vram_peak_gb, spread_pct, error
```

## Results by model

{{RESULTS_SEPTEMBER_2026}}

## Caveats

- Speed only. A fast model that fails your task is useless; run your own task gates beside it.
- Single-stream numbers and concurrent numbers answer different questions: one user versus a service.
- Results are only comparable within one run of the harness on one machine: same image, same power limit, same driver.
- Loading time depends heavily on the filesystem. A Windows bind mount via WSL2 9P is far slower than a Docker volume on ext4.

## Further reading

- Full write-up: https://houtini.com/articles/how-to-benchmark-vllm/
- Setup guide for vLLM in Docker on Windows: https://houtini.com/articles/how-to-set-up-vllm/
- Flags explained: https://houtini.com/articles/vllm-settings-twelve-local-models/
- KV cache explainer: https://houtini.com/articles/vram-traps-local-llm-inference/

## License

MIT

Built by Richard Baxter at Houtini (houtini.com)
