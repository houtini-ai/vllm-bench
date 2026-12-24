<p align="center">
  <img src="https://raw.githubusercontent.com/houtini-ai/vllm-bench/main/assets/logo.png" width="120" height="120" alt="vllm-bench" />
</p>

# vllm-bench

**Full write-up:** [How to Benchmark vLLM: Find the Best Model, Quant and Settings for Your GPU](https://houtini.com/articles/how-to-benchmark-vllm/) · **Results explorer:** [houtini-ai.github.io/vllm-bench](https://houtini-ai.github.io/vllm-bench/)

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
4. For each context length, build a prompt from filler text. The prompt length is measured by the server via `POST /tokenize`, never guessed. The prompt is capped at `max_model_len` minus the output length. Stream a chat completion with `ignore_eos` and a fixed output length. Every measured prompt starts with a unique marker, so prefix caching can never serve it from cache: TTFT and prefill are a cold prefill on every run. Record TTFT, prefill tok/s as `prompt_tokens / TTFT`, and decode tok/s as `(completion_tokens - 1) / (last token time - first token time)`. `completion_tokens` comes from the engine's usage block, never from counting stream chunks: speculative decoding sends bursts per chunk, and chunk-counting under-reads MTP by half or more.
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
- Publishes the server port on `127.0.0.1` only, so a benchmark never leaves a model open to your network. Set `bind = "0.0.0.0"` if you need it reachable.
- Keeps model-specific behaviour such as thinking toggles on the server side.
- Pins the vLLM image by default, so an untagged `:latest` cannot self-upgrade between runs.
- Scales the startup load budget to checkpoint size, so large models are not written off as failures while they are still loading.
- On Windows in Git Bash, container paths such as `/models/...` or `/v1/completions` get rewritten to `C:/Program Files/Git/...` before Docker sees them. The harness sets `MSYS_NO_PATHCONV=1` for its own calls; set it yourself for any `docker exec` you run by hand, including `vllm bench serve`.

## Tests

The tests run offline against a fake OpenAI-compatible server: no Docker, no GPU. They check the traps above - server-measured prompts, usage-counted tokens when a stream sends several tokens per chunk, the flag rules, the report and resume logic - and that `charts.py` writes valid SVGs with zero-based axes from a small fixture CSV.

```bash
python -m unittest discover -s tests
```

## Charts

`charts.py` turns any `results.csv` from `bench.py` into four static SVG charts: a decode-speed ranking, speed against tool-eval quality (only when the CSV has a `tool_eval` column), one request against four at once, and tokens per watt. Standard library only, like the harness.

```bash
python charts.py results/results.csv --out charts/
python charts.py results/results.csv --out charts/ --source "Source: my rig, vLLM 0.26.0"
```

Optional extra columns it reads: `quant`, `extraction`, `coding`, `tool_eval` (as `n/d`; `n/a` or blank is skipped, never plotted as zero). Models on more than one GPU are hatched and labelled. For interactive charts, load the same file into the [results explorer](https://houtini-ai.github.io/vllm-bench/); it is read in your browser and nothing is uploaded.

## Output files and columns

- `results/results.jsonl` - one row per preset per run
- `results/results.csv` - medians
- `results/results.md` - Markdown table

Columns in `results.csv`:

```text
preset, model, gpus, image, date, runs, decode_ctx0, decode_ctx4k, decode_ctx16k, prefill_16k, ttft_16k_s, conc4_agg, power_w_median, vram_peak_gb, spread_pct, unstable, error
```

## Results by model

### December 2026, coding models

Eight models, scored on speed, code accuracy (/96, by running the code) and tool-calling (/147). Qwen4 has no tool-calling score, and Qwen3.8-Flash-Next, which runs on llama.cpp, has speed and the bigger coding jobs only. The table, charts and launch commands are in the [results explorer](https://houtini-ai.github.io/vllm-bench/); the data is in [`docs/data/sweep-2026-12.json`](docs/data/sweep-2026-12.json).

**Bigger coding jobs (22 to 24 Dec 2026).** Five of the models also did three real multi-file changes from our own repos, three tries each, scored with tests they never saw. The explorer has the results for each job.

| Model | Hidden tests passed | Jobs fully done | Tries that broke an existing test | Minutes a try |
|---|---|---|---|---|
| Qwen3.8-Flash-Next-125B, thinking capped at 8,192 tokens | 100% | 9 of 9 | 0 of 9 | 18 to 37 |
| Qwen4-35B-A3B | 95% | 6 of 9 | 0 of 9 | 3 to 22 |
| Qwen3.6-35B-A3B | 84% | 3 of 9 | 3 of 9 | 4 to 40 |
| Qwen3.8-Flash-Next-125B, no thinking cap | 77% | 5 of 9 | 0 of 9 | 19 to 38 |
| Qwen3-Coder-Next-80B-A3B | 76% | 1 of 9 | 2 of 9 | 3 to 41 |
| Qwen3-Coder-30B-A3B | 50% | 0 of 9 | 3 of 9 | 1 to 5 |

Flash-Next ran one try at a time and the others three at once, so its minutes are not a like-for-like comparison. Qwen4 is our default coder.

### September 2026, two RTX 4090 48GB

Two modded RTX 4090 48GB cards (Ada, 96GB total), 330 W power limit per card, vLLM 0.26.0 pinned, measured 26 Sep 2026. Every figure is the median of three runs under the protocol above.

Explore these results interactively, or load your own `results.csv` into the same charts, at **[houtini-ai.github.io/vllm-bench](https://houtini-ai.github.io/vllm-bench/)**. The data is in [`results/example-sweep-2026-09.csv`](results/example-sweep-2026-09.csv) and all four static charts are in [`assets/charts/`](assets/charts/).

<p align="center"><img src="assets/charts/decode-ranking.svg" width="800" alt="Decode speed by model: horizontal bars, short prompt, with a tick at 16k; two-GPU models hatched and labelled"></p>

The three quality gates ran in the same container, beside the speed runs. They are separate from `bench.py`, which measures speed only:

- **Extraction (n/8):** eight fields extracted as JSON with structured output.
- **Coding (n/12):** one task, twelve test cases, one sample.
- **Tool-eval (n/147):** 49 tool-calling cases, three samples each, at temperature 0.2.
- **n/a** means the model was launched without a tool parser, so the tool pack cannot score it. That is not a score of zero.

W is the median board power during decode: the working card only for one-card rows, both cards added for two-card rows. Spread is (highest minus lowest) divided by the median across the three runs, for the worst context; `bench.py` flags anything over 3%.

| Model | Quant | GPUs | Decode short / 4k / 16k (tok/s) | 4 at once, total (tok/s) | Cold 16k TTFT (s) | W | Spread | Extraction | Coding | Tool-eval |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LFM2.5-1.2B | BF16 | 1 | 309.5 / 309.1 / 299.6 | 1006.6 | 0.5 | 227 | 0.2% | 5/8 | 6/12 | 103/147 |
| LFM2.5-8B-A1B | BF16 | 1 | 203.9 / 202.6 / 199.6 | 439.0 | 0.7 | 210 | 0.2% | 7/8 | 7/12 | 132/147 |
| Nemotron-3.5-Lightning-30B | FP8 (W8A8) | 1 | 161.1 / 160.5 / 160.1 | 296.9 | 1.6 | 196 | 1.6% | 7/8 | 12/12 | 123/147 |
| Gemma 4 26B-A4B | QAT AWQ INT4 | 1 | 154.4 / 145.6 / 129.9 | 439.9 | 1.3 | 210 | 0.1% | 8/8 | 12/12 | 135/147 |
| gpt-oss-120b | MXFP4 | 2 | 151.2 / 146.9 / 138.4 | 351.1 | 2.8 | 328 | 0.0% | 6/8 | 12/12 | 138/147 |
| Qwen3.6-27B + MTP | AWQ INT4 + MTP | 1 | 64.2 / 60.9 / 61.9 | 196.8 | 7.1 | 225 | 5.0% (over 3%) | 8/8 | 9/12 | 120/147 |
| Nemotron-3-Super-120B | AWQ-4bit | 2 | 63.4 / 63.4 / 63.3 | 176.8 | 5.3 | 414 | 0.6% | 6/8 | 12/12 | n/a |
| Devstral-Small-2-24B | AWQ | 1 | 60.8 / 59.4 / 56.2 | 237.9 | 5.7 | 285 | 0.0% | not scored | 12/12 | n/a |
| Llama-4-Scout | INT4 | 2 | 51.5 / 51.3 / 50.3 | 113.2 | 6.7 | 386 | 0.2% | 7/8 | 12/12 | n/a |
| Qwen3.6-27B AutoRound | AutoRound INT4 | 1 | 51.3 / 50.8 / 49.6 | 177.9 | 6.8 | 274 | 0.0% | 8/8 | 12/12 | 114/147 |
| Ternary-Bonsai-27B | AWQ | 1 | 51.0 / 50.5 / 49.4 | 177.1 | 6.8 | 271 | 0.0% | 6/8 | 12/12 | n/a |
| Qwen3.8-27B (split, TP2) | AWQ INT4 | 2 | 50.3 / 51.3 / 48.7 | 163.4 | 9.0 | 416 | 15.3% (over 3%) | 8/8 | 12/12 | 131/147 |
| Qwen3.6-27B | AWQ INT4 | 1 | 47.4 / 47.0 / 46.0 | 167.5 | 6.8 | 274 | 0.0% | 8/8 | 12/12 | 120/147 |
| Qwen3.6-27B NVFP4 | NVFP4 | 1 | 43.1 / 42.8 / 41.9 | 152.6 | 6.1 | 264 | 0.2% | 6/8 | 12/12 | 127/147 |
| Gemma 4 31B | QAT W4A16 | 1 | 42.1 / 40.0 / 36.5 | 159.9 | 10.0 | 267 | 0.0% | 8/8 | 12/12 | 147/147 |
| Qwen3.8-27B | AWQ INT4 | 1 | 35.8 / 35.6 / 35.0 | 128.1 | 6.7 | 283 | 0.0% | 7/8 | 12/12 | 128/147 |
| Qwen3.8-27B (pipelined, PP2) | AWQ INT4 | 2 | 33.5 / 33.3 / 32.7 | 119.9 | 5.3 | 335 | 0.0% | 7/8 | 12/12 | 128/147 |
| Llama-3.3-70B | AWQ INT4 | 1 | 23.2 / 22.8 / 21.8 | 91.1 | 17.8 | 304 | 0.0% | 6/8 | 5/12 | n/a |
| Llama-3.3-70B FP8 | FP8 | 2 | 18.4 / 18.3 / 17.9 | 66.6 | 15.7 | 453 | 4.9% (over 3%) | 7/8 | 0/12 | n/a |
| Qwen3.8-27B block-FP8 | block-FP8 | 1 | 16.6 / 16.5 / 16.4 | 77.1 | 4.4 | 219 | 0.0% | 8/8 | 12/12 | 133/147 |
| Qwen3.6-27B block-FP8 | block-FP8 | 1 | 16.6 / 16.5 / 16.4 | 77.1 | 4.4 | 218 | 0.0% | 8/8 | 12/12 | 126/147 |

Devstral-Small-2-24B's extraction gate is "not scored": the server rejected the structured-output request.

<p align="center"><img src="assets/charts/speed-vs-quality.svg" width="800" alt="Scatter of decode speed against tool-eval pass rate, zero-based axes, every point labelled"></p>

#### What didn't run

- **GLM-4.7-Flash** (GPTQ 4-bit) generated no tokens under the protocol on vLLM 0.26.0. The engine crashes on any prompt longer than one prefill chunk (8,192 tokens here), so there is no speed row. It is in the example CSV as a failed row.
- **Qwen3-Coder-Next 80B** was not measured: its AWQ 8-bit checkpoint is 86.9 GB and the disk had 85 GB free.
- **Three further models** were no longer on disk and were not re-downloaded for this run.

#### Findings

- **The Qwen3.6-27B quantisation ladder**, single stream on one card: block-FP8 16.6, NVFP4 43.1, AWQ INT4 47.4 (our everyday setup), AutoRound INT4 51.3, AWQ INT4 with MTP speculative decoding 64.2 tok/s. AutoRound is 8% faster than AWQ with equal extraction and coding gates. NVFP4 runs on Ada but is 9% slower than AWQ.
- **Block-FP8 is kernel-bound, not model-bound.** Two different 27B Qwen models on the official block-FP8 checkpoints both read 16.6 / 16.5 / 16.4 tok/s. The untuned block-FP8 kernel sets the speed, at about 220 W with the card partly idle.
- **MTP adds 35%** (64.2 against 47.4 tok/s) but its spread is 5%: runs of 65.2, 62.0 and 64.2, because draft acceptance varies with the content. It completed the cold 16k prefill without a deadlock in this run. One run without a deadlock is one run, not proof that it is safe.
- **Tensor parallel across two cards** (Qwen3.8-27B AWQ) is 40% faster single stream (50.3 against 35.8 tok/s) and 28% faster at four requests at once (163.4 against 128.1). The cost is prefill: cold 16k time to first token is 9.0 s against 6.7 s on one card. Its single-stream spread was 15% (45.0, 52.7, 50.3); the four-way runs were tight.
- **Pipeline parallel across two cards is slower both ways**: 33.5 tok/s single stream and 119.9 at four at once, against 35.8 and 128.1 on one card.
- **gpt-oss-120b's earlier erratic numbers were the instrument.** Our old measure started its clock on the first `content` token while the engine's usage count already included the analysis-channel tokens, so decode read too high with a wide spread. Timing from the first token of any channel gives 151.2 tok/s with 0.0% spread. `bench.py` does this by default.

<p align="center"><img src="assets/charts/concurrency.svg" width="800" alt="Paired bars: one request against four at once, output tokens per second, per model"></p>

## Caveats

- Speed only. A fast model that fails your task is useless; run your own task gates beside it.
- Single-stream numbers and concurrent numbers answer different questions: one user versus a service.
- Results are only comparable within one run of the harness on one machine: same image, same power limit, same driver.
- Loading time depends heavily on the filesystem. A Windows bind mount via WSL2 9P is far slower than a Docker volume on ext4.

## Further reading

- Full write-up: https://houtini.com/articles/how-to-benchmark-vllm/
- Results explorer: https://houtini-ai.github.io/vllm-bench/
- Setup guide for vLLM in Docker on Windows: https://houtini.com/articles/how-to-set-up-vllm/
- Flags explained: https://houtini.com/articles/vllm-settings-twelve-local-models/
- KV cache explainer: https://houtini.com/articles/vram-traps-local-llm-inference/

## License

MIT

Built by Richard Baxter at Houtini (houtini.com)
