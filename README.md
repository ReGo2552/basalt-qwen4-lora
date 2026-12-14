# Basalt: runtime LoRA and prefix caching for Qwen4-35B-A3B

Fork of [Basalt (`7e8de8d`)](https://github.com/jesdga95/basalt/commit/7e8de8d2789489b3d27710851edc809abe1d0547) that adds hot-swappable runtime PEFT LoRA adapters (including routed MoE experts) and generation-isolated in-memory prefix caching for `Qwen4-35B-A3B` NVFP4/MXFP8 packs.

Load and unload adapters over HTTP while the server is running, select an adapter per request with `"lora"`, and reuse warm conversation prefixes in memory without leaking KV state across the base model or different adapter loads.

## What this fork supports

### Adapter modules

Basalt applies low-rank deltas in memory across all four module families of `Qwen4-35B-A3B` (including routed expert down projections before CPU/GPU result reduction):

| Module | Supported PEFT targets |
| --- | --- |
| Full attention (QSA) | `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj` |
| DeltaNet (GDN) | `linear_attn.out_proj` |
| Shared expert | `mlp.shared_expert.down_proj` |
| Routed experts | `mlp.experts.down_proj` via `target_parameters` |

**Requirements and limits:**
- Target model: `Qwen4-35B-A3B`, single GPU, expert pool enabled (do not pass `--no-pool`), uniform native `NVFP4` or `MXFP8` experts on every routed target layer.
- Standard PEFT LoRA only (no DoRA, rsLoRA, adapter bias, vision targets, or `lm_head`).
- One active text request at a time (`--max-running 1`); additional requests queue.
- Memory bounds: `105 MiB` VRAM for ordinary factors, up to `8` loaded generations and `512 MiB` combined host FP32 factors, and one shared `160 MiB` mapped host window (`cudaHostAllocMapped`) for the active routed adapter.

### Prefix caching with runtime LoRA

- Every adapter load receives a monotonic process-local `generation` ID (returned in the load response and in the `X-LoRA-Generation` header). Generation `0` is the base model.
- Live KV state and parked RAM checkpoints are strictly keyed by `generation`. Switching between `base` and an adapter, or unloading and reloading the same adapter name, never reuses another generation's prefix.
- Disk conversation cache stays disabled in LoRA mode.
- Direct decoding (`--spec 0` or `--spec 1`) enables in-memory prefix reuse by default.
- Speculative decoding with prefix reuse requires naming a supported drafter (`--drafter mtp` or `--drafter dflash2`) and explicitly passing a positive `--prompt-cache N`. Auto-selected drafters and `DMTP` fall back to cold reads.

## Build

Requires an NVIDIA Blackwell GPU (`sm_120`) with CUDA 13.0+, CMake 3.30+, and Python 3.12+. Use Ninja + GCC 13+ on Linux/WSL2, or Visual Studio 2022 (MSVC 19.44+) with CUDA integration on Windows. See [docs/building.md](docs/building.md) for full toolchain instructions.

```sh
git clone https://github.com/ReGo2552/basalt-qwen4-lora.git
cd basalt-qwen4-lora
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

The build outputs `bin/basalt` on Linux/WSL2 and `bin\basalt.exe` on Windows.

## Quickstart: serving an adapter on RTX 5060 8 GB (WSL2)

Place each adapter in its own subfolder inside a trusted `--lora-root` directory (regular `adapter_config.json` and `adapter_model.safetensors` files, not symlinks).

Recommended 128K profile on 8 GB VRAM + ~23 GiB WSL2 RAM (`--drafter mtp --spec 4` keeps 0 experts on SSD and gives the highest overall speed):

```sh
PACK=/mnt/g/models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt
LORA_ROOT=/path/to/adapters

./bin/basalt serve "$PACK" \
  --alias qwen4-35b-a3b-nvfp4 \
  --host 127.0.0.1 --port 8080 \
  --max-running 1 --max-context 131072 \
  --kv nvfp4 --kv-resident 20480 --ple-io direct --pool-workers 4 \
  --drafter mtp --spec 4 --prompt-cache 6 \
  --lora-root "$LORA_ROOT"
```

For 256K context in WSL2, change only `--max-context 262144` (see benchmarks below for the WSL2 RAM tradeoff). Keep automatic expert placement enabled; do not copy diagnostic flags such as `--adapt-swaps 0` or `--expert-cache ...` into normal runs.

Once `[server] weights  loaded` appears, register an adapter while the server is idle:

```sh
curl -fsS http://127.0.0.1:8080/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name":"OpenUncensored"}'
```

Select it per request by adding `"lora": "OpenUncensored"` to `POST /v1/chat/completions` (requests without `"lora"` run the base model; verify the `X-LoRA-Generation` response header). Unload via `POST /v1/unload_lora_adapter` with the same JSON body.

## Tested adapters

| Local folder | Adapter | Rank | Routed layers | Routed footprint (FP32) |
| --- | --- | ---: | ---: | ---: |
| `trial-14` | [ARA, first release](https://huggingface.co/rockerBOO/Qwen4-35B-A3B-heretic-ara-lora/tree/66775e2a78b790da56612f521cb99fef810e4a66/trial-14) | 50 | 0 | 0 MiB (66.4 MiB ordinary) |
| `OpenUncensored` | [FP32, `9ee1c4d`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA/tree/9ee1c4d4a1857b24a48693361224671d3b54e30c) | 2 | 26 | 130.0 MiB (1.7 MiB ordinary) |
| `nchapman` | [Heretic, BF16, `42da444`](https://huggingface.co/nchapman/Qwen4-35B-A3B-Heretic-LoRA/tree/42da444aaa30ef26484db17e8960667bc9067ecc) | 2 | 31 | 155.0 MiB (2.1 MiB ordinary) |

## Measured performance (RTX 5060 8 GB, WSL2 ~23 GiB RAM)

Single-slot auto placement (`--kv nvfp4 --kv-resident 20480 --ple-io direct --pool-workers 4 --prompt-cache 6`), `temperature=0`, `enable_thinking=False`, 256 generated tokens, 3-turn 32.5K conversation (`T1` cold, `T2`/`T3` warm with ~33K cached tokens):

| Profile | Adapter | Experts on SSD | Short Go / RU decode | 32.5K cold prefill / decode | 32.5K warm T2 / T3 decode (TTFT) |
| --- | --- | ---: | ---: | ---: | ---: |
| 128K DFlash 2 (no `--lora-root`) | `base` | 197 (0.3 GiB) | 64.3 / 59.6 tok/s | 1,034 / 72.3 tok/s | 83.1 / 105.8 tok/s (0.40-0.49 s) |
| 128K DFlash 2 (`--lora-root`) | `OpenUncensored` | 309 (0.5 GiB) | 74.8 / 65.1 tok/s | 1,058 / 84.8 tok/s | 89.2 / 120.8 tok/s (0.34-0.35 s) |
| **128K MTP (`--lora-root`)** | `OpenUncensored` | **0** | **86.6 / 73.8 tok/s** | **1,082 / 82.4 tok/s** | **91.5 / 113.5 tok/s (0.36-0.40 s)** |
| 256K MTP (`--lora-root`) | `OpenUncensored` | 905 (1.5 GiB) | 38.5 / 49.7 tok/s | 782 / 57.7 tok/s | 69.5 / 83.0 tok/s (0.51-0.53 s) |
| 256K MTP (`--lora-root`) | `nchapman` | 905 (1.5 GiB) | 60.8 / 56.2 tok/s | 783 / 59.0 tok/s | 71.5 / 88.5 tok/s (0.46-0.51 s) |
| 256K DFlash 2 (`--lora-root`) | `OpenUncensored` | 1,296 (2.1 GiB) | 30.9 / 39.5 tok/s | 687 / 61.2 tok/s | 65.9 / 81.1 tok/s (0.50-0.53 s) |

Full methodology, ablation against `--adapt-swaps 0`, and adapter comparison live in [Test 16 of `qwen4-35b-a3b-8gb-lab`](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/tests/16-basalt-lora-prefix-cache-8gb/REPORT.md). For unit, kernel parity, and HTTP probe procedures, see [TESTING.md](TESTING.md) and [docs/models/qwen4-lora-prefix.md](docs/models/qwen4-lora-prefix.md).

## License

[MIT](LICENSE). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Model and adapter weights are obtained separately under their own licenses.
