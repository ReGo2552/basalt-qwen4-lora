# Basalt: runtime LoRA and prefix caching for Qwen4-35B-A3B

Build Basalt from this repository to load separate PEFT LoRA adapters on a
Qwen4-35B-A3B NVFP4 model pack. Load and unload adapters while the server is
running, and select an adapter for each text request. Basalt applies the adapter in memory.

This project is based on [Basalt commit `7e8de8d`](https://github.com/jesdga95/basalt/commit/7e8de8d2789489b3d27710851edc809abe1d0547).

## Prefix cache preview

In the [routed preview](https://github.com/ReGo2552/basalt-qwen4-lora/tree/v2-routed-preview),
setting `--lora-root` forced Basalt to read the entire chat history on every request.
The [original two-turn benchmark](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/tests/15-basalt-routed-lora-8gb/REPORT.md#повторный-http-запрос-и-кэш-префикса)
recorded 4,717 prompt tokens read and zero reused, even on the base model.

With `--lora-root`, direct decoding (`--spec 0` or `--spec 1`) can reuse matching
prefixes in memory by default. Keep the adapter loaded between turns and pass
the same `lora` name in each request. The base model and each adapter load
have separate cache identities. Unloading and reloading the same name starts a
new identity. An evicted prefix is read again. Use `--prompt-cache 0` to disable
reuse. Disk conversation caching stays off in LoRA mode.

Speculative reuse is experimental. Explicitly name `--drafter mtp` or
`--drafter dflash2` and set a positive `--prompt-cache N` to opt in. If the
drafter is selected automatically, or if active drafting uses DMTP, the
request reads from the start.

Start with the [8K cold/warm comparison on WSL2](TESTING.md#prefix-cache-on-wsl2),
then try a Pi session at 128K. The benchmark above measured the parent branch.

## Adapter support

Basalt applies a separate low-rank update to the down projection of each
expert selected for a token, before mixing the CPU and GPU results.

| Module | Supported PEFT projections |
| --- | --- |
| Full attention (QSA) | `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj` |
| DeltaNet (GDN) | `linear_attn.out_proj` |
| Shared expert | `mlp.shared_expert.down_proj` |
| Routed experts | `mlp.experts.down_proj` via `target_parameters` |

**Routed requirements:** Qwen4-35B-A3B, one GPU, expert pool enabled (do not
set `--no-pool`) and uniform **native NVFP4 or MXFP8** experts on every routed
target layer. Routed factors use the logical expert ID, not the VRAM slot.
Unsupported layers or formats reject the entire adapter. Use standard PEFT
LoRA, not DoRA, rsLoRA, adapter bias, vision or `lm_head`. The adapter may
specify literal module paths for rank and alpha, not arbitrary regexes. Factor
sizes must fit the limits below.

**Serving limits:** one active text request at a time; others queue.
The device buffer holds 105 MiB of ordinary factors. The host registry holds
up to eight loaded adapters and 512 MiB of combined FP32 factors. Routed factors for the active adapter share a single
160 MiB mapped host memory window, allocated on the first routed load and freed
after the last routed adapter is unloaded. The loader can refuse an adapter if
pinnable RAM is too low. The cache planner reserves headroom for the adapter
copies and mapping; the 160 MiB of factors is not a VRAM allocation.

If you only want the earlier source with DeltaNet and shared experts, use
[`v2-preview`](https://github.com/ReGo2552/basalt-qwen4-lora/tree/v2-preview).

## Build

Use an NVIDIA Blackwell GPU with CUDA 13.0 or newer, CMake 3.30 or newer,
and Python 3.12 or newer. Use Ninja and GCC 13 or newer on Linux, or
Visual Studio 2022 with MSVC 19.44 or newer and CUDA integration on Windows. The
[build guide](docs/building.md) covers the toolchain and Python environment.

```sh
git clone --branch v2-prefix-cache-preview --single-branch https://github.com/ReGo2552/basalt-qwen4-lora.git basalt-lora-prefix
cd basalt-lora-prefix
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

The build produces `bin/basalt` on Linux and `bin\basalt.exe` on Windows.

## Verify on Windows / RTX 5060

Use your [Qwen4-35B-A3B NVFP4 pack](docs/models/qwen4-35b-a3b.md). In a
dedicated adapter directory, create a child folder named for the chosen fixture.
Put its unmodified `adapter_config.json` and `adapter_model.safetensors` there
as regular files, not links. The [pinned revisions](docs/models/qwen4-lora-qa.md#routed-expert-checks)
are verified by the probe.

| Local folder | Adapter | Routed layers |
| --- | --- | ---: |
| `trial-14` | [ARA, first release](https://huggingface.co/rockerBOO/Qwen4-35B-A3B-heretic-ara-lora/tree/66775e2a78b790da56612f521cb99fef810e4a66/trial-14) | 0 |
| `OpenUncensored` | [FP32, 9ee1c4d](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA/tree/9ee1c4d4a1857b24a48693361224671d3b54e30c) | 26 |
| `nchapman` | [Heretic, BF16, 42da444](https://huggingface.co/nchapman/Qwen4-35B-A3B-Heretic-LoRA/tree/42da444aaa30ef26484db17e8960667bc9067ecc) | 31 |

If you have not checked `trial-14` yet, use it to verify ordinary targets
before trying the routed adapters. In PowerShell, from the checkout root,
edit these paths and start the server with an 8K context and speculative
decoding off. This adapter test requires a **cold** server: keep `--prompt-cache 0`.
Use the [separate probe](TESTING.md#prefix-cache-on-wsl2) to test prefix reuse.

```powershell
$Pack = 'D:\models\Qwen4-35B-A3B-NVFP4.basalt'
$QA = 'D:\models\adapters'
uv sync --locked --group test
.\bin\basalt.exe serve $Pack --host 127.0.0.1 --port 8080 --max-running 1 --max-context 8192 --kv nvfp4 --ple-io ram --spec 0 --reproducible --diag-fixed-experts --prompt-cache 0 --lora-root $QA
```

In a second PowerShell, set the same two paths, choose the local folder name
and run the probe against the idle server:

```powershell
$Adapter = 'OpenUncensored'
.\.venv\Scripts\python.exe tests/models/qwen4exp/check_lora_http.py --root $QA --pack $Pack --pinned $Adapter --draft off > "$Adapter-direct.json"
```

The first diagnostic run uses GPU prompt computation and CPU verifier experts.
The probe verifies the adapter files, checks that the pack hash is unchanged,
and compares the base model, trained adapter and synthetic single-target
adapters. Repeat with `nchapman`, then follow [TESTING.md](TESTING.md) to check
mixed GPU/CPU placement. Do not copy diagnostic flags into performance runs.

## Serve with an adapter

Send `{"lora_name":"OpenUncensored"}` to `POST /v1/load_lora_adapter` while the
server is idle. Set `"lora":"OpenUncensored"` in the body of `POST /v1/chat/completions`
to select it. Send the same load body to `POST /v1/unload_lora_adapter`
to unload it. Requests without `lora` use the base model.

## Verification

The Qwen4-only Linux Release build linked with CUDA 13.2 for `sm_120`.
Ten targeted CPU CTests and 44 Python tests plus four subtests passed.
Six CUDA tests were skipped because the build host had no GPU driver.

In the 8K two-turn test, the native request dispatcher reused 6,238 of 6,349
tokens and read 111 new tokens on the second turn. Greedy tokens and logprobs
matched the cold control. The test uses a stand-in model, so it checks state
isolation and reuse, not real-model speed or numerics. The prefix-cache patch
has not been run on an RTX 5060 or tested with a real model on GPU. Follow
[TESTING.md](TESTING.md) to verify it on your setup.

For hardware measurements on the parent revision, see the owner's
[WSL2 benchmark (`aa33b0f`)](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/tests/15-basalt-routed-lora-8gb/REPORT.md).
It used the RTX 5060 8 GB but did not exercise this branch's prefix cache.

## License

[MIT](LICENSE). See [third-party licenses](THIRD_PARTY_LICENSES). Model and
adapter weights are obtained separately under their own licenses.
