# Basalt with runtime LoRA for Qwen4-35B-A3B

Build Basalt from this repository to load separate PEFT LoRA adapters on a
Qwen4-35B-A3B NVFP4 model pack. Load and unload adapters while the server is
running, and select an adapter for each text request. Basalt applies the adapter in memory.

This project is based on [Basalt commit `7e8de8d`](https://github.com/jesdga95/basalt/commit/7e8de8d2789489b3d27710851edc809abe1d0547).

## Adapter support

**v2 preview:** new DeltaNet and shared-expert projections are applied on the
prompt and during generation, without merging weights. This branch is a complete
source checkout. Build it in a fresh directory, next to your current installation.

| Module | Supported PEFT projections |
| --- | --- |
| Full attention (QSA) | `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` |
| DeltaNet (GDN) | `linear_attn.out_proj` |
| Shared expert | `mlp.shared_expert.down_proj` |

- Standard PEFT LoRA, one rank (1–128) and scale per adapter. The FP32 factors
  for all its projections must fit in the **same 105 MiB** device budget.
- One GPU and one active text request. Other requests can queue. LoRA mode
  disables cache reuse between requests, including base-model requests.
- **Not in this preview:** routed `mlp.experts.down_proj` (`target_parameters`),
  vision, `lm_head`, DoRA, rsLoRA, adapter bias or rank/alpha patterns.
  An unsupported target rejects the entire adapter; it is not silently dropped.

## Build

Use an NVIDIA Blackwell GPU with CUDA 13.0 or newer, CMake 3.30 or newer,
and Python 3.12 or newer. Use Ninja and GCC 13 or newer on Linux, or
Visual Studio 2022 with MSVC 19.44 or newer and CUDA integration on Windows. The
[build guide](docs/building.md) covers the toolchain and Python environment.

```sh
git clone --branch v2-preview --single-branch https://github.com/ReGo2552/basalt-qwen4-lora.git basalt-lora-v2
cd basalt-lora-v2
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

The build produces `bin/basalt` on Linux and `bin\basalt.exe` on Windows.

## Verify on Windows / RTX 5060

Use your [Qwen4-35B-A3B NVFP4 pack](docs/models/qwen4-35b-a3b.md) and a dedicated
adapter directory. Put the original `adapter_config.json` and `adapter_model.safetensors`
from [ARA trial-14](https://huggingface.co/rockerBOO/Qwen4-35B-A3B-heretic-ara-lora/tree/66775e2a78b790da56612f521cb99fef810e4a66/trial-14)
in `D:\models\adapters\trial-14`. Use regular files, not links. The
[pi-adapted checkpoint](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted)
is also an example for QSA only.

In PowerShell, from the checkout root, edit the two absolute paths and start
the server. The first run uses an 8K context and speculative decoding off.

```powershell
$Pack = 'D:\models\Qwen4-35B-A3B-NVFP4.basalt'
$QA = 'D:\models\adapters'
uv sync --locked --group test
.\bin\basalt.exe serve $Pack --host 127.0.0.1 --port 8080 --max-running 1 --max-context 8192 --kv nvfp4 --ple-io ram --spec 0 --reproducible --diag-fixed-experts --lora-root $QA
```

In a second PowerShell, from the same directory, set `$Pack` and `$QA` to
the same absolute paths and run this against the idle server:

```powershell
.\.venv\Scripts\python.exe tests/models/qwen4exp/check_lora_http.py --root $QA --pack $Pack --pinned trial-14 --draft off > trial-14-direct.json
```

The check verifies both adapter files by SHA-256, reads the pack twice, and
tests switching between the base model, the trained adapter and two temporary
single-target adapters. See [TESTING.md](TESTING.md) for what to compare.
Omit `--reproducible --diag-fixed-experts` for normal use.

## Serve with an adapter

Send `{"lora_name":"trial-14"}` to `POST /v1/load_lora_adapter` while the
server is idle. Set `"lora":"trial-14"` in the body of `POST /v1/chat/completions`
to select it. Send the same load body to `POST /v1/unload_lora_adapter`
to unload it. Requests without `lora` use the base model.

## Verification

Basalt v0.7.3 built and linked on Linux in Release mode with CUDA 13.2 for
`sm_120`. Both CTest host checks passed, and the CPU loader matched an independent
NumPy reference across all 80 projections in the pinned `trial-14` adapter.
The Python suite passed 38 tests plus four subtests. The HTTP probe passed with
a scripted engine in both direct and draft modes.

Three CUDA parity tests were skipped because the build host had no GPU.
**Real GPU inference, Windows builds and long-context performance were not
tested.** The [verification guide](docs/models/qwen4-lora-qa.md) covers those
checks and the RTX 5060 8 GB profile.

## License

[MIT](LICENSE). See [third-party licenses](THIRD_PARTY_LICENSES). Model and
adapter weights are obtained separately under their own licenses.
