# Basalt with runtime LoRA for Qwen4-35B-A3B

Build Basalt from this repository to load separate PEFT LoRA adapters on a
Qwen4-35B-A3B NVFP4 model pack. Load and unload adapters while the server is
running, and select an adapter for each text request. Basalt applies the adapter in memory.

This project is based on [Basalt commit `7e8de8d`](https://github.com/jesdga95/basalt/commit/7e8de8d2789489b3d27710851edc809abe1d0547).

## Adapter support

- Standard PEFT LoRA, ranks 1–128, for the QSA attention projections
  `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
- One GPU and one active request. Other requests can queue. LoRA mode
  disables cache reuse between requests.
- Unsupported targets include GDN, experts, vision, and `lm_head`.
  DoRA, rsLoRA, and adapter bias are also unsupported.

## Build

Use an NVIDIA Blackwell GPU with CUDA 13.0 or newer, CMake 3.30 or newer,
and Python 3.12 or newer. Use Ninja and GCC 13 or newer on Linux, or
Visual Studio 2022 with the C++ workload on Windows. The
[build guide](docs/building.md) covers the toolchain and Python environment.

```sh
git clone https://github.com/ReGo2552/basalt-qwen4-lora.git
cd basalt-qwen4-lora
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

The build produces `bin/basalt` on Linux and `bin\basalt.exe` on Windows.

## Serve with an adapter

Provide a [Qwen4-35B-A3B NVFP4 pack](docs/models/qwen4-35b-a3b.md) and a
compatible PEFT adapter. Create an `adapters/pi` directory and place
`adapter_config.json` and `adapter_model.safetensors` inside it. The
[pi-adapted checkpoint](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted)
is an example.

This Windows command starts a loopback server with an 8K context and speculative
decoding disabled. Set `$Pack` to the path of your model pack.

```powershell
$Pack = 'D:\models\Qwen4-35B-A3B-NVFP4.basalt'
.\bin\basalt.exe serve $Pack --host 127.0.0.1 --port 8080 --max-running 1 --max-context 8192 --kv nvfp4 --spec 0 --lora-root .\adapters
```

Send `{"lora_name":"pi"}` to `POST /v1/load_lora_adapter` to load the
adapter. Include `"lora":"pi"` in the body of `POST /v1/chat/completions`
to select it. Send the same load body to `POST /v1/unload_lora_adapter`
to unload it. Requests without `lora` use the base model.

## Verification

The [verification guide](docs/models/qwen4-lora-qa.md) covers CPU reference
checks, CUDA parity, end-to-end HTTP inference, and the RTX 5060 8 GB profile.
The initial verification recorded a Linux Release build for `sm_120`,
passing CPU loader and protocol checks, and passing HTTP checks with a
scripted backend. Windows builds, real GPU inference with LoRA, and long-context
performance still need verification.

## License

[MIT](LICENSE). See [third-party licenses](THIRD_PARTY_LICENSES). Model and
adapter weights are obtained separately under their own licenses.
