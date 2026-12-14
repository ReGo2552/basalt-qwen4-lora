# Basalt: runtime LoRA for Qwen4‑35B‑A3B

Experimental source distribution for [Basalt](https://github.com/jesdga95/basalt), pinned to
[`7e8de8d`](https://github.com/jesdga95/basalt/commit/7e8de8d2789489b3d27710851edc809abe1d0547).
Apply the patch with the included setup script to get a complete Basalt checkout with the code,
its Windows quick start and the parity/HTTP tests. No model weights or executables are distributed.

## What it supports

- Separate PEFT adapters at runtime: load, select per text request, unload, all without rewriting base weights.
- Rank 1–128 ordinary LoRA on QSA `q_proj/k_proj/v_proj/o_proj` for Qwen4‑35B‑A3B.
- One GPU and one active request. Clients can queue. Cross-request caches are disabled in LoRA mode.
- Not supported: GDN, experts, vision targets, `lm_head`, DoRA, rsLoRA, adapter bias.

## Check out and verify

On Windows, run from a Visual Studio Developer PowerShell with Git, CUDA 13, CMake 3.30+ and `uv` installed:

```powershell
.\setup.ps1
cd .\basalt
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
ctest --test-dir build -C Release --output-on-failure -R '^(qwen4exp_lora_peft_test|lora_protocol_test|qsa_lora_parity)$'
```

On Linux the checkout command is `sh ./setup.sh`; see the resulting `basalt/README.md` and
`basalt/docs/models/qwen4-lora-qa.md` for test requirements and start commands.

On an RTX 5060 8 GB, start with the existing Qwen4 NVFP4 pack, 8K context, and `--spec 0`.
Use the same prompt and greedy decoding with no LoRA, with LoRA, and then with no LoRA again.
Compare the token log probabilities even if the answer text does not change.

**Verified:** a clean clone of this repository and the setup script reproduce the patched source tree.
The Qwen4-only Linux Release engine built and linked for `sm_120`; the executable reports `v0.7.3`
and exposes `--lora-root`. CPU loader and protocol tests and HTTP tests with a scripted backend passed.
The CUDA parity test was skipped because no CUDA device was available. Real GPU inference, the Windows
build and 128K/256K performance are not validated by these checks.

## Files

- [Patch with code, tests and in-tree docs](patches/qwen4-runtime-lora.patch)
- [Git bundle with the patch commits](bundles/qwen4-runtime-lora.bundle) (requires the pinned upstream commit)
- [Verification guide](TESTING.md)

## Attribution and licenses

Upstream: [jesdga95/basalt](https://github.com/jesdga95/basalt). Hardware baseline:
[ReGo2552/qwen4-35b-a3b-8gb-lab](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab).
See [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Model and adapter
licenses are separate.
