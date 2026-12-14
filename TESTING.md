# Runtime QSA LoRA: verification

These are test instructions, not measured speed or quality results. Run from the root of the Basalt checkout produced by the setup script.
Use Python 3.12+ from the [test environment](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/building.md#the-servers-python-environment)
(`uv sync --group test`, then activate `.venv`). The samples below use Linux paths.

## No model, no GPU

```sh
python tests/models/qwen4exp/test_lora_reference.py -v
c++ -O2 -std=c++20 -Iinclude tests/models/qwen4exp/lora_projection_probe.cpp src/models/qwen4exp/lora/peft.cpp -o /tmp/lora-probe
python tests/models/qwen4exp/lora_reference.py /tmp/lora-probe
```

The first check compares the unmerged projection to selected rows of an explicit double-precision
`W + (alpha/r) B A` using synthetic dequantized int8 rows. It checks row positions and widths,
zero scale and non-mutation. The second runs the **actual host loader** on two seeded FP16 PEFT
directories (rank 8, alpha 16, all four projections on all ten QSA layers). A scalar host probe and
NumPy independently compute every output element. It also requires rejection of layer 0 (not QSA).
The rejection line is expected. Neither check runs an inference kernel.

## CUDA, no model

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build build --config Release --target qsa_lora_parity
ctest --test-dir build -C Release -R '^qsa_lora_parity$' --output-on-failure
build/qsa_lora_parity --bench
```

Check the actual result: a skipped GPU test is **not** a pass. Keep the error metrics, row and
rank coverage, capture/replay switch checks and microbench output with the GPU power limit.

## Local HTTP check with a real pack

Use a dedicated loopback server and a new, empty, operator-owned adapter directory. The test
writes temporary PEFT files there, loads and unloads only its own names, and never starts or
stops a server. It needs a single model, no other clients, and access to the exact served pack.
Use `--port N` and `--key-file FILE` on the Python command if needed. Set `PACK` to the absolute
path of the NVFP4 pack and `QA` to the absolute test directory. Use the same paths in both terminals.

1. With the unmodified build, then again with the candidate **without** `--lora-root`, start a
   fresh server for each run. These diagnostic flags fix expert execution for parity, not speed.

   ```sh
   bin/basalt serve "$PACK" --host 127.0.0.1 --port 8080 --kv nvfp4 --max-context 8192 --max-running 1 --spec 0 --reproducible --diag-fixed-experts
   ```

   From the other terminal, run the first line for the unmodified build, the second for the candidate.

   ```sh
   python tests/models/qwen4exp/check_lora_http.py --stock-only --pack "$PACK" --draft off > /tmp/stock.json
   python tests/models/qwen4exp/check_lora_http.py --stock-only --pack "$PACK" --draft off --against /tmp/stock.json
   ```

2. Restart the candidate with the same arguments plus `--lora-root "$QA"`. In the second terminal:

   ```sh
   python tests/models/qwen4exp/check_lora_http.py --root "$QA" --pack "$PACK" --draft off --against /tmp/stock.json > /tmp/direct.json
   ```

3. Restart twice, replacing `--spec 0` first by `--spec 8 --drafter dflash2`, then by
   `--spec 8 --drafter mtp`. Run this check against each. Require actual draft proposals
   and the same greedy content token bytes as direct decoding on stock, A and B.

   ```sh
   python tests/models/qwen4exp/check_lora_http.py --root "$QA" --pack "$PACK" --draft on --against /tmp/direct.json
   ```

The probe hashes the pack before and after the checks (two full reads). Chat requests use the same
session and prompt. It also checks a raw completion and the generation headers on both routes.
First and subsequent answer-token logprob fingerprints must distinguish
stock, A and B, even when greedy text agrees. These are **end-to-end** observations, not proof
of a particular kernel: compare with the CUDA test and engine traces. Replays in the same run
must match exactly. A first-token stream hook attempts to unload the active adapter (409 expected),
then submits competing stock and B requests. They may queue: this tests isolation, not parallel GPU
inference. It also checks invalid and duplicate loads, unknown IDs, zero cached prompt tokens even on
repeat requests, a fresh generation after replacing A's files with B, and stock after all unloads.
If a stream ends before the busy check, increase `--tokens` or use a longer-answer `--prompt FILE`.

## B5-style memory and speed checks

The [8 GB lab launcher](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/configs/launchers/qwen4-basalt.ps1)
is a reference for the RTX 5060 8 GB / 48 GB RAM profile, not LoRA evidence. After the small-context
checks, remove the diagnostic flags. Start with `--max-context 32768`, then 131072, then 262144
only if memory permits. The last configuration is:

```sh
bin/basalt serve "$PACK" --host 127.0.0.1 --port 8080 --kv nvfp4 --kv-resident 20480 --max-context 262144 --ple-io ram --ram-reserve-mib 3072 --drafter dflash2 --max-running 1 --lora-root "$QA"
```

Use a fresh server for **each** sample, with identical UTF-8 prompt files and output cap.
The sample modes omit logprobs and pack reads, and reject a nonzero cache hit.

```sh
python tests/models/qwen4exp/check_lora_http.py --sample base --prompt "$PROMPT" --tokens 256
python tests/models/qwen4exp/check_lora_http.py --sample a --root "$QA" --prompt "$PROMPT" --tokens 256
```

- In one session alternate baseline, candidate, candidate, baseline. First compare stock builds
  without LoRA; then measure enabling the feature with no selection; finally compare stock versus
  selected A on the enabled candidate. Match expert placement in each pair and keep all four raw
  records. Record revisions, pack hash, OS, driver, command, GPU power limit, actual expert slots,
  peak VRAM, host RAM and any paging. Note the extra cost of disabling reuse on multi-turn prompts.
- Record adapter load time separately. Report actual `prompt_n`, `prompt_ms`, `predicted_n`,
  `predicted_ms`, decode windows and draft counts, not just tokens/s. Verify the input length;
  setting the capacity alone does not test a long context. Leave room for chat framing and outputs.
- Use [basalt-bench](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/configuration/diagnostics.md) separately for unadapted engine window
  ms and passes/s. HTTP request times are not kernel timings. Do not treat random fixtures as a
  quality test. For a trained adapter, compare with its own matching BF16 PEFT reference, tokenizer
  and chat template, and run the [paired quality checks](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/precision/quality-suite.md) on stock.
