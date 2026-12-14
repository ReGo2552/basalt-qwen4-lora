# Verification

Run the [RTX 5060 quick start](README.md#verify-on-windows--rtx-5060) with a fresh build,
a dedicated local adapter directory and no other clients. The pinned check uses the first
`trial-14` release (rank 50, alpha 50): 10 full-attention, 30 DeltaNet and 40 shared-expert
projections. Use the original files; do not strip targets to force an adapter to load.

## What counts as a pass?

1. **On the host**, [compare the C++ loader against NumPy](docs/models/qwen4-lora-qa.md#no-model-no-gpu).
   The expected failure for a QSA projection on layer 0 is deliberate.
2. **With a Blackwell GPU**, run these tests from the build's source directory:

   ```sh
   ctest --test-dir build -C Release --output-on-failure -R '^(qwen4exp_lora_peft_test|lora_protocol_test|qsa_lora_parity|shared_lora_parity|gdn_lora_parity)$'
   ```

   Confirm all five ran. The lightweight DeltaNet test skips the 32K stress case. A skipped CUDA test is **not** a pass.
3. **With your own pack**, check the exit code and save `trial-14-direct.json` and the server
   log. The probe compares the first and later log probabilities, tests that base-model
   results return after switching, and verifies that the pack hash is unchanged. The visible
   text alone cannot tell you whether an adapter was applied.
4. Only then repeat with [DFlash2 or MTP](docs/models/qwen4-lora-qa.md#trained-adapter-on-rtx-5060-8-gib).
   Compare the greedy output tokens against the matching direct run; measure draft acceptance
   separately. Do not mix in performance flags or change the prompt between paired runs.

The [complete guide](docs/models/qwen4-lora-qa.md) includes synthetic adapters, HTTP isolation
tests and a staged 32K/128K/256K memory and speed check.
