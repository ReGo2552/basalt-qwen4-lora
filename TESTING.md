# Verification

Use the [RTX 5060 quick start](README.md#verify-on-windows--rtx-5060) with a fresh
build, a dedicated local adapter directory and no other clients. Keep the two
original files from each pinned revision. This branch does not ship model or
adapter weights.

1. **Verify the ordinary paths first.** Run `trial-14` on a matching Qwen4-35B-A3B
   NVFP4 pack at 8K with `--spec 0`. The expected rank is 50 across 10 QSA, 30
   DeltaNet and 40 shared-expert projections.
2. **Verify the routed inputs.** The [CPU reference and bank tests](docs/models/qwen4-lora-qa.md#routed-expert-checks)
   check both pinned adapters: 52 ordinary plus 26 routed layers for `OpenUncensored`
   and 62 plus 31 for `nchapman`. Each routed layer has rank 2 for each of its 256
   experts and a scale of 1. These are adapter layout checks, not model inference.
3. **Run the native checks.** From the source directory of the build:

   ```sh
   ctest --test-dir build -C Release --output-on-failure -R '^(qwen4exp_lora_(peft|cpu|bank)_test|lora_protocol_test|routed_lora_plan_test|qsa_lora_parity|shared_lora_parity|gdn_lora_parity|routed_lora_parity)$'
   ```

   A skipped CUDA test is **not** a pass. `gdn_lora_parity` avoids the 32K stress
   allocation, and `routed_lora_plan_test` only checks host-side launch planning.
4. **Run the two real routed adapters, one at a time.** Start with
   `--diag-fixed-experts` to route prompt experts to GPU and verifier experts to
   CPU. Restart with `--adapt-swaps 0` instead of `--diag-fixed-experts` for a
   fixed mixed run. Verify hits and misses in the log and save each report under
   a different filename. Compare repeats within the same placement, not outputs
   across different CPU and GPU kernels. Those may round differently.
5. **Leave speculation and long contexts for separate runs.** Compare greedy
   tokens for the same placement and prompt before evaluating drafter acceptance
   or measuring peak RAM/VRAM, throughput and expert-cache size. Full instructions
   for [mixed placement, swaps and longer contexts](docs/models/qwen4-lora-qa.md#routed-expert-checks)
   are in the detailed guide.

If admission fails, keep the exact error and the engine log. Check that the pack
has uniform native NVFP4/MXFP8 experts at the targeted layers, the pool is enabled,
and the driver has enough available pinnable RAM. A failed admission must not
register the new adapter. Verify that the previous generation still works before
retrying.
