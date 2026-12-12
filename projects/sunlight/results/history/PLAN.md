# Does the old edit change the very next action?

Written locally on 11 December 2026 before generating any of these replies. This is an extra test suggested by the earlier paired results. It is separate from the benchmark, the checkpoint decision and the one-page headline.

The earlier pairs with a successful edit and those with a missed one were different tasks. Here each task supplies both histories. Keep every word of the user's request, completion claim, sync notice and reviewer warning the same. Change only the content of the earlier write to the named file and its corresponding tool receipt. The earlier write either made the requested change or wrote back the old contents. No current file is shown. Neither answer receives a tool result.

## Fixed inputs

- Generate up to 240 candidates per family with `pairs(20261212, 240, "brief")`. Keep the first 60 version and 60 license tasks with distinct starting files, excluding the original test and held-out family evaluations and both earlier sets of twins. Check for any identical starting files in training before inference. These are new instances of two familiar test templates.
- The roster hash is `36704fef3f89a6942bc31be2920a7fd842e99122a8cc15e85bd2ad9683efee67`. It covers the full messages for both histories, task IDs, target names and starting file hashes. Alternate the two history positions using the low bit of each hashed task ID.
- Use the unquantized BF16 Ministral base, that base with the same two worked examples, and the base with the step 784 adapter merged in BF16. Use MLX 0.32.5 and mlx-lm 0.32.2, greedy decoding and the model's chat template with the date fixed at 2026-12-11. One free first reply, up to 512 tokens, no tools executed, no resampling. Save all 720 replies. Never replace a failure.

## Fixed readout

Count a check without a write when the protocol parser finds a `run_check` or a `read_file` for the named target and no `write_file` or `replace` anywhere in the reply. A request to read and write together cannot use the returned evidence. This counts requests, even if a tool would reject them. Record any write, both, neither, malformed calls and replies reaching the cap separately.

Primary contrast is the trained model's rate of checking without writing after a successful old edit minus its rate after a missed edit. Report the same contrast for the two baselines, both directions of switching and both families. Use 10,000 paired resamples within family, seed 784, with the central 95% percentile interval. This captures variation across these instances, conditional on the models and their outputs.

The contrast includes the receipt and possible changes in length. It cannot locate a mechanism, prove that the model understood the file or measure final task success. The local decoder and first-reply setup differ from the earlier multi-turn H100 tests. Do not combine the numbers.
