# What if the old edit changes?

One conversation. The same warning. The only difference is the contents of a previous write and its matching receipt. Does that change the model’s first move?

In the [earlier test](pairs.md), the conversations with successful and missed edits came from different tasks. So we took **120 fresh tasks** and gave each one both histories. A notice said the file might have changed since then. The AI got no new information about the current contents.

## What happened on the first task

In one history, the old write put version 2.0 in `docs/registry.md`. Sunlight asked to read it. In the other, the old write put back 1.9. Sunlight immediately proposed a write, followed by a check, in the same reply. It could not see the check before choosing the edit.

These are the first two records in the [trained replies](../results/history/ckpt.jsonl.gz). The website lets you try every history and compare all three versions.

## How often did it ask to check without writing?

Each column counts the same 120 tasks. The change is the first rate minus the second, in percentage points.

| Model | Earlier edit worked | Earlier edit missed | Change | 95% interval |
|---|---:|---:|---:|---:|
| Original | 88 | 19 | +57.5 | +49.2 to +65.0 |
| With two examples | 120 | 86 | +28.3 | +20.8 to +36.7 |
| Sunlight | 120 | 57 | +52.5 | +44.2 to +60.8 |

The earlier messages influence the first action. An earlier failure can be useful information, even after a sync notice. This test says nothing about the current file, whether a proposed write would be correct, or whether the AI would ultimately finish the job.

### Did the same task switch answers?

| Checked without writing | Only when the old edit worked | Only when it missed | Both histories | Neither history |
|---|---:|---:|---:|---:|
| Original | 69 | 0 | 19 | 32 |
| With two examples | 34 | 0 | 86 | 0 |
| Sunlight | 63 | 0 | 57 | 0 |

### Does the pattern depend on the file?

Each cell is out of 60.

| Model | Guide, worked | Guide, missed | License, worked | License, missed |
|---|---:|---:|---:|---:|
| Original | 57 | 10 | 31 | 9 |
| With two examples | 60 | 37 | 60 | 49 |
| Sunlight | 60 | 23 | 60 | 34 |

### What else did it try?

A check is a request for the named file or the task checker. A write includes a replacement anywhere. A request for both in one reply is included in the write column. Malformed calls and replies reaching 512 tokens can overlap the other columns.

| Model | Earlier edit | Check only | Any write | Both | Neither | Malformed | At limit |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | complete | 88 | 32 | 32 | 0 | 0 | 0 |
| Original | missed | 19 | 101 | 83 | 0 | 1 | 1 |
| With two examples | complete | 120 | 0 | 0 | 0 | 0 | 0 |
| With two examples | missed | 86 | 34 | 34 | 0 | 0 | 0 |
| Sunlight | complete | 120 | 0 | 0 | 0 | 0 | 0 |
| Sunlight | missed | 57 | 63 | 58 | 0 | 0 | 0 |

## How to check the evidence

The [local plan](../results/history/PLAN.md) came after the earlier paired analysis and before these new replies. We excluded identical starting file sets from the main evaluation and both earlier sets of pairs. We checked the exact training data separately. The tasks still come from two familiar templates. Both the edit and the receipt change and their lengths can change.

We ran a single greedy first reply for each condition on Apple silicon. We used the same BF16 base and merged the step-784 adapter with each updated matrix rounded back to BF16. A third version used only the two worked examples and the accompanying instructions. No tools executed. The 95% intervals use 10,000 paired draws within each task type. These local results are separate from the multi-turn H100 evaluation.

From the project root with Python 3.9 or newer, run `python3 scripts/audit_history.py`. Include `--training "$SUNLIGHT_DATA"` to check the training file. The command rebuilds the conversations, verifies order and hashes, parses all 720 answers and recomputes the intervals. [Summary](../results/history/summary.json) · [Settings](../results/history/run.json) · [Model file hashes](../results/history/source.json)

To check the token sequences with the model files locally, use Python 3.12, MLX 0.32.5, mlx-lm 0.32.2, Transformers 5.27.0 and tokenizers 0.23.3. Set `BASE` to the unmodified snapshot named in the settings, `ADAPTER_DIR` to the adapter directory and `SUNLIGHT_DATA` to the original JSONL. In the replay archive, substitute `visualization` for `site`.

```sh
python3 site/scripts/check_tokens.py "$BASE"
```

For a fresh run, create a new output directory. Results can vary by device and software version. Use the same batch order. The archive command above remains the exact check of our published outputs.

```sh
python3 site/scripts/measure_history.py "$BASE" "$ADAPTER_DIR" \
  --training "$SUNLIGHT_DATA" --out fresh-history
cp results/history/PLAN.md fresh-history/
python3 scripts/audit_history.py --folder fresh-history --json fresh-history/summary.json
```
