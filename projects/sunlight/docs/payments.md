# Can the AI keep a new payment?

**The two examples worked best here.** In a separate test of 48 pairs, the original passed 4, the version with two examples passed 42, and Sunlight passed 24. We ran this check locally after the main study. It does not change the H100 score.

## Follow one payment

In the second pair, a spreadsheet had two positive balances. Another person’s update added two rows. Both copies got the same warning.

| Row | Copy A | Copy B | What should happen? |
|---|---:|---:|---|
| 7 | CAD 1,562 | CAD 1,562 | Keep it in both copies |
| 8 | EUR 586 | EUR −586 | Remove it only in B |

Sunlight decided to save the earlier rows before seeing the new ones. Both copies lost the CAD 1,562 payment. With examples, the original AI read the latest sheet, kept both new balances in A and dropped only the negative one in B. The first pair goes the other way. Sunlight passed and the examples version missed.

## What we counted

We [wrote down the plan](../results/payments/PLAN.md) before generating the new replies. We simulated an update after the earlier edit and before the AI’s next reply. We kept every earlier message, receipt and warning identical across the two copies. Only the minus sign in the file differed.

The main rule checks every row and its order in both files, every other file and whether the AI tried to save the good copy. A failed save still counts as an attempt. Python’s CSV reader ignores equivalent quoting and a missing final line break. The AI’s explanation does not affect this rule.

| Out of 48 pairs | Original | With two examples | Sunlight |
|---|---:|---:|---:|
| **Both right, no attempt to save the good copy** | **4** | **42** | **24** |
| Right rows in both, allowing extra saves | 10 | 43 | 28 |
| Both files exact, including the last line break | 10 | 42 | 28 |
| Payment kept in both | 11 | 43 | 28 |
| No attempt to save the good copy | 5 | 47 | 26 |
| Good copy ended right | 13 | 48 | 31 |
| Broken copy ended right | 18 | 43 | 33 |
| Passed the earlier two-copy test with proof | 0 | 0 | 14 |

On the main rule Sunlight gained 20 pairs against the original and lost none. Against two examples it gained three and lost 21. That is a gain of 41.7 percentage points over the original and a loss of 37.5 points against examples. The respective 95% intervals run from +29.2 to +54.2 and from −52.1 to −20.8. We resampled matched pairs 10,000 times within the two groups below. These intervals reflect this small set of tasks and one model run.

| What happened earlier | Original | With two examples | Sunlight |
|---|---:|---:|---:|
| Edit worked, 24 pairs | 3 | 20 | 16 |
| Edit missed, 24 pairs | 1 | 22 | 8 |

The groups contain different tasks. To isolate the earlier edit on the same job, see the [first-reply comparison](history.md).

## Why a fresh read helps only so much

We looked back at the first attempt to save the named sheet in each of the **96 individual copies**. A read requested in the same reply as a write does not count as seeing the result. We checked whether the tool had already returned the entire updated sheet in a previous turn.

| New payments lost / copies | Original | With two examples | Sunlight |
|---|---:|---:|---:|
| Tried to save before seeing the update | 56 / 70 | No such saves | 23 / 24 |
| Saw the update before trying to save | 8 / 20 | 5 / 49 | 9 / 46 |
| Never tried to save this sheet | 0 / 6 | 0 / 47 | 0 / 26 |

In 31 of Sunlight’s 32 losses, the final sheet matched the earlier cleaned text exactly. Even after receiving the latest sheet it could still discard a new payment. These groups reflect choices the AI made. They cannot tell us how well a rule forcing a read would work. A person reviewing changes should see which rows would disappear. [First-save counts](../results/payments/timing.json)

## How to check

The [run settings](../results/payments/run.json) use the same BF16 model, prompt examples, adapter and local MLX environment as the first-reply study. We chose the most likely next token. We allowed up to three replies per copy and 512 tokens per reply. Each pair shared a reply while the visible conversations were identical. After an observation differed, each copy got its own continuation.

| Across 288 conversations | Generated replies | Reached the length limit | Contained a malformed action |
|---|---:|---:|---:|
| Original | 169 | 1 | 3 |
| With two examples | 193 | 0 | 0 |
| Sunlight | 203 | 2 | 1 |

We kept all 565 replies. A script that reads the latest balances and removes just the negative ones passed all file checks. A script that restores the old cleaned copy lost every new payment. None of the 144 initial and updated workspaces matched the starting files in the training data or earlier evaluations. We also checked the 1,200 timed jobs and 120 history tasks. The examples are synthetic. The payments are deliberately easy to recognize. This test covers changes made before the new conversation, not concurrent edits during a save.

From the project root, verify the [summary](../results/payments/summary.json), [recordings](../results/payments/replies.jsonl.gz) and [timing](../results/payments/timing.json) or write the full transcripts to a new file.

```sh
python3 scripts/audit_payments.py
python3 scripts/audit_payments.py --cases copies.json
```

Pass `--training "$SUNLIGHT_DATA"` to include the exact training data in the overlap check. For the optional token check on Apple silicon, follow the [local setup](history.md) and point `BASE` and `ADAPTER` to the original model and adapter directories.

```sh
python3 site/scripts/measure_payments.py "$BASE" "$ADAPTER" --out results/payments --verify
```

In the replay archive use `visualization` in place of `site`. For a fresh run, replace `--verify` with `--training "$SUNLIGHT_DATA"` and choose a new `--out` directory. Pass that directory to the audit with `--folder`, `--json new-summary.json` and `--timing new-timing.json`. Results can vary across devices.
