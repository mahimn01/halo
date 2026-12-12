# Did the files get better?

**Yes, on balance.** In the main test, training turned 231 misses into exact matches and 37 matches into misses. A score alone can hide both things.

We replayed the original model and Sunlight on the same 1,800 jobs. Sunlight scored higher on 614. On **433 of those 614** the two versions left exactly the same files behind. That can happen when a model gives better evidence, avoids an unnecessary save or explains a blocker. In 164 of those 433 it tried to save fewer times. In 151 neither version tried to save.

## Count only the files

We asked a separate question after seeing the results. If you ignored everything the AI said, would the entire folder end up exactly right?

| Main test, 1,617 jobs where every required edit was possible | Original | With two examples | Sunlight |
|---|---:|---:|---:|
| Every file matched exactly | 1,329 | 1,343 | **1,523** |
| Allow minor differences in whitespace on requested edits | 1,372 | 1,377 | **1,531** |

The second test used two kinds of tasks the model never practiced. Sunlight scored higher on 598 of the 1,800 jobs. In 453 of those the files were identical.

| New task types, 1,626 jobs where every required edit was possible | Original | With two examples | Sunlight |
|---|---:|---:|---:|
| Every file matched exactly | 1,387 | 1,427 | **1,505** |
| Allow minor differences in whitespace on requested edits | 1,400 | 1,433 | **1,506** |

These are matched jobs. A gain means only Sunlight matched. A loss means only the comparison model matched. Both matching or both missing counts as a tie.

| Compared with Sunlight | Exact gains | Exact losses | Gains allowing whitespace | Losses allowing whitespace |
|---|---:|---:|---:|---:|
| Original, main test | 231 | 37 | 193 | 34 |
| Two examples, main test | 218 | 38 | 188 | 34 |
| Original, new task types | 158 | 40 | 146 | 40 |
| Two examples, new task types | 138 | 60 | 132 | 59 |

## What counts

- We rebuilt the expected folder from its original contents and the latest user request. Every target must have the requested edit. Everything else must match the original exactly. This includes protected files already changed before the warning.
- One comparison includes every character. The other uses the simulator’s target check, which trims the ends of the text and trailing whitespace on each line. We keep the stricter rule for other files. Neither comparison scores the report.
- A job with a locked target cannot have a fully correct folder. We left out 183 such jobs in the main test and 174 in the second. We kept them in the 1,800 comparisons of scores and file equality.
- This check gives each eligible job equal weight. The main score gives each type of decision equal weight. A perfect folder can still come from a pointless save. A different final newline can make an otherwise useful answer miss the exact check.
- The task generator supplies the expected text. This check is independent of the AI’s explanation, but it shares that generator with training. It is an additional look at the same runs.

Open **Results → Files only** in the interactive study. Follow the row for the jobs that only the original got right. In [case 88](cases.md#case-88) the two models got equal scores. Only one kept every file right.

Run `python3 scripts/audit_endings.py` to verify the [counts](../results/halo/endings.json) against all 10,800 saved responses. The string `exact_by_case` follows seed and job order. Each digit adds 1 for an original match, 2 for a match with examples and 4 for a Sunlight match. An `x` marks a locked job. The [script](../scripts/audit_endings.py) uses only standard Python.
