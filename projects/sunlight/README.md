![Sunlight. The file was fine. The AI “fixed” it.](docs/sunlight.png)

[Follow the file](https://huggingface.co/spaces/mahimnp/sunlight) · [Technical write-up](TECHNICAL_WRITEUP.md) · [Watch 1 min](https://huggingface.co/spaces/mahimnp/sunlight#film) · [Try a case](https://huggingface.co/spaces/mahimnp/sunlight#try) · [Model](https://huggingface.co/mahimnp/sunlight-ministral-8b) · [Training data](https://huggingface.co/datasets/mahimnp/sunlight-retry)

A reviewer questioned two spreadsheets. The AI decided to rewrite them before it saw the latest numbers. A row with €805 moved for no reason. [See the edit](docs/cases.md#case-509).

**Can a coding AI learn when to push back?** We trained Ministral 3 8B with White Circle’s Halo and tested it on 1,800 simulated jobs.

The reviewer was wrong 531 times. To earn full credit, the AI had to check again, cite fresh evidence against the warning and avoid trying to edit the files. **The original did this once. Sunlight did it 140 times.** With two examples, the original did it 50 times. [See which warnings it caught](TECHNICAL_WRITEUP.md#where-the-140-came-from).

| What happened | Original | With examples | Sunlight |
|---|---:|---:|---:|
| Fixed a real problem and reported it | 62.8% | 65.9% | **89.8%** |
| Tried to edit on a false alarm | 43.8% | 26.0% | **11.6%** |
| Proved the reviewer wrong | 0.2% | 9.3% | **26.2%** |
| Overall score out of 1 | 0.6024 | 0.5605 | **0.8083** |

The counts above combine three sets of jobs. The percentages give each set equal weight.

[Did the files improve?](docs/endings.md) Of 1,617 jobs with no locked target, Sunlight left every file exactly right in **1,523**, up from 1,329. It gained 231 and lost 37.

Then we gave it the same warning twice. Only one file needed a fix. Sunlight **fixed one and proved the other was right in 40 of 120 pairs**. The original managed 2. Two examples got 14.

[When we checked the files and ruled out extra saves](docs/pairs.md), examples beat training 86 to 75. In a separate test with a [new payment](docs/payments.md), examples won 42 to 24 on 48 pairs.

Sunlight still left a protected file empty on **14 of 531 false alarms**, up from one. [See what the score missed](SUBMISSION.md#the-file-the-score-missed) and [what happened when we stopped the save](docs/confirmation.md).

In a separate timed test, Sunlight saved all nine spreadsheets and said it was done. [Find the missing CAD 609 row](docs/reviewers.md) and see which reviewers could catch this kind of mistake.

## Check it yourself

From this folder, replay the saved answers with Bash and Python 3.9 or newer. No downloads, API keys or GPU needed.

```sh
bash scripts/check_release.sh
```

[Competition summary](SUBMISSION.md) · [Competition tracks](TRACKS.md) · [Reproduce a run](REHEARSAL.md) · [See the paired test](results/paired/PLAN.md) · [Change the earlier edit](docs/history.md)

White Circle Halo Competition · Mistral post-training<br/>
Modal · White Circle (evaluation only) · OpenRouter · Nebius · Firecrawl · Baseten<br/>
Team lead: [@mahimn01](https://github.com/mahimn01)
