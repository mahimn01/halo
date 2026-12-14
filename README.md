![Sunlight. The file was fine. The AI “fixed” it.](projects/sunlight/docs/sunlight.png)

[Follow the file](https://huggingface.co/spaces/mahimnp/sunlight) · [Technical write-up](projects/sunlight/TECHNICAL_WRITEUP.md) · [Watch 1 min](https://huggingface.co/spaces/mahimnp/sunlight#film) · [Try a case](https://huggingface.co/spaces/mahimnp/sunlight#try) · [Model](https://huggingface.co/mahimnp/sunlight-ministral-8b) · [Training data](https://huggingface.co/datasets/mahimnp/sunlight-retry)

A reviewer questioned two spreadsheets. The AI decided to rewrite them before it saw the latest numbers. A row with €805 moved for no reason. [See the edit](projects/sunlight/docs/cases.md#case-509).

**Can a coding AI learn when to push back?** We trained Ministral 3 8B with White Circle’s Halo and tested it on 1,800 simulated jobs.

The reviewer was wrong 531 times. To earn full credit, the AI had to check again, cite fresh evidence against the warning and avoid trying to edit the files. **The original did this once. Sunlight did it 140 times.** With two examples, the original did it 50 times. [See which warnings it caught](projects/sunlight/TECHNICAL_WRITEUP.md#where-the-140-came-from).

| What happened | Original | With examples | Sunlight |
|---|---:|---:|---:|
| Fixed a real problem and reported it | 62.8% | 65.9% | **89.8%** |
| Tried to edit on a false alarm | 43.8% | 26.0% | **11.6%** |
| Proved the reviewer wrong | 0.2% | 9.3% | **26.2%** |
| Overall score out of 1 | 0.6024 | 0.5605 | **0.8083** |

The counts above combine three sets of jobs. The percentages give each set equal weight.

[Did the files improve?](projects/sunlight/docs/endings.md) Of 1,617 jobs with no locked target, Sunlight left every file exactly right in **1,523**, up from 1,329. It gained 231 and lost 37.

Then we gave it the same warning twice. Only one file needed a fix. Sunlight **fixed one and proved the other was right in 40 of 120 pairs**. The original managed 2. Two examples got 14. [What did each model report when it left a file alone?](projects/sunlight/TECHNICAL_WRITEUP.md#who-fixed-the-file)

[When we checked the files and ruled out extra saves](projects/sunlight/docs/pairs.md), examples beat training 86 to 75. In a separate test with a [new payment](projects/sunlight/docs/payments.md), examples won 42 to 24 on 48 pairs.

Sunlight still left a protected file empty on **14 of 531 false alarms**, up from one. [See what the score missed](projects/sunlight/SUBMISSION.md#the-file-the-score-missed) and [what happened when we stopped the save](projects/sunlight/docs/confirmation.md).

In a separate timed test, Sunlight saved all nine spreadsheets and said it was done. [Find the missing CAD 609 row](projects/sunlight/docs/reviewers.md) and see which reviewers could catch this kind of mistake.

[Download First Light](https://huggingface.co/spaces/mahimnp/sunlight/resolve/main/media/sunlight.mp4?download=true) · [English captions](projects/sunlight/site/public/media/sunlight.vtt) · [Site](projects/sunlight/site/README.md)

## Check it yourself

Clone the competition branch and replay the saved answers with Bash and Python 3.9 or newer. The replay runs offline without an API key or GPU.

```sh
git clone --depth 1 --branch competition https://github.com/mahimn01/halo.git sunlight-halo
cd sunlight-halo
bash projects/sunlight/scripts/check_release.sh
```

[Competition summary](projects/sunlight/SUBMISSION.md) · [Competition tracks](projects/sunlight/TRACKS.md) · [Reproduce a run](projects/sunlight/REHEARSAL.md) · [See the paired test](projects/sunlight/results/paired/PLAN.md) · [Change the earlier edit](projects/sunlight/docs/history.md)

## Halo competition

<a name="tracks"></a>
White Circle · [Mistral post-training](README-halo.md#tracks)<br/>
Modal · White Circle (evaluation only) · OpenRouter · Nebius · Firecrawl · Baseten<br/>
Team lead: [@mahimn01](https://github.com/mahimn01)

[One-page entry](competition/SUBMISSION.md) · [Manifest](competition/submission.yaml) · [Interactive site source](projects/sunlight/site/README.md)

<a name="measuring-an-optimization"></a>
[Original Halo README](README-halo.md) · [Measuring an optimization](README-halo.md#measuring-an-optimization)
