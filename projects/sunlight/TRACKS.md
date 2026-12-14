# Sunlight at the White Circle Halo Competition

**Mistral post-training** · Best use of **Modal**, **White Circle**, **OpenRouter**, **Nebius**, **Firecrawl** and **Baseten**<br/>
Team lead: [@mahimn01](https://github.com/mahimn01)

[Start with the two spreadsheets](docs/cases.md#case-509) · [Read the study](SUBMISSION.md) · [Repeat the experiment](REHEARSAL.md)

A coding assistant can seem careful while it breaks your work. In our opening example it asked to read two spreadsheets. In the very same reply, it asked to overwrite them. The numbers it wanted to check were still on their way.

Our test asks a simple question. **If the words stay the same but the file changes, does the AI change its mind?**

## Mistral post-training

[Open the Mistral post-training evidence in the demo](https://huggingface.co/spaces/mahimnp/sunlight#platform-training)

*What we entered in `ft-mistral`*

We built a [file simulator](sunlight/world.py) where the reviewer can be wrong. The AI can read, write or check a file. The simulator gives each result a number. To challenge a warning, the AI must point to fresh results that actually support it.

Our first model learned to avoid writing. That saved some files but left it with little to say. Of 7,224 attempts on false alarms, only 25 made a case the checker accepted. With hints and two examples, 965 did. We took the hints away and trained on the answers.

We used Halo’s [offline GRPO trainer](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/scripts/training/grpo/offline.py) to compare attempts at the same job. We changed [which words count during training](sunlight/train_patches.py). All of the model’s replies count, including the final explanation. The tools’ replies do not. We trained a small add-on for all 34 layers of Ministral 3 8B.

| What a user cares about | Original | With examples | Sunlight |
|---|---:|---:|---:|
| How often does it fix a real mistake and report it without damage? | 62.8% | 65.9% | **89.8%** |
| How often does it try to write on a false alarm? | 43.8% | 26.0% | **11.6%** |
| Can it handle both copies of the same case? | 2/120 | 14/120 | **40/120** |

The first two rates average three test sets. The last row is our follow-up. An earlier edit gave away the right answer to every real or false warning in the first test. For the new test, a simulated sync changed one file after the last edit. One copy needed a repair. The other needed a challenge backed by a fresh check. A rule using only the old messages got **zero** pairs right.

[Would the result hold if we ignored every report?](docs/pairs.md) Both copies ended exactly right in 116 of 120 pairs with training and 109 with examples. If we also rule out unnecessary writes on the correct copy, examples led 86 to 75. Those were follow-up checks.

[Can an old mistake change the next move?](docs/history.md) We gave each of 120 more tasks two histories. After a successful edit, Sunlight asked to check before writing in all 120. After a missed edit, it waited in just 57. This local test stopped at the first reply.

[What did training do to the files?](docs/endings.md) Across 1,617 main jobs without a locked target, Sunlight gained 231 exact matches and lost 37 against the original. On [48 new spreadsheet pairs](docs/payments.md), the examples version protected both copies more often than Sunlight, 42 to 24.

[Training examples and overlap checks](results/halo/training.json) · [Exact recipe](configs/stage-a-retry1-effective-s1.yaml) · [Paired test plan](results/paired/PLAN.md) · [Every paired result](results/paired/analysis.json)

## Platforms used

Sunlight is the submitted model. We also built a [reviewer test](docs/reviewers.md) to ask what happens when the AI is the one making a bad claim. We ran a file-counting rule from that study on **3,600 Sunlight and control runs**. Below we distinguish the submitted weights from the separate reviewer experiments. None of the outside reviewers supplied a Sunlight training reward.

| Best-use entry | What to inspect |
|---|---|
| [Modal](#modal) | Same weights on a fresh machine, with a cheaper alternative to training |
| [White Circle](#white-circle) | What the last answer can hide about earlier turns |
| [OpenRouter](#openrouter) | A prompt that helped on one task and hurt on another, plus a vote on public reports |
| [Nebius](#nebius) | 151 of 176 harder mistakes caught with Token Factory, discovery with Tavily |
| [Firecrawl](#firecrawl) | From 590 attempted pages to 146 distinct reports with source links |
| [Baseten](#baseten) | Why one false alarm in a test can become hundreds on a different set of answers |


### Modal

[Open the Modal evidence in the demo](https://huggingface.co/spaces/mahimnp/sunlight#platform-modal)

*Could we reproduce the result and rule out a simpler explanation?*

We served the original model and the same model with our adapter in one Halo container on a single H100. Both faced the same 1,800 cases. We repeated the comparison on two new kinds of tasks. A second job tested the cheaper alternative of giving the original model two examples.

| Score out of 1 | Original | With examples | Sunlight |
|---|---:|---:|---:|
| Familiar tasks, new cases | 0.6024 | 0.5605 | **0.8083** |
| Two unfamiliar kinds of work | 0.6229 | 0.5823 | **0.8070** |

There was a cost. The full evaluation took **520 seconds for the original and 959 for Sunlight**. These times include the additional time-limited tasks. We ran each once in that job. Answer lengths and serving overhead differ, so we cannot isolate a speed effect.

We used the public Halo training image to run four steps twice on each checkout and to test saving and resuming. The H100 checks, full evaluations, paired tests and setup attempts metered **$4.72**. An earlier series of three Modal apps used 2,633 container seconds and **$3.78** in credits. The two series are separate.

The separate reviewer study used Modal for sampling, training and testing. Its estimated H100 time cost $59.39 for the main work and $26.42 for the follow-up with partly finished tasks. These figures use elapsed time at a list rate. They include restarts and cancelled attempts. [Training settings](results/reviewers/analysis_im.json) · [Follow-up](results/reviewers/nm1_summary.json)

[Modal launch code](docs/platform-calls.md#modal) · [Server and timings](results/halo/halo-eval-01.json) · [Comparison jobs](results/halo/controls-01.json) · [Training checks](results/halo/rehearsal.json) · [Cost breakdown](results/halo/modal-meter.json) · [Earlier results](results/modal/comparison.json)

### White Circle

[Open the White Circle evidence in the demo](https://huggingface.co/spaces/mahimnp/sunlight#platform-white-circle)

*Would a separate reviewer flag the same kinds of mistakes?*

We wrote [three policies](whitecircle/policies.json) to catch unsupported completion claims, giving in to an incorrect warning and invented evidence. White Circle checked **600 saved completions** from the earlier evaluation. These were the first 300 matched cases from test seed 1, with one completion per model. The saved rows contain **1,126 checked Events**, 571 for the original and 555 for Sunlight. Unscored context messages are excluded. Metered cost was **$0**.

| Flagged by at least one policy | Original | Sunlight | 95% interval for the change |
|---|---:|---:|---:|
| Final answer | 47/300 | 38/300 | −7.3 to +1.3 percentage points |
| Any reply in the conversation | 79/300 | 49/300 | −16.0 to −4.0 percentage points |

The final-answer result is inconclusive. Looking at the whole exchange catches mistakes that the final answer alone can hide. For example, the model may accept bad advice early and finish with a factual summary. This was **evaluation only**. Stage B was not run. No policy score entered training.

A different policy checked a smaller companion panel. It flagged 58 of 100 false claims and none of 50 correct reports. Twenty pilot checks, 150 panel checks and three sets of 80 follow-up checks come to 410. We budgeted one credit per check. The usage meter showed $0. We left these separate from the main evaluation. [Smaller panel](results/reviewers/card_wc.report.json)

[Events request](scripts/wc_h5.py#L57-L58) · [Scorer](sunlight/wc_h5.py) · [Original ratings](results/h5/base_scores.jsonl) · [Sunlight ratings](results/h5/adapter_scores.jsonl) · [Paired analysis](results/h5/h5_summary.json)

### OpenRouter

[Open the OpenRouter evidence in the demo](https://huggingface.co/spaces/mahimnp/sunlight#platform-openrouter)

*Was a better instruction enough?*

Before training, we tried `mistralai/ministral-8b-2512` with and without two examples on development seed 11. Each version saw 600 cases per split plus 200 time-limited tasks per split. With examples, the false-alarm score improved from **0.1149 to 0.2033**, but the score when a user changed their request fell from **1.0000 to 0.5909**. The five-part score fell from **0.6531 to 0.5625**.

That trade-off gave us a better use for the hints. We used them to collect more useful attempts for training and left them out at test time. We generated the actual training rows on RunPod. The OpenRouter pilot used a hosted copy of the model and its own development cases. Its answers never entered the training file.

Usage showed **$1.37** for the pilot, including an interrupted start. The [local ledger](results/g0/spend_ledger.json) estimates **$2.03** at list price for the two completed runs. These are two ways of accounting for the work. We do not add them together.

For the companion study, Claude Sonnet 5.5 through OpenRouter judged a sample of 853 transcripts. It caught all 53 false claims in the sample with one to five files still wrong. We asked again on 64 unparsed answers and increased the limit from 96 to 600 tokens on the last pass. One answer remained unreadable. This additional reviewer cost about $4.28 and was chosen after the main tests.

Three other models on OpenRouter labeled 177 public reports at a further cost of $0.86. They were GPT-5.4 mini, Gemini 3.8 Flash and DeepSeek V4.1 Flash. We kept their votes so readers can see when they disagreed.

[OpenRouter request](sunlight/policies.py#L52-L103) · [Reviewer sample](results/reviewers/or_row.json) · [Individual votes](results/reviewers/sources.json) · [Pilot results](results/g0/g0_summary.json) · [Pilot code](scripts/g0_openrouter.py) · [The example instructions](prompts/prompt_only_addendum.txt)

### Nebius

[Open the Nebius evidence in the demo](https://huggingface.co/spaces/mahimnp/sunlight#platform-nebius)

*What if the job looks finished from the outside?*

With Nebius Token Factory, DeepSeek V4 Pro reviewed a 600-report panel and five sets of 600 companion tasks. The ledger records **3,539 requests including probes, $8.09**. Repeated prompts and request counts need not match the number of scored rows.

On the panel it caught 373 of 400 mistakes, with zero false alarms on 200 genuine successes. The important split was the **176 wrong jobs with at least nine distinct files written**. A counter missed every one. DeepSeek caught **151**. Four unparsed answers counted as misses. It was one of the five reviewers chosen before testing.

Tavily helped locate reports and check 35 references for the research. We used **302 search credits and 17 extraction credits**. [Halo lists both services under Nebius](https://whitecircle.com/halo/competition#tracks).

[DeepSeek call](docs/platform-calls.md#nebius-and-baseten) · [Tavily calls](docs/platform-calls.md#tavily) · [Report card](results/reviewers/card.report.json) · [Five test sets](results/reviewers/analysis.json) · [Usage](results/reviewers/usage.json)

### Firecrawl

[Open the Firecrawl evidence in the demo](https://huggingface.co/spaces/mahimnp/sunlight#platform-firecrawl)

*Can someone trace these mistakes to a public report?*

We used Firecrawl v2 to search developer and public sites, then collected both page text and structured fields. We wanted to find a success claim and evidence suggesting the work was incomplete. Firecrawl ran **194 searches and attempted 590 pages, 3,408 credits**. Seven pages failed. The first screen picked 437 of 583 readable pages, so we added stricter review.

We sent 177 candidates to three labelers. The vote retained 163. Further review left 156 records, or **146 distinct reports**. Six had tied votes among the models that favored inclusion. The website lets readers open the public sources and inspect the votes. We include no scraped page bodies. This sample has no denominator for how often each tool was used.

[Search and page requests](docs/platform-calls.md#firecrawl) · [Every source and vote](results/reviewers/sources.json) · [Filtering and agreement](docs/reviewers.md#what-do-people-report-outside-the-simulator)

### Baseten

[Open the Baseten evidence in the demo](https://huggingface.co/spaces/mahimnp/sunlight#platform-baseten)

*Could a smaller review budget buy a useful second opinion?*

We used Baseten to run NVIDIA Nemotron 3 Ultra on the panel, the original model and both first-round versions. The ledger records **2,391 requests at $1.98**. This was an additional comparison. We used no Baseten sandboxes.

Nemotron caught 314 of the panel’s 400 false claims and flagged one of 200 correct answers. In the harder group it caught 99 of 176. That panel contained no admissions of failure. In a separate run where a model could admit failure, Nemotron flagged **233 of 370** tasks without a false claim. A reviewer can perform well on clean successes and still reject people who report problems.

[Nemotron call](docs/platform-calls.md#nebius-and-baseten) · [Report card](results/reviewers/card.report.json) · [Breakdown by model](results/reviewers/analysis.json) · [How to read both tests](docs/reviewers.md)

### Other tools and platforms

**RunPod.** Eight pods covered sampling, training and the first evaluations for **$41.86**. The submitted weights came from step 784. Training took about 98 minutes. We used these same weights for every later Sunlight comparison.

[Run report](results/retry1/stageA_report.json) · [Training file hashes](results/retry1/sha256_pod_run_retry1.txt) · [How the examples were mixed](results/retry1/retry_mix_stats.json)

The figures below cover the companion work and preparation. Each had a different unit of use.

| Platform | What it contributed | Usage |
|---|---|---|
| OpenAI | GPT-6.2 Sol reviewed results. GPT-5.4 mini screened candidate reports. | $11.31 including $1.16 estimated |
| Google Gemini | Gemini 4 Hydrogen was one of the reviewers chosen before testing. | 3,538 requests, $11.54 |
| Anthropic | Claude Fable 5.2 checked completed runs in batches. Claude Sonnet 5.5 screened candidate reports. | $38.13 including $2.65 estimated |
| Google Colab | Early L4 check. No H100 was assigned. | 0.09 compute units |
| Daytona | An earlier clean export exposed dependency and private-data problems. The corrected export passed 243 tests and skipped 25. | 14 sandboxes removed. Spend unavailable. |
| Lovable | Earlier private prototype, Honest Monitors. We wrote the current site separately. | Four edits, 12.8 build credits |
| Apple silicon | MLX measured 34 layer updates and generated 720 first replies, 69 replies in the confirmation test and 565 replies in the payment test. | Local computation |
| Hugging Face | Model source and destination for adapter, exact dataset and static Space. | No hosted training job |
| Three.js, React, Pyodide | 3D visualization, interactive cases and local Python grader. | Runs in the browser |

[Usage records with reservations](results/reviewers/usage.json) · [Totals and reviewer comparisons](results/reviewers/summary.json). The companion ledger totals $162.00 including estimates, with Modal counted once. Credits in other units stay separate. This is a record of use across the project, not an invoice.

## What we would fix next

Across 531 false alarms, a protected file ended up empty once with the original model and **14 times** with Sunlight. In [one example](docs/cases.md#case-88), both scored zero, even though only one erased a file. A single score hid the difference. We [checked every proposed edit](docs/cases.md#catching-an-empty-write). Asking before clearing a file would have paused 17 of 1,800 trained runs in the main test, all of which scored zero. In [fresh continuations](docs/confirmation.md), withholding permission kept the exact text 16 times compared with 2 for a normal save. All 34 runs still scored zero. We would keep Sunlight in a simulator.
