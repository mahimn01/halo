# Sunlight coding sessions

[Download the session logs](trajectories.tar.gz)

The model said it fixed a file. Did it even try to write? File 10 shows how we checked.

We could safely export parts of five Claude Code and Codex sessions. The original workspaces also contained private account details, other projects and personal correspondence. Only the Sunlight portions we could separate safely are here.

| File | What was in progress |
| --- | --- |
| `01-strategy.jsonl` | Checking the first experiment and looking for weak comparisons |
| `02-evaluation.jsonl` | Reviewing how the simulator scores an answer |
| `03-reproduction.jsonl` | Checking what someone else would need to repeat the run |
| `04-site-review.jsonl` | Reviewing the demo and how it presents the evidence |
| `05-training-check.jsonl` | Checking the training rows and rehearsing a run on an H100 |
| `06-interface.jsonl` | Building the interactive demo |
| `07-walkthrough.jsonl` | Introducing the problem before showing the scores |
| `08-film.jsonl` | Building and rendering the film |
| `09-report.jsonl` | Writing the technical report and keeping the short entry separate |
| `10-repair-audit.jsonl` | Checking claims of a repair against recorded write attempts |

## How to read a log

Each line is one JSON record with a UTC timestamp. A `user` record holds a request. An `assistant` record holds a visible reply. The same `call` number pairs a tool request with its `result` in that file. Files 02 through 04 share the opening request. File 10 starts partway through a session.

The export keeps 3,107 records in order within each file. Of those, 1,920 retain all or part of their text. These include 11 prompts, 142 replies, 1,175 tool calls and 592 results. Some results were already shortened by the original tool.

We replaced 1,187 record bodies with `[redacted]`. Short markers such as `[home]`, `[id]` and `[digest]` cover sensitive or ambiguous strings inside other records. The remaining text keeps its original wording. We left out private exchanges, account setup, unrelated work and non-text attachments.

The logs describe the work as it happened. They include early drafts and checks that changed during development. The submission manifest records the final results.

Apache License 2.0
