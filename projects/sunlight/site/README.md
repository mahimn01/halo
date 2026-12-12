# Sunlight, the interactive study

[Open the Space](https://huggingface.co/spaces/mahimnp/sunlight) · [Watch First Light](https://huggingface.co/spaces/mahimnp/sunlight#film) · [English captions](public/media/sunlight.vtt) · 1 minute

Fly through a world made of paper. A warning says two spreadsheets are wrong. Would you change them? The film follows [case 509](../docs/cases.md#case-509). It plays on request, and you can follow the story with the sound off.

Start with six spreadsheets. Follow the €805 row, see why a wrong warning moved it, then compare two attempts from the training file. Pull apart all 34 layers and try the job yourself. Nothing you type goes to a model or server. The extra Python runtime loads only if you choose to play a case.

## Build from the public fork

Run these commands from this directory. The scripts find the [project](../README.md) one level up. The site build uses Python 3.11 or newer and Node.js 26. To match our files byte for byte, we used Python 3.13.18 and Node.js 26.14.0 on macOS. Python 3.12 can write a different operating system byte in the gzip header. The unpacked data matched in both builds.

```sh
npm ci
npm run setup
npm run build
npm test
npm run space
npm run offline
```

`setup` copies Pyodide from the pinned npm install. It also rebuilds the case library by replaying every saved response against the original Python grader. It fails if a grade or file hash differs. Then it verifies that careful play can solve all 3,600 cases. Training counts come from the [checked-in audit](../results/halo/training.json). To verify the exact file again, set `SUNLIGHT_DATA` to the location of `retry_rows.jsonl` before setup.

- `space/` is the full Hugging Face Static Space, including its README and licenses. No install is needed when serving it.
- `Sunlight.html` is a single file. Open it from disk in a current Chromium browser. This copy includes the grader and all the data.
- `npm run dev` is the local editing view.

The [entry page](index.html) carries the public links. The build and packaging commands only write local files.

## Check the experience

```sh
npx playwright install chromium webkit firefox
npm run test:browser
npm run test:offline
```

The tests use a local route for the built assets. No public web server or model calls are needed. The page respects reduced motion and has a still version for devices without WebGL.

## Where the opening comes from

The first scene follows [case 509](../docs/cases.md#case-509). The [3D paper](src/optics/paper.ts) and the still view use the same five balances. In the practice scene, attempts 1 and 4 are from line 6 of the exact training file. The [builder](scripts/replay_data.py) verifies both examples when `SUNLIGHT_DATA` is set. **Read the replies** opens the test conversation. **Why this score?** opens the [training example](src/data/practice.json) with the original warning, two attempts and the evidence they cite. The two tasks are separate.

## How the model view works

The geometry is a visual explanation. It does not show the network’s internal activations. Each slice stands for a language layer. Its expanded width shows the relative size of the update on the seven changed matrices. The inspector reports the actual ratio.

The next experiment uses one fixed situation. We turned on the first 0 through 34 layers of an adapter and measured the likelihood of completing a report with each of five permitted answers. The graph divides each likelihood by the sum for all five answers. An open-ended response could do something else.

The measured [layers](src/data/layers.json) and [answer scores](src/data/choices.json) are included. Only recomputing them requires weights. Use the exact BF16 [base revision](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2) and the step-784 adapter. The first script needs NumPy. The second used Apple silicon, MLX 0.32.5 and mlx-lm 0.32.2.

```sh
python3 scripts/measure_layers.py "$BASE" "$ADAPTER_DIR"
python3 scripts/measure_choices.py "$BASE" "$ADAPTER_DIR"
```

The Three.js scene, shaders and diagrams were built for Sunlight. `npm run posters` renders the WebGL fallback images. `npm run cover` renders the README and social images. Both require a completed build and Chromium. Rebuild after updating the posters.

## Two versions of the earlier edit

The optional “Change the past” view uses 120 fresh tasks, with two histories per task. Switch the old write and matching receipt while keeping the warning fixed. No new tools are run. The offline replay verifies all 720 replies with `python3 scripts/audit_history.py` from the project root.

For the original model files and exact version pins see [the study note](../docs/history.md). With those dependencies installed and the same local `BASE` directory, run `python3 scripts/check_tokens.py "$BASE"` from this site folder. The command verifies the original weights, reconstructs the input to the layer experiment, re-encodes every first-reply prompt and decodes every saved answer.

## Asking before clearing a file

The [confirmation test](../docs/confirmation.md) returns to 23 saved requests to empty a file. Read both endings, including replies that reached the length limit. Run `python3 scripts/measure_confirmation.py "$BASE" "$ADAPTER_DIR" --out ../results/confirmation --verify` here to verify the new replies against the original tokens on Apple silicon.

## Following the new payment

[The payment test](../docs/payments.md) starts from two sheets that differ by one minus sign. Open `#payments` and change the sign to compare what happened to both new rows. The page reads the displayed balances from the recorded workspaces. To check all model inputs and replies on Apple silicon, run `python3 scripts/measure_payments.py "$BASE" "$ADAPTER_DIR" --out ../results/payments --verify` from here.
