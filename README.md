# Training a model in 1 hour

A readability classifier for English text, trained and validated within the hour. Given a passage,
it returns three scores between 0 and 1: `lexical_load`, `syntactic_complexity` and
`conceptual_abstraction`.

It is a demonstration, not a production model.

- **Within the hour:** work started at 13:33 on 29 October 2026, and the TF-IDF + logistic
  regression model had its validation result at 14:10.
- **After the hour,** until 15:12: a DeBERTa-v3 encoder, behavioural tests and the PDF report.
- **About this copy:** it is a clean copy of the original repository, published without the original
  history, because that history held a dataset that isn't ours to publish. The times above come from
  the original commits, and you can't check them here.
- **Data:** 480 training and 120 validation passages, in English, synthetic and short. The dataset
  was supplied, with its labels, and **is not included here** ([what that means](#running-it)).

## Results on the validation set (one run, after the freeze)

| Model | lexical | syntactic | abstraction | **macro F1** |
|---|---|---|---|---|
| TF-IDF + LogReg (the final model) | 0.684 [0.56, 0.79] | 0.842 [0.74, 0.92] | 0.889 [0.81, 0.95] | **0.805** [0.75, 0.86] |
| Always "present" (floor) | 0.545 [0.45, 0.63] | 0.500 [0.40, 0.59] | 0.528 [0.43, 0.61] | 0.524 [0.47, 0.58] |

- Brackets are 95% bootstrap CIs.
- Train CV macro F1 is 0.828, and 0.741 on held-out vocabulary, i.e. passages with at
  least one topic or list word never seen in training (design choice 1).
- Full metrics: [`results/val_report.md`](results/val_report.md).
- **Encoder (exploratory):** DeBERTa-v3-base was trained after the freeze and never run on the
  validation set, so it has no validation score. On held-out vocabulary its train CV macro F1 is
  0.772 ([docs/encoder.md](docs/encoder.md)).

## Limits

- **Syntactic complexity is learned from the template.** The passages follow two sentence
  templates. F1 within the simple one (8 positives) is 0.00, and within the complex one 0.94. The
  template also leaks into lexical load.
- **Synthetic, noisy labels** cap the reachable F1, and say little about real text.
- **Small validation set:** with 120 rows, gaps under about 0.05 F1 are noise.
- **English only.** Nothing here was trained or tested on Arabic; that is
  [future work](docs/next-steps.md).

## Behavioural tests: what did each model actually learn?

F1 cannot show *why* a model is right. [`scripts/behavioural_tests.py`](scripts/behavioural_tests.py)
changes **one factor** in 200 minimal pairs built from the training templates. It uses words seen in
train and words that **never occur in train**, which is checked. The table shows the mean change in
the targeted label's probability. The validation set is not touched.

| Edit (one factor) | Target | Baseline | Encoder |
|---|---|---|---|
| Add a technical term, seen in train | lexical | +0.39 | +0.69 |
| Add a technical term, **unseen** (*isotope*, *jurisprudence*) | lexical | +0.10 | **+0.65** |
| Abstract topics, seen in train | abstraction | +0.64 | +0.76 |
| Abstract topics, **unseen** (*morality*, *virtue*) | abstraction | +0.22 | **+0.74** |
| Same words, complex template | syntactic | +0.89 | +0.89 |

- **Both models respond to the right factor.** Off-target shifts are at most 0.04, with one
  exception (see the last point).
- **Only the encoder generalises to new words.** This is the held-out-vocabulary result, seen
  one passage at a time.
- **A shared shortcut:** the complex template alone raises `lexical_load` (+0.10 baseline, +0.17
  encoder).

Full results: [`results/behavioural_tests.json`](results/behavioural_tests.json).

## Running it

```bash
uv sync           # Python ≥ 3.12; core deps only
uv run pytest     # unit tests; they need no dataset
```

The dataset isn't ours to publish, so **the numbers above can't be reproduced from this repository
alone**. The committed results are the record of the original runs. Each run's `train_sha256` or
`val_sha256` identifies the exact file it used. `git_sha` is blank (`null`): it
named a commit in the original history.

To train on your own data, add `data/train.csv` and `data/val.csv` with the columns `id`, `text` and
the three labels (0 or 1). A very small vocabulary can leave a held-out-word fold with no training
rows, and training then stops with an error. Git ignores that folder. Your scores will differ, and these commands
overwrite the committed results.

```bash
uv run readability-train --model baseline               # → checkpoints/baseline + results/baseline
uv run readability-evaluate --runs checkpoints/baseline # → results/val_report.md
```

- Scoring from Python: `readability_model.predict.predict_proba(texts, "checkpoints/baseline")`.
- Encoder: run `uv sync --extra neural`, then `uv run readability-train --model encoder`.
- The per-template check in `val_report.md` is optional. If your data has two sentence templates,
  add `--complex-prefix "<opening words of the complex one>"` to `readability-evaluate`.
- Behavioural tests also need `data/patterns.json`, described at the top of the script.
- Removed with the dataset: the training-data analysis script, its output, the held-out word lists
  and the row-by-row predictions, because they reproduced the data or listed its rows.

## Design choices

1. **Test on unseen vocabulary, not only unseen rows.** Each label depends on a few slot words
   or on the template. Random folds share all of those words. `splits.heldout_vocab_folds` holds
   out groups of words instead, and the baseline drops from 0.83 to 0.74. That gap is the case for
   a pretrained encoder: `microsoft/deberta-v3-base` (MIT). It finished after the freeze, so the
   baseline stays the final model.
2. **The validation set is scored once, after the freeze.** It was re-run once at 14:44, only to check
   that the same metrics came out; nothing was changed. Before the freeze, only its row count and label totals were
   seen. C and the thresholds are chosen on train out-of-fold
   predictions; a threshold leaves 0.5 only if that gains more than 0.01 F1. The choice is frozen
   in [`results/selection.json`](results/selection.json) before `readability-evaluate` runs. Every validation F1 in the table comes with a CI.
3. **Independent, undistorted probabilities.** The labels are uncorrelated (|phi| < 0.05), so
   each gets its own logistic output (BCE for the encoder). There is no reweighting or label
   smoothing, and Brier and AUC are reported next to F1.

## How I worked

Rules for the coding agents are in [AGENTS.md](AGENTS.md). Parallel agents did the research and
reviewed the plan before any code was written. I finished the baseline first, then trained the
encoder on a personal RTX 5090. More in [docs/how-i-worked.md](docs/how-i-worked.md).
Illustrated PDF report: [docs/report.pdf](docs/report.pdf)
(rebuild with `uv run --group report python scripts/make_report.py`; needs Chrome).
