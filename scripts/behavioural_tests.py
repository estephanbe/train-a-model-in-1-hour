"""Behavioural tests: does each label respond to the right cause?

Builds controlled minimal pairs from the two *training* templates and measures how each
predicted probability moves when exactly one factor changes (CheckList-style directional
tests, Ribeiro et al. 2020):

* lexical    - swap one plain word in the word list for a technical term
* abstract   - swap both concrete topic nouns for abstract ones
* syntactic  - keep every slot word, move them from the simple to the complex template

Ideal behaviour: only the targeted label rises; the other two stay flat. Each edit is run
twice, with words seen in train and with words that never occur in train, which tests
generalisation to unseen vocabulary.

No labels are read and val.csv is never touched. The sentence templates and the words seen in
train belong to the dataset, which is not in this repository, so they are read from a local JSON
file (``--patterns``) with these keys:

* ``simple``, ``complex``: templates with ``{x}``, ``{y}`` and ``{words}`` slots
* ``plain``, ``concrete``, ``technical``, ``abstract``: words that occur in train

The unseen words are listed here and checked to be absent from train.

Usage:
    uv run python scripts/behavioural_tests.py --runs checkpoints/baseline [checkpoints/encoder]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from readability_model import LABELS
from readability_model.data import load_split
from readability_model.predict import load_model
from readability_model.splits import tokenize

# Never occur in train.csv (asserted below).
UNSEEN = {
    "technical": ["photosynthesis", "isotope", "jurisprudence", "algorithm", "neurotransmitter"],
    "abstract": ["morality", "ambiguity", "consciousness", "virtue", "democracy"],
}


def make_pairs(
    patterns: dict[str, Any], vocab: dict[str, list[str]], n: int, seed: int
) -> dict[str, list[tuple[str, str]]]:
    """Minimal pairs ``(base, edited)`` per edit type, with random slot fillers."""
    simple_t, complex_t = patterns["simple"], patterns["complex"]
    rng = np.random.default_rng(seed)
    pairs: dict[str, list[tuple[str, str]]] = {"lexical": [], "abstract": [], "syntactic": []}
    for _ in range(n):
        x, y = rng.choice(patterns["concrete"], 2)
        words = list(rng.choice(patterns["plain"], 5))
        template = simple_t if rng.random() < 0.5 else complex_t
        base = template.format(x=x, y=y, words=", ".join(words))
        tech = [*words[:-1], rng.choice(vocab["technical"])]
        pairs["lexical"].append((base, template.format(x=x, y=y, words=", ".join(tech))))
        ax, ay = rng.choice(vocab["abstract"], 2)
        pairs["abstract"].append((base, template.format(x=ax, y=ay, words=", ".join(words))))
        simple = simple_t.format(x=x, y=y, words=", ".join(words))
        pairs["syntactic"].append((simple, complex_t.format(x=x, y=y, words=", ".join(words))))
    return pairs


def main() -> None:
    """Run every edit through every model and write a delta table."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--patterns", type=Path, default=Path("data/patterns.json"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", type=Path, default=Path("results/behavioural_tests.json"))
    args = p.parse_args()

    patterns = json.loads(args.patterns.read_text())
    seen = {k: patterns[k] for k in ("technical", "abstract")}

    train_vocab = set().union(*(tokenize(t) for t in load_split("data/train.csv").texts))
    leaked = {w for ws in UNSEEN.values() for w in ws} & train_vocab
    assert not leaked, f"'unseen' words occur in train: {leaked}"

    results: dict[str, dict] = {}
    for run in args.runs:
        model, config = load_model(run)
        name = config["kind"]
        results[name] = {}
        for vocab_name, vocab in (("seen", seen), ("unseen", UNSEEN)):
            for edit, pairs in make_pairs(patterns, vocab, args.n, seed=0).items():
                if edit == "syntactic" and vocab_name == "unseen":
                    continue  # No new words involved; identical to the seen case.
                base = model.predict_proba([b for b, _ in pairs])
                edited = model.predict_proba([e for _, e in pairs])
                delta = (edited - base).mean(axis=0)
                key = f"{edit} ({vocab_name} words)" if edit != "syntactic" else edit
                results[name][key] = dict(zip(LABELS, delta.round(3).tolist(), strict=True))

    args.out.write_text(json.dumps(results, indent=2))
    for name, rows in results.items():
        print(f"\n{name}: mean change in probability (edited - base), n={args.n} pairs")
        print("| edit | " + " | ".join(LABELS) + " |")
        print("|---|" + "---|" * len(LABELS))
        for key, d in rows.items():
            print(f"| {key} | " + " | ".join(f"{d[k]:+.2f}" for k in LABELS) + " |")


if __name__ == "__main__":
    main()
