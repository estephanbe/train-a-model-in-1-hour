import json

import numpy as np
import pandas as pd
import pytest

from readability_model import LABELS
from readability_model.evaluate import main
from readability_model.models.baseline import TfidfLogReg


def _evaluate(tmp_path, *extra):
    texts = [f"{'Because long' if i % 2 else 'short'} passage number{i}" for i in range(24)]
    y = np.array([[i % 2, i % 3 == 0, i % 4 < 2] for i in range(24)], dtype=int)
    frame = pd.DataFrame({"id": range(24), "text": texts, **dict(zip(LABELS, y.T, strict=True))})
    frame.to_csv(tmp_path / "val.csv", index=False)
    TfidfLogReg().fit(texts, y).save(tmp_path / "run")
    config = {"kind": "baseline", "thresholds": [0.5] * 3}
    (tmp_path / "run" / "run_config.json").write_text(json.dumps(config))
    (tmp_path / "selection.json").write_text('{"delivered": "baseline"}')
    out = tmp_path / "out"
    args = ["--runs", tmp_path / "run", "--val", tmp_path / "val.csv", "--out", out]
    args += ["--selection", tmp_path / "selection.json", "--n-boot", 20, *extra]
    main([str(a) for a in args])
    return out


def test_any_dataset_can_be_scored_and_no_passage_is_written(tmp_path):
    out = _evaluate(tmp_path)
    written = pd.read_csv(out / "val_predictions.csv")
    assert len(written) == 24
    assert "text" not in written.columns
    for path in out.iterdir():
        assert "passage" not in path.read_text()
    assert "Shortcut check" not in (out / "val_report.md").read_text()


def test_template_check_is_reported_when_asked_for(tmp_path):
    report = (_evaluate(tmp_path, "--complex-prefix", "Because") / "val_report.md").read_text()
    assert "| baseline | simple | 12 |" in report
    assert "| baseline | complex | 12 |" in report


def test_template_prefix_that_matches_nothing_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        _evaluate(tmp_path, "--complex-prefix", "Nowhere")
    assert "--complex-prefix must match" in capsys.readouterr().err
