import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "behavioural_tests.py"
PATTERNS = {
    "simple": "{x} and {y}: {words}.",
    "complex": "Because of {x}, and despite {y}, we list {words}.",
    "plain": ["red", "blue"],
    "concrete": ["table", "chair"],
}
VOCAB = {"technical": ["entropic"], "abstract": ["honour"]}


def _script():
    spec = importlib.util.spec_from_file_location("behavioural_tests", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_edit_changes_one_factor():
    pairs = _script().make_pairs(PATTERNS, VOCAB, n=20, seed=0)
    assert {k: len(v) for k, v in pairs.items()} == {"lexical": 20, "abstract": 20, "syntactic": 20}
    for base, edited in pairs["lexical"]:
        assert "entropic" not in base
        assert edited.count("entropic") == 1
    for base, edited in pairs["abstract"]:
        assert "honour" not in base
        assert edited.count("honour") == 2
    for base, edited in pairs["syntactic"]:
        assert not base.startswith("Because")
        assert edited.startswith("Because")
        assert base.rsplit(": ")[1] == edited.rsplit("we list ")[1]
