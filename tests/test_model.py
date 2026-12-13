import gzip
import json
import math

import pytest

from headline_classifier.model import Model


@pytest.fixture(scope="module")
def model():
    return Model.load()


@pytest.mark.parametrize("text,label", [
    ("State Bank cuts interest rate by 2 percent", "business"),
    ("Oil prices jump after OPEC cuts output", "business"),
    ("Babar Azam scores century as Pakistan beat England", "sports"),
    ("UN calls for ceasefire in Sudan", "world"),
    ("Apple unveils new iPhone with satellite messaging", "scitech"),
    ("Petrol ki qeemat mein 12 rupay ka izafa", "business"),
    ("Hockey team Asia Cup ke final mein pohanch gayi", "sports"),
    ("اقوام متحدہ کا ہنگامی اجلاس", "world"),
])
def test_obvious_headlines(model, text, label):
    assert model.predict(text).label == label


def test_probabilities_sum_to_one(model):
    p = model.predict("Google releases new AI model")
    assert math.isclose(sum(p.probs.values()), 1.0, abs_tol=1e-9)
    assert set(p.probs) == {"world", "sports", "business", "scitech"}


def test_unknown_when_no_known_words(model):
    p = model.predict("qwz xkcd")
    assert p.label == "unknown"
    assert p.known_terms == 0
    assert p.confidence == 0.0


def test_empty_text(model):
    assert model.predict("").label == "unknown"


def test_explain_returns_top_terms(model):
    p = model.predict("Oil prices jump after OPEC cuts output", explain=3)
    assert len(p.contributions) == 3
    assert p.contributions[0][0] in {"opec", "oil"}
    weights = [w for _, w in p.contributions]
    assert weights == sorted(weights, reverse=True)


def test_vector_is_l2_normalised(model):
    v = model.vector("Stocks rally as inflation eases")
    assert math.isclose(math.sqrt(sum(x * x for x in v.values())), 1.0, rel_tol=1e-9)


def test_bigrams_are_used(model):
    v = model.vector("interest rate cut")
    assert "interest rate" in v


def test_case_and_entity_insensitive(model):
    a = model.predict("OIL PRICES JUMP")
    b = model.predict("oil prices jump")
    assert a.probs == b.probs


def test_load_from_path_and_plain_json(tmp_path):
    tiny = {"format": 1, "labels": ["world", "sports", "business", "scitech"],
            "intercept": [0, 0, 0, 0], "features": {"cricket": [1.0, 0, 2.0, 0, 0]}}
    plain = tmp_path / "m.json"
    plain.write_text(json.dumps(tiny))
    gz = tmp_path / "m.json.gz"
    gz.write_bytes(gzip.compress(json.dumps(tiny).encode()))
    for path in (plain, gz):
        assert Model.load(path).predict("cricket news").label == "sports"


def test_rejects_unknown_format():
    with pytest.raises(ValueError):
        Model({"format": 9})


def test_holdout_accuracy_does_not_regress(model):
    import csv
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "data" / "pk_holdout.tsv"
    rows = list(csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"))
    correct = sum(model.predict(r["text"]).label == r["label"] for r in rows)
    assert correct / len(rows) >= 0.8
