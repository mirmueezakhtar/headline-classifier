"""Train the headline model and export it as plain JSON.

The exported model is read by src/headline_classifier/model.py, which needs
only the standard library. scikit-learn and numpy are needed here only.

Data:
  data/ag_news/train.csv, test.csv   AG News (Zhang, Zhao and LeCun 2015).
                                     Download with: python train/train.py --download
  data/pk_headlines.tsv            hand-written Pakistani headlines in English, Urdu and Roman Urdu
  data/pk_holdout.tsv              hand-written, never used for training

Usage:
  python train/train.py --download
  python train/train.py                 # train, evaluate, write the model
  python train/train.py --check         # compare a fresh model with the committed one
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# newer scipy warns about an lbfgs option scikit-learn still passes
warnings.filterwarnings("ignore", message="Unknown solver options")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from headline_classifier.text import TOKEN_RE, normalize  # noqa: E402

AG_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{}.csv"
AG_DIR = ROOT / "data" / "ag_news"
MODEL_PATH = ROOT / "src" / "headline_classifier" / "models" / "headlines.json.gz"

LABELS = ["world", "sports", "business", "scitech"]
AG_LABELS = {"1": "world", "2": "sports", "3": "business", "4": "scitech"}

MAX_FEATURES = 30000
URDU_WEIGHT = 25.0  # the hand-written set is tiny next to 120k AG News rows
C = 4.0
DECIMALS = 3


def download() -> None:
    AG_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        dest = AG_DIR / f"{name}.csv"
        if dest.exists():
            print(f"have {dest.relative_to(ROOT)}")
            continue
        print(f"downloading {name}.csv ...")
        urllib.request.urlretrieve(AG_URL.format(name), dest)


def load_ag(name: str) -> tuple[list[str], list[str]]:
    path = AG_DIR / f"{name}.csv"
    if not path.exists():
        sys.exit(f"missing {path.relative_to(ROOT)}, run: python train/train.py --download")
    texts, labels = [], []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            # headline only: the classifier is meant for titles, not article bodies
            texts.append(row[1])
            labels.append(AG_LABELS[row[0]])
    return texts, labels


def load_tsv(path: Path) -> tuple[list[str], list[str], list[str]]:
    texts, labels, scripts = [], [], []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            texts.append(row["text"])
            labels.append(row["label"])
            scripts.append(row["script"])
    return texts, labels, scripts


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(normalize(text))
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def train():
    ag_x, ag_y = load_ag("train")
    ur_x, ur_y, _ = load_tsv(ROOT / "data" / "pk_headlines.tsv")

    # Vocabulary: the most frequent AG News terms plus every term of the Urdu
    # set. Without the second part a 30k cap would drop all Urdu words.
    ag_vec = TfidfVectorizer(analyzer=tokenize, max_features=MAX_FEATURES, min_df=2)
    ag_vec.fit(ag_x)
    vocab = set(ag_vec.vocabulary_)
    for t in ur_x:
        vocab.update(tokenize(t))
    vocab = sorted(vocab)

    vec = TfidfVectorizer(analyzer=tokenize, vocabulary=vocab, sublinear_tf=True)
    x_all = ag_x + ur_x
    y_all = ag_y + ur_y
    weights = np.array([1.0] * len(ag_x) + [URDU_WEIGHT] * len(ur_x))
    X = vec.fit_transform(x_all)
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(X, y_all, sample_weight=weights)
    return vec, clf


def export(vec, clf) -> dict:
    order = [list(clf.classes_).index(lbl) for lbl in LABELS]
    coef = clf.coef_[order]
    terms = vec.get_feature_names_out()
    features = {}
    for j, term in enumerate(terms):
        w = [round(float(coef[i, j]), DECIMALS) for i in range(len(LABELS))]
        if not any(w):
            continue
        features[str(term)] = [round(float(vec.idf_[j]), DECIMALS)] + w
    return {
        "format": 1,
        "labels": LABELS,
        "intercept": [round(float(clf.intercept_[i]), DECIMALS) for i in order],
        "sublinear_tf": True,
        "ngram": 2,
        "features": features,
    }


def evaluate(predict, name: str, texts: list[str], labels: list[str]) -> float:
    preds = [predict(t) for t in texts]
    acc = sum(p == y for p, y in zip(preds, labels)) / len(labels)
    print(f"\n{name}: accuracy {acc:.3f} on {len(labels)} headlines")
    print(classification_report(labels, preds, labels=LABELS, digits=3, zero_division=0))
    print("confusion (rows = true):", LABELS)
    print(confusion_matrix(labels, preds, labels=LABELS))
    return acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="retrain and compare predictions with the committed model")
    args = ap.parse_args()

    if args.download:
        download()
        return 0

    vec, clf = train()
    model = export(vec, clf)

    from headline_classifier.model import Model

    fresh = Model(model)
    te_x, te_y = load_ag("test")
    ho_x, ho_y, ho_s = load_tsv(ROOT / "data" / "pk_holdout.tsv")

    if args.check:
        committed = Model.load(MODEL_PATH)
        sample = te_x[:2000] + ho_x
        flips = sum(committed.predict(t).label != fresh.predict(t).label for t in sample)
        print(f"{flips} of {len(sample)} predictions differ from the committed model")
        return 1 if flips > len(sample) // 50 else 0

    evaluate(lambda t: fresh.predict(t).label, "AG News test", te_x, te_y)
    evaluate(lambda t: fresh.predict(t).label, "Pakistani holdout (en + ur + ru)", ho_x, ho_y)
    for script in ("en", "ur", "ru"):
        xs = [x for x, s in zip(ho_x, ho_s) if s == script]
        ys = [y for y, s in zip(ho_y, ho_s) if s == script]
        acc = sum(fresh.predict(x).label == y for x, y in zip(xs, ys)) / len(ys)
        print(f"  {script}: {acc:.3f} ({len(ys)})")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.GzipFile(MODEL_PATH, "wb", mtime=0) as f:
        f.write(raw)
    kb = MODEL_PATH.stat().st_size / 1024
    print(f"\nwrote {MODEL_PATH.relative_to(ROOT)} ({len(model['features'])} features, {kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
