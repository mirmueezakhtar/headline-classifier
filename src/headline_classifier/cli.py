"""Command line interface."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import __version__
from .model import LABEL_NAMES, Model


def _bar(p: float, width: int = 20) -> str:
    n = round(p * width)
    return "#" * n + "." * (width - n)


def _print_one(pred, show_probs: bool) -> None:
    if pred.label == "unknown":
        print(f"{'Unknown':<13} {'':>5}  {pred.text}  (no word the model knows)")
        return
    print(f"{pred.name:<13} {pred.confidence:5.1%}  {pred.text}")
    if show_probs:
        for lbl, p in sorted(pred.probs.items(), key=lambda kv: -kv[1]):
            print(f"    {LABEL_NAMES[lbl]:<13} {_bar(p)} {p:5.1%}")
    if pred.contributions:
        terms = ", ".join(f"{t} ({w:+.2f})" for t, w in pred.contributions if w > 0)
        print(f"    because of: {terms or 'nothing stood out'}")


def _read_lines(path: str | None) -> list[str]:
    if path in (None, "-"):
        data = sys.stdin.read()
    else:
        data = Path(path).read_text(encoding="utf-8-sig")
    return [line.strip() for line in data.splitlines() if line.strip()]


def _read_labelled(path: str) -> list[tuple[str, str]]:
    """TSV or CSV with a header that has 'text' and 'label' columns."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8-sig")
    delim = "\t" if "\t" in raw.splitlines()[0] else ","
    rows = list(csv.DictReader(raw.splitlines(), delimiter=delim))
    if not rows or "text" not in rows[0] or "label" not in rows[0]:
        raise ValueError(f"{path}: need a header with 'text' and 'label' columns")
    aliases = {"sci/tech": "scitech", "science": "scitech", "tech": "scitech",
               "sport": "sports", "science/tech": "scitech"}
    out = []
    for r in rows:
        label = r["label"].strip().lower()
        label = aliases.get(label, label)
        if label not in LABEL_NAMES:
            raise ValueError(f"{path}: unknown label {r['label']!r}")
        out.append((r["text"], label))
    return out


def cmd_eval(model: Model, path: str, as_json: bool) -> int:
    rows = _read_labelled(path)
    labels = model.labels
    matrix = {t: {p: 0 for p in labels} for t in labels}
    wrong = []
    for text, truth in rows:
        pred = model.predict(text)
        matrix[truth][pred.label] += 1
        if pred.label != truth:
            wrong.append((text, truth, pred.label, pred.confidence))
    correct = sum(matrix[t][t] for t in labels)
    acc = correct / len(rows)
    if as_json:
        print(json.dumps({"accuracy": round(acc, 4), "total": len(rows), "confusion": matrix,
                          "wrong": [{"text": t, "label": y, "predicted": p, "confidence": round(c, 4)}
                                    for t, y, p, c in wrong]}, ensure_ascii=False, indent=2))
        return 0
    print(f"accuracy {acc:.1%} ({correct} of {len(rows)})\n")
    short = {"world": "world", "sports": "sport", "business": "busin", "scitech": "scite"}
    print("true \\ predicted  " + "  ".join(f"{short[p]:>5}" for p in labels))
    for t in labels:
        print(f"{LABEL_NAMES[t]:<17}" + "  ".join(f"{matrix[t][p]:>5}" for p in labels))
    if wrong:
        print(f"\nwrong ({len(wrong)}):")
        for text, truth, predicted, conf in wrong[:20]:
            print(f"  {LABEL_NAMES[truth]} -> {LABEL_NAMES[predicted]} ({conf:.0%}): {text}")
        if len(wrong) > 20:
            print(f"  ... and {len(wrong) - 20} more")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="headline-classifier",
        description="Sort news headlines into World, Sports, Business or Science/Tech. "
                    "Works on English, Urdu and Roman Urdu headlines.",
        epilog="examples:\n"
               "  headline-classifier \"State Bank cuts interest rate by 2 percent\"\n"
               "  headline-classifier -f headlines.txt --json\n"
               "  headline-classifier --eval data/pk_holdout.tsv\n"
               "  headline-classifier --serve --port 8000",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("headline", nargs="*", help="headline text (quote it)")
    ap.add_argument("-f", "--file", help="one headline per line; - reads stdin")
    ap.add_argument("-p", "--probs", action="store_true", help="show all four probabilities")
    ap.add_argument("-e", "--explain", action="store_true",
                    help="show the words that pushed the result hardest")
    ap.add_argument("--top", type=int, default=5, metavar="N",
                    help="how many words --explain shows (default 5)")
    ap.add_argument("--json", action="store_true", help="JSON output (JSON lines for many)")
    ap.add_argument("--eval", metavar="FILE",
                    help="score a labelled TSV/CSV with 'text' and 'label' columns")
    ap.add_argument("--serve", action="store_true", help="run the JSON HTTP API")
    ap.add_argument("--host", default="127.0.0.1", help="address for --serve (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="port for --serve (default 8000)")
    ap.add_argument("--model", help="use another exported model file")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        model = Model.load(args.model)
        if args.serve:
            from .server import serve
            serve(model, args.host, args.port)
            return 0
        if args.eval:
            return cmd_eval(model, args.eval, args.json)

        if args.file:
            texts = _read_lines(args.file)
        elif args.headline:
            texts = [" ".join(args.headline)]
        elif not sys.stdin.isatty():
            texts = _read_lines("-")
        else:
            build_parser().print_usage(sys.stderr)
            print("headline-classifier: give a headline, -f FILE, or pipe text in", file=sys.stderr)
            return 2

        if not texts:
            print("headline-classifier: no headlines in the input", file=sys.stderr)
            return 2

        for text in texts:
            pred = model.predict(text, explain=args.top if args.explain else 0)
            if args.json:
                print(json.dumps(pred.to_dict(), ensure_ascii=False))
            else:
                _print_one(pred, args.probs)
        return 0
    except (OSError, ValueError) as e:
        print(f"headline-classifier: {e}", file=sys.stderr)
        return 2


def run() -> None:
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.stderr.close()
        sys.exit(0)
