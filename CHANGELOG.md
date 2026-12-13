# Changelog

## 1.0.0 (2026-12-13)

First release.

- Four topics: World, Sports, Business, Science/Tech
- TF-IDF (words and word pairs) + logistic regression, trained on AG News headlines plus 181 hand-written Pakistani headlines in English, Urdu and Roman Urdu
- Model exported to 455 KB gzipped JSON, prediction with the standard library only
- Urdu normalisation: Arabic letter forms folded into Urdu ones, harakat removed
- CLI: single headline, file or stdin, `--probs`, `--explain`, `--json`, `--eval` on labelled TSV/CSV
- JSON HTTP API with `--serve` (GET and POST /classify, /health), standard library only
- `Unknown` when no word in the headline is known
- 40 tests, CI on Linux and Windows, retrain check in CI
