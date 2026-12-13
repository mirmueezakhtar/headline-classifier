# headline-classifier

[![tests](https://github.com/mirmueezakhtar/headline-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/mirmueezakhtar/headline-classifier/actions/workflows/tests.yml)

Sorts a news headline into **World**, **Sports**, **Business** or **Science/Tech**. It works on English headlines and also on Urdu (اردو) and Roman Urdu ones, like "Petrol ki qeemat mein 12 rupay ka izafa".

It is a TF-IDF + logistic regression model trained on the AG News dataset plus a small set of Pakistani headlines I wrote by hand. The trained model ships inside the package as a 455 KB gzipped JSON file, and running it needs only the Python standard library. scikit-learn is only needed if you want to retrain.

## Install

```bash
pip install git+https://github.com/mirmueezakhtar/headline-classifier
```

Python 3.10 or newer, no dependencies.

## Usage

```
$ headline-classifier "SBP keeps policy rate unchanged at 13 percent"
Business      91.9%  SBP keeps policy rate unchanged at 13 percent
```

All four probabilities:

```
$ headline-classifier -p "Pakistan beat India by 5 wickets"
Sports        87.1%  Pakistan beat India by 5 wickets
    Sports        #################... 87.1%
    World         ##.................. 10.5%
    Science/Tech  ....................  1.2%
    Business      ....................  1.2%
```

Which words decided it (`-e`, and `--top N` for more or fewer):

```
$ headline-classifier -e "Shaheen Afridi ki tabah kun bowling, Australia 150 par dher"
Sports        96.3%  Shaheen Afridi ki tabah kun bowling, Australia 150 par dher
    because of: shaheen (+0.92), bowling (+0.77), afridi (+0.75), australia (+0.35), shaheen afridi (+0.33)
```

Urdu script:

```
$ headline-classifier "پی ٹی اے نے ایکس پر پابندی ختم کر دی"
Science/Tech  63.9%  پی ٹی اے نے ایکس پر پابندی ختم کر دی
```

Many headlines from a file (one per line) or a pipe, with JSON lines output:

```
$ headline-classifier -f headlines.txt --json
{"text": "Gold price rises Rs2,000 per tola", "label": "business", "confidence": 0.9644, "probs": {"world": 0.0086, "sports": 0.0112, "business": 0.9644, "scitech": 0.0158}, "known_terms": 10}
```

If a headline has no word the model has seen, it prints `Unknown` instead of guessing.

### Checking it on your own labelled headlines

`--eval` takes a TSV or CSV with `text` and `label` columns (labels: world, sports, business, scitech; "Sci/Tech" and "sport" work too) and prints accuracy, a confusion table and the wrong ones:

```
$ headline-classifier --eval data/pk_holdout.tsv
accuracy 91.7% (33 of 36)

true \ predicted  world  sport  busin  scite
World                9      0      0      0
Sports               0      8      0      1
Business             0      0      9      0
Science/Tech         0      0      2      7

wrong (3):
  Sports -> Science/Tech (41%): فخر زمان کی تیز رفتار نصف سنچری
  Science/Tech -> Business (93%): نئے اسمارٹ فون کی فروخت میں ریکارڈ اضافہ
  Science/Tech -> Business (41%): Starlink ko Pakistan mein license mil gaya
```

### HTTP API

`--serve` starts a small JSON API on the standard library's `http.server` (default `127.0.0.1:8000`, change with `--host` and `--port`):

```
$ headline-classifier --serve --port 8765
serving on http://127.0.0.1:8765  (POST /classify, GET /classify?q=, GET /health)

$ curl "localhost:8765/classify?q=PSL+final+tickets+sold+out"
{"text": "PSL final tickets sold out", "label": "sports", "confidence": 0.9413, "probs": {"world": 0.0086, "sports": 0.9413, "business": 0.0245, "scitech": 0.0256}, "known_terms": 5}

$ curl -X POST localhost:8765/classify -d '{"texts": ["Rupee falls to record low", "NASA delays Artemis launch"]}'
{"results": [{"text": "Rupee falls to record low", "label": "business", "confidence": 0.7763, ...}, {"text": "NASA delays Artemis launch", "label": "scitech", "confidence": 0.9987, ...}]}
```

`POST /classify` takes `{"text": "..."}` or `{"texts": [...]}` (up to 1000), plus `"explain": N` for top words. `GET /health` returns the version and labels. Bad input gets a 400 with an `error` message. There is no authentication, so keep it on localhost or behind your own proxy.

### From Python

```python
from headline_classifier import Model

model = Model.load()
p = model.predict("Oil prices jump after OPEC cuts output", explain=3)
p.label        # 'business'
p.confidence   # 0.999...
p.contributions  # [('opec', 2.00), ('oil', 1.98), ('prices', 1.15)]
```

## How good is it

| Test set | Headlines | Accuracy |
|---|---|---|
| AG News test split (English, mostly 2004 wire news) | 7,600 | 86.5% |
| My Pakistani holdout, all | 36 | 91.7% |
| of which English | 12 | 12/12 |
| of which Urdu script | 12 | 10/12 |
| of which Roman Urdu | 12 | 11/12 |

The AG News number is for **headlines only**. Most published AG News results use the title plus the article description and get 91-95%, so they aren't directly comparable. Business and Science/Tech get mixed up most (a phone launch is both).

The 36-headline holdout is far too small to give a precise figure: one more mistake moves it by about 3 points. It is there to catch regressions, and the tests fail if it drops below 80%.

Classifying all 7,600 AG News test headlines takes about 0.13 s on my machine, and loading the model 0.04 s.

## Why the extra hand-written data

The first version was trained on AG News only, and "Pakistan beat India by 5 wickets" came out as **World** (68.7%). AG News is mostly American and European wire news, so country names push hard towards World and cricket words barely exist in it. It also has no Urdu at all.

So `data/pk_headlines.tsv` has 181 headlines I wrote (60 English, 61 Urdu, 60 Roman Urdu, spread about evenly over the four topics) about the things Pakistani news is actually full of: SBP rates, petrol prices, PSL, PTA, IMF tranches. Each counts 25 times in training so the small set isn't drowned by 120,000 AG News rows. `data/pk_holdout.tsv` is written separately and never trained on.

## Compared to other options

- **A multilingual transformer** (for example XLM-R fine-tuned on news) would do better on Urdu and on unusual wording, since it understands words it never saw in training. It also needs PyTorch, a few hundred MB of weights and a GPU or patience. This tool is a 455 KB file and a few hundred lines of Python, so it fits in a small script, a cron job or a cheap server.
- **Asking an LLM** is more flexible (you can change the topics in the prompt) but costs money or a big local model per call, and the answer can change between runs. This gives the same answer every time and explains itself word by word.

## Limitations

- Only four fixed topics. No Entertainment, Health, Crime, Weather or Politics-as-its-own-class. Domestic politics usually lands in World because that's where AG News put it.
- Roman Urdu has no fixed spelling. "qeemat", "qimat" and "keemat" are three different words to this model, and it only knows the spellings in the training set.
- The Urdu part rests on 121 hand-written headlines (61 Urdu, 60 Roman Urdu). Urdu words it hasn't seen contribute nothing, which is why short Urdu headlines often get low confidence.
- AG News is from 2004. Newer names (TikTok, ChatGPT, Starlink) are only known if they are in my hand-written set.
- It reads headlines, not articles. Longer text works but wasn't tested.

## Retraining

```bash
pip install -e ".[train]"
python train/train.py --download   # AG News CSVs into data/ag_news/ (about 30 MB, not committed)
python train/train.py              # train, print the evaluation, write the model
python train/train.py --check      # retrain and compare with the committed model
```

Settings are at the top of `train/train.py`: 30,000 most frequent AG News words and word pairs plus every term in the hand-written set, sublinear TF-IDF, logistic regression with C=4. Weights are rounded to 3 decimals and terms with all-zero weights are dropped. The exported vectorizer is reimplemented in `model.py`, and `--check` (also run in CI) confirms the retrained model gives the same labels as the committed one.

## Project layout

```
src/headline_classifier/
  text.py        normalisation: HTML entities, "(Reuters)" tags, Arabic vs Urdu letter forms, harakat
  model.py       loads the JSON model, TF-IDF + softmax in plain Python, explanations
  cli.py         command line
  server.py      JSON HTTP API (http.server)
  models/headlines.json.gz
train/train.py   training and export (scikit-learn)
data/            hand-written Pakistani headlines and holdout
tests/
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

40 tests: text normalisation (Arabic kaf and yeh folded into the Urdu letters, harakat removed, wire tags stripped), obvious headlines in all three scripts, probabilities, the l2-normalised vector, explanations, unknown input, model loading from a path, the CLI modes, the HTTP API (good and bad requests, Urdu round trip), and the holdout accuracy floor. CI runs them on Linux and Windows with Python 3.10 and 3.13, plus the retrain check.

## Things I want to add

- Spelling variants for Roman Urdu (map qimat/keemat/qeemat to one form)
- More topics, starting with Entertainment and Health, which needs a different dataset
- A bigger Urdu set from real headlines with their sources
- A small web page that runs the same JSON model in the browser

## Data and license

Code: MIT. AG News was collected by Gulli and released for research by Zhang, Zhao and LeCun (2015, "Character-level Convolutional Networks for Text Classification"). It isn't included in this repo; the training script downloads it. The shipped model is derived from it.
