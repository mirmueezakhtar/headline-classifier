import json

from headline_classifier.cli import main


def test_single_headline(capsys):
    assert main(["UN", "calls", "for", "ceasefire"]) == 0
    assert capsys.readouterr().out.startswith("World")


def test_probs_and_explain(capsys):
    assert main(["-p", "-e", "--top", "2", "Oil prices jump after OPEC cuts output"]) == 0
    out = capsys.readouterr().out
    assert "Science/Tech" in out  # all four rows printed
    assert "because of: " in out and out.count("(+") == 2


def test_file_and_json_lines(tmp_path, capsys):
    f = tmp_path / "h.txt"
    f.write_text("Apple unveils new iPhone\n\nPakistan beat India by 5 wickets\n", encoding="utf-8")
    assert main(["-f", str(f), "--json"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [d["label"] for d in lines] == ["scitech", "sports"]


def test_eval(tmp_path, capsys):
    f = tmp_path / "e.csv"
    f.write_text("text,label\nOil prices fall,Business\nMessi scores twice,sport\n", encoding="utf-8")
    assert main(["--eval", str(f)]) == 0
    assert "accuracy 100.0% (2 of 2)" in capsys.readouterr().out


def test_eval_json_and_bad_label(tmp_path, capsys):
    f = tmp_path / "e.tsv"
    f.write_text("text\tlabel\nOil prices fall\tbusiness\n", encoding="utf-8")
    assert main(["--eval", str(f), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["accuracy"] == 1.0
    f.write_text("text\tlabel\nOil prices fall\tweather\n", encoding="utf-8")
    assert main(["--eval", str(f)]) == 2


def test_missing_file_and_empty_input(tmp_path, capsys):
    assert main(["-f", str(tmp_path / "nope.txt")]) == 2
    empty = tmp_path / "empty.txt"
    empty.write_text("\n\n")
    assert main(["-f", str(empty)]) == 2
    assert "no headlines" in capsys.readouterr().err
