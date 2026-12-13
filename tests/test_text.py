from headline_classifier.text import is_urdu_script, normalize, tokens


def test_entities_and_source_tags_removed():
    assert tokens("Oil &lt;b&gt;rises&lt;/b&gt; (Reuters)") == ["oil", "rises"]
    assert "reuters" not in tokens("Stocks fall (Reuters) Reuters - stocks fell")[:2]


def test_arabic_and_urdu_letter_variants_fold_together():
    # Arabic yeh and kaf typed instead of the Urdu letters
    assert normalize("پاكستان") == normalize("پاکستان")
    assert normalize("علي") == normalize("علی")


def test_harakat_removed():
    assert normalize("اَمن") == normalize("امن")


def test_urdu_script_detection():
    assert is_urdu_script("پاکستان زندہ باد")
    assert not is_urdu_script("Pakistan zindabad")
    assert not is_urdu_script("123 !!")


def test_single_letters_dropped():
    assert tokens("a b cd e") == ["cd"]
