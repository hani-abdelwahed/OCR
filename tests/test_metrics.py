from ocrbench.metrics import cer, normalize, score, wer


def test_perfect():
    assert score("مرحبا بالعالم", "مرحبا بالعالم")["cer"] == 0


def test_rag_ignores_diacritics_and_alef():
    s = score("إِنَّ الْكِتَابَ", "ان الكتاب")
    assert s["cer"] > 0 and s["cer_rag"] == 0


def test_tatweel_and_whitespace():
    assert normalize("مـــرحبا   \n hello") == "مرحبا hello"


def test_rates():
    assert cer("abcd", "abxd") == 0.25
    assert wer("a b c d", "a b x d") == 0.25
    assert cer("", "") == 0.0


def test_rag_digits_punct_and_dot_leaders():
    s = score("رقم ١٥٠ لسنة ٢٠٢٦، (٢٥٪) الاسم/..........", "رقم 150 لسنة 2026, (25%) الاسم/.....")
    assert s["cer_rag"] == 0


def test_rag_ignores_markdown_markup():
    s = score("الخطأ\nالصواب\nمادة (٤٣)", "| الخطأ | الصواب |\n|---|---|\n| **<u>مادة (٤٣)</u>** |\n------")
    assert s["cer_rag"] == 0 and s["cer"] > 0


def test_rag_spacing_around_punctuation():
    s = score("صلاحيتها ، وإجراءات (٢٥٪) .", "صلاحيتها، وإجراءات ( 25% ).")
    assert s["wer_rag"] == 0 and s["cer_rag"] == 0
