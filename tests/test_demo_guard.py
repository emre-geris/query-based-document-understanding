import csv
from pathlib import Path

import pytest
from PIL import Image
from test_router_live import SIZE, FakeLayout, FakeOcr, trained  # noqa: F401 (fixture)

from qdu.demo import DemoService, NotAQuestion, SharedOcr, check_question, demo_fake_model
from qdu.demo.guard import INCOMPLETE, reject_reason
from qdu.router import EXTRACTORS
from qdu.router.live import LiveRouter

LABELS = Path(__file__).parents[1] / "results" / "full-qwen3.5-4b" / "labels.csv"

NOT_QUESTIONS = [
    "merhaba", "Merhaba!", "MERHABA", "selam", "Selam, nasılsın?", "slm naber", "sa",
    "hello", "Hi there", "hey", "good morning", "how are you", "günaydın", "iyi akşamlar",
    "teşekkürler", "Teşekkür ederim", "thanks!", "ok", "tamam", "evet", "test", "deneme",
    "asdf", "asdasd", "aaaa", "hahaha", "???", "...", "  !!  ", "a", "?",
]  # fmt: skip

QUESTIONS = [
    "What is the date of the letter?", "Total?", "Date", "Faturanın toplamı kaç?",
    "What is the title of the page?", "Who is the sender?", "Is this a chart?",
    "How many food item is shown in the bar graph?", "2019 revenue", "What is GDP?",
    "Merhaba, faturanın tarihi ne?", "Hello, what is the total amount?",
    "Kaç kişi?", "Ne zaman imzalandı?", "Hangi yıl?", "How many countries?", "What is this?",
    "Kaç tane ülke var?", "Tabloda kaç şey var?", "How many people are there?",
]  # fmt: skip

INCOMPLETE_QUESTIONS = [
    "Kaç", "kaç?", "Kaç tane?", "ne", "Nedir?", "ne zaman", "nerede", "kim", "hangisi",
    "nasıl?", "ne kadar", "neden?", "What?", "how many", "how much?", "what is", "Which is",
    "who", "where?", "Merhaba, kaç?", "hello, what is", "kaç tane şeyden var",
    "Kaç tane var?", "bir şey var mı", "hangi şey", "How many things are there?",
    "what is there", "is there something",
]  # fmt: skip


@pytest.mark.parametrize("text", NOT_QUESTIONS)
def test_greetings_and_noise_are_not_questions(text):
    assert reject_reason(text) is not None
    with pytest.raises(NotAQuestion):
        check_question(text)


@pytest.mark.parametrize("text", INCOMPLETE_QUESTIONS)
def test_question_words_alone_ask_for_the_rest(text):
    assert reject_reason(text) == INCOMPLETE
    with pytest.raises(NotAQuestion, match="eksik"):
        check_question(text)


def test_greetings_keep_their_own_message():
    for text in ("merhaba", "how are you", "teşekkürler"):
        with pytest.raises(NotAQuestion, match="soru değil"):
            check_question(text)


@pytest.mark.parametrize("text", QUESTIONS)
def test_real_questions_pass(text):
    assert reject_reason(text) is None
    check_question(text)


@pytest.mark.skipif(not LABELS.exists(), reason="label table not in this checkout")
def test_no_question_of_the_label_table_is_rejected():
    with LABELS.open(encoding="utf-8") as f:
        questions = [row["question"] for row in csv.DictReader(f)]
    assert len(questions) == 12_305
    assert [q for q in questions if reject_reason(q) is not None] == []


def test_service_declines_before_anything_runs(trained):  # noqa: F811
    router, _, ocr, layout, _, _ = trained
    shared = SharedOcr(FakeOcr(ocr))
    extractors = {k: EXTRACTORS[k]() for k in ("s1", "s2", "s3")}
    layout_engine = FakeLayout(layout)
    service = DemoService(
        LiveRouter(router, extractors, shared, layout_engine), demo_fake_model(), shared
    )
    with pytest.raises(NotAQuestion, match="soru değil"):
        service.ask("merhaba", Image.new("RGB", SIZE, "white"), "page-1", compare=True)
    assert shared.engine.calls == []  # no OCR, so nothing is charged
    assert service._asked == {}  # the page's question count (scenario B) is unchanged
