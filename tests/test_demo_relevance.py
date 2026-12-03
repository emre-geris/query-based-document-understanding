import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_router_live import SIZE, FakeLayout, FakeOcr, trained  # noqa: F401 (fixture)

from qdu.demo import DemoService, NotAQuestion, SharedOcr, demo_fake_model
from qdu.demo.guard import _words
from qdu.demo.relevance import (
    MAX_FALSE_REJECT,
    RelevanceGuard,
    RelevanceModel,
    format_report,
    label_questions,
    train,
)
from qdu.demo.relevance_data import OFF_TOPIC_EVAL, OFF_TOPIC_TRAIN, PAGE_TR_EVAL, PAGE_TR_TRAIN
from qdu.router import EXTRACTORS
from qdu.router.live import LiveRouter

LABELS = Path(__file__).parents[1] / "results" / "full-qwen3.5-4b" / "labels.csv"
DIM = 512


def bag_of_words(texts):
    """A stand-in for the sentence model: hashed words, L2-normalised (no download)."""
    x = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in _words(t):
            x[i, zlib.crc32(w.encode()) % DIM] += 1.0
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def test_example_lists_are_separate_and_clean():
    for a, b in ((OFF_TOPIC_TRAIN, OFF_TOPIC_EVAL), (PAGE_TR_TRAIN, PAGE_TR_EVAL)):
        assert not {s.casefold() for s in a} & {s.casefold() for s in b}
    assert not set(OFF_TOPIC_TRAIN) & set(PAGE_TR_TRAIN)
    assert len(set(OFF_TOPIC_TRAIN)) == len(OFF_TOPIC_TRAIN)


@pytest.mark.skipif(not LABELS.exists(), reason="label table not in this checkout")
def test_training_sets_the_threshold_on_val_and_reports_held_out_lists(tmp_path):
    split = label_questions(LABELS)
    assert split["train"] and split["val"] and "test" not in split
    model = train(LABELS, bag_of_words, page_sample=1500)
    r = model.report
    assert model.threshold >= 0.5
    assert r["val_questions"] == len(split["val"])
    assert r["val_false_rejects"] <= MAX_FALSE_REJECT * len(split["val"]) + 1
    assert r["off_topic_eval"] == len(OFF_TOPIC_EVAL)
    assert r["tr_page_eval"] == len(PAGE_TR_EVAL)
    assert "Val questions" in format_report(r)
    path = tmp_path / "guard" / "relevance.json"
    model.save(path)
    again = RelevanceModel.load(path)
    x = bag_of_words(["neredensin", "What is the total?"])
    assert np.allclose(again.p_off(x), model.p_off(x), atol=1e-6)
    assert again.threshold == pytest.approx(model.threshold)


class StubGuard:
    def __init__(self, off=("neredensin",)):
        self.off, self.calls = set(off), []

    def is_off_topic(self, question):
        self.calls.append(question)
        return question in self.off, 0.9 if question in self.off else 0.1, 0.02


def service(trained, guard):  # noqa: F811
    router, _, ocr, layout, _, _ = trained
    shared = SharedOcr(FakeOcr(ocr))
    extractors = {k: EXTRACTORS[k]() for k in ("s1", "s2", "s3")}
    live = LiveRouter(router, extractors, shared, FakeLayout(layout))
    return DemoService(live, demo_fake_model(), shared, guard), shared


IMAGE = Image.new("RGB", SIZE, "white")


def test_off_topic_question_is_declined_before_anything_runs(trained):  # noqa: F811
    guard = StubGuard()
    s, shared = service(trained, guard)
    with pytest.raises(NotAQuestion, match="sayfayla ilgili"):
        s.ask("neredensin", IMAGE, "page-1", compare=True)
    assert shared.engine.calls == [] and s._asked == {}


def test_page_question_passes_and_records_the_check(trained):  # noqa: F811
    guard = StubGuard()
    s, _ = service(trained, guard)
    a = s.ask("What is the total?", IMAGE, trained[1][0].doc_id)
    assert a.p_off == pytest.approx(0.1) and a.guard_s == pytest.approx(0.02)
    assert a.total_c_s == pytest.approx(
        a.ocr_s + a.layout_s + a.page_signal_s + a.router_s + a.model_s
    )  # the check is not added to the router's cost


def test_dataset_questions_skip_the_model(trained):  # noqa: F811
    guard = StubGuard(off=("Who should you call for pickup?",))
    s, _ = service(trained, guard)
    a = s.ask(
        "Who should you call for pickup?",
        IMAGE,
        trained[1][0].doc_id,
        answers=["John"],
        dataset="docvqa",
    )
    assert guard.calls == [] and a.p_off is None


def test_word_rules_still_come_first(trained):  # noqa: F811
    guard = StubGuard()
    s, _ = service(trained, guard)
    with pytest.raises(NotAQuestion, match="soru değil"):
        s.ask("merhaba", IMAGE, "page-1")
    assert guard.calls == []


def test_guard_loads_lazily_with_a_given_encoder(tmp_path):
    w = np.zeros(DIM)
    w[zlib.crc32(b"neredensin") % DIM] = 10.0
    model = RelevanceModel("fake", w, -2.0, 0.5)
    g = RelevanceGuard(model, bag_of_words)
    off, p, secs = g.is_off_topic("neredensin")
    assert off and p > 0.5 and secs >= 0
    assert not g.is_off_topic("What is the total?")[0]
