from pathlib import Path

import numpy as np
import pytest
from test_demo_relevance import bag_of_words

from qdu.demo.match import Question, chunks, evaluate, format_report, pairs, run

RUN = Path(__file__).parents[1] / "results" / "full-qwen3.5-4b"


def test_chunks_group_lines():
    text = "\n".join(f"line {i}" for i in range(20))
    assert chunks(text, lines=8) == [
        " ".join(f"line {i}" for i in range(0, 8)),
        " ".join(f"line {i}" for i in range(8, 16)),
        " ".join(f"line {i}" for i in range(16, 20)),
    ]
    assert chunks("") == []


def qs():
    out = []
    for ds in ("chartqa", "docvqa"):
        for p in range(4):
            for k in range(3):
                split = "train" if p < 3 else "val"
                out.append(Question(f"{ds} {p} topic{p} q{k}", f"{ds}/{p}", ds, split))
    return out


def test_pairs_pick_other_pages_and_same_dataset():
    questions = qs()
    own, any_page, same = pairs(questions, seed=1)
    pages = sorted({q.doc_id for q in questions})
    assert (own != any_page).all() and (own != same).all()
    for q, j in zip(questions, same, strict=True):
        assert pages[j].split("/")[0] == q.dataset


def test_evaluate_separates_matching_text():
    questions = qs()
    pages = sorted({q.doc_id for q in questions})
    image = {d: np.ones(512, dtype=np.float32) for d in pages}
    text = {d: f"{d.split('/')[0]} {d.split('/')[1]} topic{d.split('/')[1]}" for d in pages}
    r = evaluate(questions, image, text, bag_of_words, bag_of_words)
    assert r["signals"]["text (OCR + MiniLM)"]["auc_any"] > 0.9
    assert "AUC" in format_report(r)


@pytest.mark.skipif(not (RUN / "clip_pages.jsonl.gz").exists(), reason="run files not here")
def test_runs_on_the_real_files(tmp_path):
    r = run(RUN / "labels.csv", RUN, tmp_path / "m.json", bag_of_words, bag_of_words)
    assert r["val_questions"] == 2558 and (tmp_path / "m.json").exists()
    print(format_report(r))
