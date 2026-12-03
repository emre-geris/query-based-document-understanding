"""Does the question belong to this page? A measurement before any demo check is built.

The scenario: a user opens page A and asks a question that belongs to another document B. The
relevance model (`qdu.demo.relevance`) cannot see this (the question is a fine document
question); only the question and the page together can. Two similarities are measured, both
without the answering model:

- **image**: the question's multilingual CLIP text embedding (`CLIP_TEXT`, aligned with the
  CLIP ViT-B/32 image space) against the page's CLIP image vector (S6, already in the run:
  ``clip_pages.jsonl.gz``). No OCR.
- **text**: the question's multilingual MiniLM embedding against the page's OCR text, cut into
  chunks of `CHUNK_LINES` lines (best chunk). Needs the page's OCR.

Pairs: every question with its own page (should pass) and with a random other page, from any
dataset and from the same dataset (should be caught; the same-dataset case is the hard one: a
chart question on another chart). A logistic regression on both similarities is fitted on the
``train`` pairs; each signal's threshold is set on ``train`` so that `FALSE_REJECT` of the true
pairs are declined, and everything is reported on ``val``. Test is never used.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qdu.demo.relevance import MODEL as TEXT_MODEL

CLIP_TEXT = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
CHUNK_LINES = 8
MAX_CHUNKS = 40
FALSE_REJECT = 0.01
"""Share of true question-page pairs a threshold may decline (set on train)."""

Encode = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class Question:
    question: str
    doc_id: str
    dataset: str
    split: str


def read_questions(labels: Path) -> list[Question]:
    import csv

    with labels.open(encoding="utf-8") as f:
        return [
            Question(r["question"], r["doc_id"], r["dataset"], r["split"])
            for r in csv.DictReader(f)
            if r["split"] in ("train", "val")
        ]


def chunks(text: str, lines: int = CHUNK_LINES, cap: int = MAX_CHUNKS) -> list[str]:
    rows = [r.strip() for r in text.splitlines() if r.strip()]
    return [" ".join(rows[i : i + lines]) for i in range(0, len(rows), lines)][:cap]


def pairs(
    questions: Sequence[Question], seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each question: its own page, a random other page, a random other page of its dataset
    (indices into the sorted page list)."""
    pages = sorted({q.doc_id for q in questions})
    index = {d: i for i, d in enumerate(pages)}
    by_ds: dict[str, list[int]] = {}
    for d, ds in sorted({(q.doc_id, q.dataset) for q in questions}):
        by_ds.setdefault(ds, []).append(index[d])
    rng = np.random.default_rng(seed)
    own = np.array([index[q.doc_id] for q in questions])

    def other(i: int, pool: Sequence[int]) -> int:
        while True:
            j = int(pool[rng.integers(len(pool))])
            if j != i:
                return j

    any_page = np.array([other(i, range(len(pages))) for i in own])
    same = np.array(
        [
            other(i, by_ds[q.dataset] if len(by_ds[q.dataset]) > 1 else range(len(pages)))
            for i, q in zip(own, questions, strict=True)
        ]
    )
    return own, any_page, same


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.r_[np.zeros(len(pos)), np.ones(len(neg))], np.r_[pos, neg]))


def evaluate(
    questions: Sequence[Question],
    page_image: Mapping[str, np.ndarray],
    page_text: Mapping[str, str],
    clip_text: Encode,
    text: Encode,
    *,
    seed: int = 0,
) -> dict:
    """Mismatch scores (higher = less likely the question's page) and the report."""
    from sklearn.linear_model import LogisticRegression

    pages = sorted({q.doc_id for q in questions})
    own, any_page, same = pairs(questions, seed)
    qs = [q.question for q in questions]
    q_clip = clip_text(qs)
    q_text = text(qs)
    img = np.stack([page_image[d] for d in pages]).astype(np.float32)
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    page_chunks = [chunks(page_text.get(d, "")) for d in pages]
    flat = [c for cs in page_chunks for c in cs]
    flat_v = text(flat) if flat else np.zeros((0, q_text.shape[1]), dtype=np.float32)
    starts = np.cumsum([0, *[len(cs) for cs in page_chunks]])

    def sims(page_idx: np.ndarray) -> np.ndarray:
        s_img = np.einsum("ij,ij->i", q_clip, img[page_idx])
        s_txt = np.zeros(len(page_idx))
        for k, (qi, p) in enumerate(zip(range(len(qs)), page_idx, strict=True)):
            a, b = starts[p], starts[p + 1]
            if b > a:
                s_txt[k] = float((flat_v[a:b] @ q_text[qi]).max())
        return np.c_[s_img, s_txt]

    f = {"own": sims(own), "any": sims(any_page), "same": sims(same)}
    split = np.array([q.split for q in questions])
    ds = np.array([q.dataset for q in questions])
    tr, va = split == "train", split == "val"

    x = np.r_[f["own"][tr], f["any"][tr], f["same"][tr]]
    y = np.r_[np.zeros(tr.sum()), np.ones(2 * tr.sum())]
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(x, y)
    scorers = {
        "image (CLIP, no OCR)": lambda m: -m[:, 0],
        "text (OCR + MiniLM)": lambda m: -m[:, 1],
        "both": lambda m: clf.predict_proba(m)[:, 1],
    }
    report: dict = {"val_questions": int(va.sum()), "signals": {}}
    for name, score in scorers.items():
        s = {k: score(v) for k, v in f.items()}
        t = float(np.quantile(s["own"][tr], 1 - FALSE_REJECT))
        row = {
            "auc_any": _auc(s["own"][va], s["any"][va]),
            "auc_same_dataset": _auc(s["own"][va], s["same"][va]),
            "false_reject": float((s["own"][va] > t).mean()),
            "caught_any": float((s["any"][va] > t).mean()),
            "caught_same_dataset": float((s["same"][va] > t).mean()),
            "by_dataset": {},
        }
        for d in sorted(set(ds[va])):
            m = va & (ds == d)
            row["by_dataset"][d] = {
                "false_reject": float((s["own"][m] > t).mean()),
                "caught_same_dataset": float((s["same"][m] > t).mean()),
                "caught_any": float((s["any"][m] > t).mean()),
            }
        report["signals"][name] = row
    report["combined_model"] = {
        "coef": [float(c) for c in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
    }
    return report


def format_report(r: dict) -> str:
    pct = lambda v: f"{100 * v:5.1f}%"  # noqa: E731
    lines = [
        f"Val questions: {r['val_questions']}; each with its own page and with a random other "
        f"page (any dataset / same dataset). Threshold: {100 * FALSE_REJECT:.0f}% of true "
        "pairs declined on train.",
        "",
        f"{'signal':24} {'AUC any':>8} {'AUC same':>9} {'declined':>9} {'caught any':>11} "
        f"{'caught same':>12}",
    ]
    for name, s in r["signals"].items():
        lines.append(
            f"{name:24} {s['auc_any']:8.3f} {s['auc_same_dataset']:9.3f} "
            f"{pct(s['false_reject']):>9} {pct(s['caught_any']):>11} "
            f"{pct(s['caught_same_dataset']):>12}"
        )
    lines += ["", "By dataset (both signals): declined / caught any / caught same"]
    for d, v in r["signals"]["both"]["by_dataset"].items():
        lines.append(
            f"  {d:16} {pct(v['false_reject'])} / {pct(v['caught_any'])} / "
            f"{pct(v['caught_same_dataset'])}"
        )
    return "\n".join(lines)


def run(labels: Path, run_dir: Path, out: Path, clip_text: Encode, text: Encode) -> dict:
    from qdu.router import load_ocr
    from qdu.router.embed import load_page_embeddings

    questions = read_questions(labels)
    image = {d: p.vector for d, p in load_page_embeddings(run_dir / "clip_pages.jsonl.gz").items()}
    ocr = {d: o.text for d, o in load_ocr(run_dir / "ocr.jsonl.gz").items()}
    questions = [q for q in questions if q.doc_id in image]
    print(
        f"{len(questions)} train + val questions on {len({q.doc_id for q in questions})} pages; "
        "embedding questions and page text on the CPU (a few minutes)...",
        flush=True,
    )
    report = evaluate(questions, image, ocr, clip_text, text)
    report["models"] = {"clip_text": CLIP_TEXT, "text": TEXT_MODEL}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def batch_encoder(model: str) -> Encode:
    from qdu.demo.relevance import sentence_encoder

    one = sentence_encoder(model)

    def encode(texts: Sequence[str]) -> np.ndarray:
        out = [one(texts[i : i + 256]) for i in range(0, len(texts), 256)]
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)

    return encode
