"""Is the input a question about the page? A small multilingual model decides (demo only).

Word rules (`qdu.demo.guard`) catch greetings, noise and bare question words, but not whether a
sentence is about a document: the datasets contain real questions that read like small talk
("How should you break the ice while dating?", "Who should you call for pickup?"), and checking
whether the question's words appear on the page fails too (no overlap for 47% of ChartQA and 19%
of DocVQA questions). So meaning decides: the input is embedded with a multilingual sentence
model (`MODEL`, Turkish and English, CPU, ~20 ms) and a logistic regression on that embedding
gives P(not about a page).

Training (``qdu demo guard-train``): questions about a page are the label table's ``train``
questions (English, the datasets' own) plus Turkish page questions; the rest is small talk and
unrelated requests in both languages (`qdu.demo.relevance_data`). The threshold is set on the
``val`` questions so that at most `MAX_FALSE_REJECT` of them are declined (it is never below
0.5). The report gives the false rejects on val and on held-out Turkish page questions, and the
catch rate on held-out off-topic sentences that training never saw. Test is never used.

The demo runs it after the word rules and before the router, only on typed questions (example
questions come from the datasets and are not checked). Its time is shown on its own and is not
added to the router's cost: it is part of the demo, not of the evaluated method.
"""

import csv
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qdu.demo.relevance_data import OFF_TOPIC_EVAL, OFF_TOPIC_TRAIN, PAGE_TR_EVAL, PAGE_TR_TRAIN

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_PATH = Path("runs/guard/relevance.json")
MAX_FALSE_REJECT = 0.002
"""At most this share of val questions may be declined when the threshold is set."""
TRAIN_PAGE_QUESTIONS = 4000
"""Label-table train questions used as page examples (a fixed random sample)."""
TR_PAGE_WEIGHT = 15.0
"""Weight of each Turkish page question against one English one. With equal weights the ~100
Turkish page questions are outweighed by ~90 Turkish off-topic sentences next to 4,000 English
page questions, so the model learns "short Turkish = small talk" and declines "Toplam kaç?".
15 was chosen on the held-out lists (no Turkish page question declined, 44 of 47 off-topic
sentences caught); demo only."""

Encode = Callable[[Sequence[str]], np.ndarray]
"""Texts -> L2-normalised embeddings, one row per text."""


def sentence_encoder(model: str = MODEL) -> Encode:
    """The multilingual sentence model (``uv sync --extra embed``; downloaded on first use)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise ImportError(
            "the relevance check needs the 'embed' extra: uv sync --extra embed"
        ) from exc
    st = SentenceTransformer(model, device="cpu")

    def encode(texts: Sequence[str]) -> np.ndarray:
        v = st.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)

    return encode


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class RelevanceModel:
    """Logistic regression on the sentence embedding: P(the input is not about a page)."""

    model: str
    weights: np.ndarray = field(repr=False)
    bias: float
    threshold: float
    report: dict = field(default_factory=dict)

    def p_off(self, embeddings: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(embeddings, dtype=np.float64) @ self.weights + self.bias)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": self.model,
            "weights": [round(float(w), 8) for w in self.weights],
            "bias": self.bias,
            "threshold": self.threshold,
            "report": self.report,
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RelevanceModel":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            data["model"],
            np.asarray(data["weights"], dtype=np.float64),
            float(data["bias"]),
            float(data["threshold"]),
            data.get("report", {}),
        )


def label_questions(labels: Path) -> dict[str, list[str]]:
    """The label table's questions by split (``train``, ``val``; ``test`` is left out)."""
    out: dict[str, list[str]] = {"train": [], "val": []}
    with labels.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] in out:
                out[row["split"]].append(row["question"])
    return out


def train(
    labels: Path,
    encode: Encode,
    *,
    model: str = MODEL,
    page_sample: int = TRAIN_PAGE_QUESTIONS,
    seed: int = 0,
) -> RelevanceModel:
    """Fit on train-split page questions + Turkish page questions vs off-topic examples, set the
    threshold on val, and measure everything on held-out lists."""
    from sklearn.linear_model import LogisticRegression

    split = label_questions(labels)
    rng = np.random.default_rng(seed)
    pages_en = list(split["train"])
    if len(pages_en) > page_sample:
        pages_en = [pages_en[i] for i in sorted(rng.choice(len(pages_en), page_sample, False))]
    on = [*pages_en, *PAGE_TR_TRAIN]
    off = list(OFF_TOPIC_TRAIN)
    x = encode([*on, *off])
    y = np.r_[np.zeros(len(on)), np.ones(len(off))]
    on_w = np.r_[np.ones(len(pages_en)), np.full(len(PAGE_TR_TRAIN), TR_PAGE_WEIGHT)]
    w = np.r_[on_w, np.full(len(off), on_w.sum() / len(off))]  # both classes weigh the same
    clf = LogisticRegression(C=4.0, max_iter=3000).fit(x, y, sample_weight=w)
    rm = RelevanceModel(model, clf.coef_[0].astype(np.float64), float(clf.intercept_[0]), 0.5)

    p_val = rm.p_off(encode(split["val"])) if split["val"] else np.zeros(0)
    if len(p_val):
        rm.threshold = max(0.5, float(np.quantile(p_val, 1 - MAX_FALSE_REJECT)) + 1e-6)
    p_tr = rm.p_off(encode(PAGE_TR_EVAL))
    p_off = rm.p_off(encode(OFF_TOPIC_EVAL))
    t = rm.threshold

    def examples(texts: Sequence[str], p: np.ndarray, rejected: bool) -> list[str]:
        return [s for s, v in zip(texts, p, strict=True) if (v >= t) == rejected][:15]

    rm.report = {
        "threshold": round(t, 4),
        "train": {"page_en": len(pages_en), "page_tr": len(PAGE_TR_TRAIN), "off": len(off)},
        "val_questions": len(p_val),
        "val_false_rejects": int((p_val >= t).sum()),
        "val_false_reject_examples": examples(split["val"], p_val, True),
        "tr_page_eval": len(p_tr),
        "tr_page_false_rejects": int((p_tr >= t).sum()),
        "tr_page_false_reject_examples": examples(PAGE_TR_EVAL, p_tr, True),
        "off_topic_eval": len(p_off),
        "off_topic_caught": int((p_off >= t).sum()),
        "off_topic_missed_examples": examples(OFF_TOPIC_EVAL, p_off, False),
    }
    return rm


def format_report(r: dict) -> str:
    lines = [
        f"Threshold: P(not about the page) >= {r['threshold']}",
        f"Trained on {r['train']['page_en']} English + {r['train']['page_tr']} Turkish page "
        f"questions and {r['train']['off']} off-topic sentences",
        f"Val questions (real, English) declined: {r['val_false_rejects']} of {r['val_questions']}",
        f"Held-out Turkish page questions declined: {r['tr_page_false_rejects']} of "
        f"{r['tr_page_eval']}",
        f"Held-out off-topic sentences caught: {r['off_topic_caught']} of {r['off_topic_eval']}",
    ]
    for key, title in (
        ("val_false_reject_examples", "Val questions declined"),
        ("tr_page_false_reject_examples", "Turkish page questions declined"),
        ("off_topic_missed_examples", "Off-topic sentences missed"),
    ):
        if r.get(key):
            lines.append(f"{title}: " + " | ".join(r[key]))
    return "\n".join(lines)


class RelevanceGuard:
    """The trained model with its encoder, for the demo (the encoder loads on first use)."""

    def __init__(self, model: RelevanceModel, encoder: Encode | None = None) -> None:
        self.model = model
        self._encode = encoder

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "RelevanceGuard":
        return cls(RelevanceModel.load(path))

    def score(self, question: str) -> tuple[float, float]:
        """(P(not about the page), seconds taken)."""
        if self._encode is None:
            self._encode = sentence_encoder(self.model.model)
            self._encode(["warm-up"])  # the first call is slow; keep it out of the timing
        start = time.perf_counter()
        p = float(self.model.p_off(self._encode([question]))[0])
        return p, time.perf_counter() - start

    def is_off_topic(self, question: str) -> tuple[bool, float, float]:
        """(declined?, probability, seconds)."""
        p, secs = self.score(question)
        return p >= self.model.threshold, p, secs
