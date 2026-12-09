"""Answer one question about an uploaded page: route it, run the chosen path, add up the cost.

Costs follow the evaluation's scenarios (`qdu.router.evaluate.Policy.cost`):

- **C** (each question pays): model time of every path run + the page's OCR time if a path or
  the router needed OCR + layout time if the router used layout + the router's own time.
- **B** (page work shared): as C, but OCR, layout and page-level signal time are divided by
  the number of questions asked so far about the page.
- **A**: tokens of the paths run.

OCR runs at most once per page (`SharedOcr`): the router and the text/hybrid paths read the
same result, as in the labelled run, so its time is counted once. With ``compare=True`` all
three paths answer (for showing what routing saves); the chosen path is still the router's.

With gold ``answers`` (an example page, `qdu.demo.examples`) every answer is scored by the
dataset's primary metric. With ``recorded`` outputs (the labelled run's answers for an example)
a path takes the recorded answer, model time and tokens instead of calling the model.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from qdu.demo.grounding import general_answer, off_page, page_answers, question_on_page
from qdu.demo.guard import OFF_TOPIC, NotAQuestion, check_question
from qdu.evaluation.primary import primary_metric, primary_score
from qdu.models.base import LanguageModel
from qdu.ocr.base import OcrEngine, OcrResult
from qdu.pipelines import PipelineInput, PipelineOutput, build_pipeline
from qdu.router.live import LiveDecision, LiveRouter

if TYPE_CHECKING:
    from PIL.Image import Image

    from qdu.demo.relevance import RelevanceGuard

PATHS = ("text", "vision", "hybrid", "vision-low")
USES_OCR = {"text": True, "vision": False, "hybrid": True, "vision-low": False}
MODES = ("auto", *PATHS)
"""``auto``: the router chooses; a path name forces that path (the router is not run)."""


class SharedOcr:
    """An OCR engine that reads each page once and hands the same result to every caller."""

    def __init__(self, engine: OcrEngine) -> None:
        self.engine = engine
        self.name = engine.name
        self._pages: dict[str, OcrResult] = {}

    def extract(self, image: "Image", key: str) -> OcrResult:
        if key not in self._pages:
            self._pages[key] = self.engine.extract(image, key)
        return self._pages[key]

    def peek(self, key: str) -> OcrResult | None:
        """The page's OCR if it was read already, without running it."""
        return self._pages.get(key)

    def forget(self, key: str) -> None:
        self._pages.pop(key, None)


@dataclass(frozen=True)
class PathRun:
    """One path's answer and what it cost on its own (as if always that path, scenario C)."""

    path: str
    output: PipelineOutput
    model_s: float
    ocr_s: float
    tokens_in: int
    tokens_out: int
    recorded: bool = False
    """True when the answer comes from the labelled run, not a live model call."""
    answered: bool = True
    """False in router-only mode: no model was available, so only the path was chosen."""
    score: float | None = None
    """Primary-metric score against the gold answers, when they are known."""

    @property
    def answer(self) -> str:
        return self.output.answer

    @property
    def cost_c_s(self) -> float:
        return self.model_s + self.ocr_s


@dataclass(frozen=True)
class DemoAnswer:
    question: str
    page_id: str
    mode: str
    path: str
    """The path whose answer is shown: the router's choice, or the forced one."""
    run: PathRun
    decision: LiveDecision | None
    """None when a path was forced (the router did not run)."""
    compare: dict[str, PathRun] = field(default_factory=dict)
    """Every path's run, when comparing (includes ``run``)."""
    questions_on_page: int = 1
    """Questions asked about this page so far, this one included (scenario B's divisor)."""
    ocr_s: float = 0.0
    """The page's OCR time if this question needed OCR (router or path), else 0."""
    layout_s: float = 0.0
    page_signal_s: float = 0.0
    router_s: float = 0.0
    """The router's own per-question time: signals and decision (0 when forced)."""
    gold: tuple[str, ...] = ()
    """Gold answers (example pages only)."""
    metric: str | None = None
    """The dataset's primary metric used for ``score`` (anls, relaxed_accuracy or f1)."""
    ocr_text: str | None = None
    """The page's OCR text, when this question needed it."""
    guard_s: float = 0.0
    """The relevance check's time (demo only; not part of any total)."""
    p_off: float | None = None
    """The relevance model's P(not about the page), when it ran."""
    off_page: bool | None = None
    """For a typed question: True when neither the answer nor the question's words are in the
    page's OCR text (`qdu.demo.grounding`); the answer is shown with a warning. None when not
    checked (example questions, no answer)."""
    page_check_s: float = 0.0
    """The live model checks' time (`qdu.demo.grounding`; demo only, not part of any total)."""

    @property
    def score(self) -> float | None:
        return self.run.score

    @property
    def model_s(self) -> float:
        return self.run.model_s

    @property
    def total_c_s(self) -> float:
        """Scenario C: this question pays the page's OCR and layout in full."""
        return self.ocr_s + self.layout_s + self.page_signal_s + self.router_s + self.model_s

    @property
    def total_b_s(self) -> float:
        """Scenario B: page-level work shared by the page's questions so far."""
        shared = (self.ocr_s + self.layout_s + self.page_signal_s) / self.questions_on_page
        return shared + self.router_s + self.model_s

    @property
    def tokens(self) -> tuple[int, int]:
        return self.run.tokens_in, self.run.tokens_out


def _unanswered(path: str) -> PathRun:
    """No model in this demo (it runs on a GPU): the path was chosen, not run."""
    out = PipelineOutput(path, "", "", "none", 0, 0, 0.0)  # type: ignore[arg-type]
    return PathRun(path, out, 0.0, 0.0, 0, 0, answered=False)


def _run(
    pipeline,
    path: str,
    question: str,
    image: "Image",
    page_id: str,
    recorded: PipelineOutput | None = None,
    score=None,
) -> PathRun:
    out = recorded or pipeline.run(PipelineInput(question, image, page_id))
    return PathRun(
        path,
        out,
        out.model_latency_s,
        (out.ocr_latency_s or 0.0) if USES_OCR[path] else 0.0,
        out.input_tokens or 0,
        out.output_tokens or 0,
        recorded=recorded is not None,
        score=score(out.answer) if score else None,
    )


class DemoService:
    """Router + the paths on one model, with OCR shared between them. ``model=None`` is
    router-only: questions without a recorded answer get the router's choice and its own
    cost, no answer (the model needs a GPU)."""

    def __init__(
        self,
        router: LiveRouter,
        model: LanguageModel | None,
        ocr: SharedOcr,
        relevance: "RelevanceGuard | None" = None,
    ) -> None:
        if router.ocr_engine is not ocr:
            raise ValueError("give the router the same SharedOcr, so a page is read only once")
        self.router = router
        self.ocr = ocr
        self.model = model
        self.pipelines = (
            {p: build_pipeline(p, text_model=model, vision_model=model, ocr=ocr) for p in PATHS}
            if model is not None
            else {}
        )
        self._asked: dict[str, int] = {}
        self._page_text: dict[str, str] = {}
        """OCR text read only for the off-page check, kept apart from the router's OCR cache so
        a later question still pays OCR if its route needs it."""
        self.relevance = relevance
        """Optional `qdu.demo.relevance` model; declines questions not about the page."""
        # vision-low only with a router that can choose it (one with the detail head)
        self.paths = PATHS if getattr(router.router, "detail", None) is not None else PATHS[:3]

    def ask(
        self,
        question: str,
        image: "Image",
        page_id: str,
        mode: str = "auto",
        compare: bool = False,
        *,
        answers: Sequence[str] = (),
        dataset: str | None = None,
        recorded: Mapping[str, PipelineOutput] | None = None,
    ) -> DemoAnswer:
        """``answers`` and ``dataset`` score the answers; ``recorded`` (path -> the labelled
        run's output) replaces the model call for the paths it has.

        A greeting or other input that is not a question (`qdu.demo.guard`) raises
        `NotAQuestion` before anything runs: no OCR, layout, router or model call is made. With
        a relevance model, a typed question (no gold ``answers``) must also be about the page."""
        check_question(question)
        p_off, guard_s = None, 0.0
        if self.relevance is not None and not answers:
            off, p_off, guard_s = self.relevance.is_off_topic(question)
            if off:
                raise NotAQuestion(OFF_TOPIC)
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(MODES)}")
        n = self._asked[page_id] = self._asked.get(page_id, 0) + 1
        decision = self.router.decide(question, image, page_id) if mode == "auto" else None
        path = decision.path if decision else mode
        metric = primary_metric(dataset or "") if answers else None
        score = (lambda a: primary_score(dataset or "", a, answers)) if answers else None
        recorded = recorded or {}
        if not self.pipelines:  # router-only: compare only what was recorded
            to_run = tuple(p for p in self.paths if p in recorded) if compare else (path,)
            to_run = to_run if path in to_run else (*to_run, path)
        else:
            to_run = self.paths if compare else (path,)
        if recorded and any(USES_OCR[p] for p in to_run):
            self.ocr.extract(image, page_id)  # recorded paths skip the pipeline, not the page
        runs = {
            p: _run(self.pipelines.get(p), p, question, image, page_id, recorded.get(p), score)
            if p in self.pipelines or p in recorded
            else _unanswered(p)
            for p in to_run
        }
        needs_ocr = USES_OCR[path] or (decision is not None and decision.stage == 2)
        page_ocr = self.ocr.peek(page_id)
        shown = runs[path]
        grounded = None
        if not answers and shown.answered and shown.answer.strip():
            grounded = off_page(question, shown.answer, self._text_for_check(image, page_id))
        general, check_s = None, 0.0
        if (
            grounded is not None
            and self.model is not None
            and not shown.recorded
            and (grounded or not question_on_page(question, self._text_for_check(image, page_id)))
        ):
            answers_it, general, check_s = self._general_check(question, image)
            if not answers_it and general is not None:  # not on the page, general knowledge
                self._asked[page_id] -= 1
                raise NotAQuestion(OFF_TOPIC)
            if answers_it:  # the model, looking at the page, says it answers the question
                grounded = False
        return DemoAnswer(
            question=question,
            page_id=page_id,
            mode=mode,
            path=path,
            run=runs[path],
            decision=decision,
            compare={p: r for p, r in runs.items() if r.answered} if compare else {},
            questions_on_page=n,
            ocr_s=page_ocr.latency_s if needs_ocr and page_ocr else 0.0,
            layout_s=decision.layout_s if decision else 0.0,
            page_signal_s=decision.page_signal_s if decision else 0.0,
            router_s=(decision.signal_s + decision.decide_s) if decision else 0.0,
            gold=tuple(answers),
            metric=metric,
            ocr_text=page_ocr.text if needs_ocr and page_ocr else None,
            guard_s=guard_s,
            p_off=p_off,
            off_page=grounded,
            page_check_s=check_s,
        )

    def _general_check(self, question: str, image: "Image") -> tuple[bool, str | None, float]:
        """(does the page answer the question?, general-knowledge answer or None, seconds): the
        two model calls run side by side."""
        from concurrent.futures import ThreadPoolExecutor

        start = time.perf_counter()
        with ThreadPoolExecutor(2) as pool:
            on_page = pool.submit(page_answers, self.model, question, image)
            known = pool.submit(general_answer, self.model, question)
            answers_it, general = on_page.result()[0], known.result()[0]
        return answers_it, general, time.perf_counter() - start

    def _text_for_check(self, image: "Image", page_id: str) -> str:
        """The page's OCR text for the off-page check: the router's if it read the page, else
        read once here (demo only; not charged to any cost)."""
        seen = self.ocr.peek(page_id)
        if seen is not None:
            return seen.text
        if page_id not in self._page_text:
            self._page_text[page_id] = self.ocr.engine.extract(image, page_id).text
        return self._page_text[page_id]

    def forget(self, page_id: str) -> None:
        """Drop everything cached about a page (OCR, layout, question count)."""
        self.ocr.forget(page_id)
        self.router.forget(page_id)
        self._asked.pop(page_id, None)
        self._page_text.pop(page_id, None)


def demo_fake_model() -> LanguageModel:
    """The test model with a readable answer, for building the interface without a GPU. Its
    answers and times mean nothing and are never reported."""
    from qdu.models.fake import FakeModel

    def respond(prompt: str, n_images: int) -> str:
        if not n_images:
            return "[fake model] answer from the text path"
        return (
            "[fake model] answer from the hybrid path"
            if "OCR text:" in prompt
            else "[fake model] answer from the vision path"
        )

    return FakeModel(name="fake", responder=respond)


def describe(answer: DemoAnswer) -> str:
    """A plain-text report of one answer: decision, answer, cost (for ``qdu demo ask``)."""
    d = answer.decision
    lines = [f"Question: {answer.question}"]
    if d is None:
        lines.append(f"Path: {answer.path} (forced; router not run)")
    else:
        t1, t2, t3, *_ = d.thresholds
        lines.append(f"Path: {answer.path} (router, decided in stage {d.stage})")
        lines.append(f"  stage 1: p(image needed) = {d.p_image_stage1:.3f}, threshold t1 = {t1}")
        if d.stage == 2:
            lines.append(
                f"  stage 2: p(image needed) = {d.p_image_stage2:.3f}, threshold t2 = {t2}"
            )
            if d.p_hybrid is not None:
                lines.append(f"  hybrid head: p(hybrid > vision) = {d.p_hybrid:.4f}, t3 = {t3:.4f}")
        if d.reused:
            lines.append(f"  reused from an earlier question on this page: {', '.join(d.reused)}")
    source = " (recorded in the labelled run)" if answer.run.recorded else ""
    lines.append(f"Answer: {answer.run.answer}{source}")
    if answer.gold:
        lines.append(f"Gold: {' | '.join(answer.gold)}; {answer.metric} = {answer.score:.2f}")
    lines.append(
        f"Time (scenario C): {answer.total_c_s:.3f} s = OCR {answer.ocr_s:.3f} + layout "
        f"{answer.layout_s:.3f} + page signals {answer.page_signal_s:.3f} + router "
        f"{answer.router_s:.3f} + model {answer.model_s:.3f}"
    )
    lines.append(
        f"Time (scenario B, {answer.questions_on_page} question(s) on this page): "
        f"{answer.total_b_s:.3f} s"
    )
    lines.append(f"Tokens (scenario A): {answer.tokens[0]} in, {answer.tokens[1]} out")
    for p, run in answer.compare.items():
        mark = "  <- shown" if p == answer.path else ""
        scored = f", {answer.metric} {run.score:.2f}" if run.score is not None else ""
        lines.append(
            f"  always-{p}: {run.answer!r}{scored}, {run.cost_c_s:.3f} s, "
            f"{run.tokens_in + run.tokens_out} tokens{mark}"
        )
    return "\n".join(lines)
