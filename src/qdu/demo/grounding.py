"""Is the question about the page? Keeps every page-based answer and corrects answers to
general-knowledge questions (demo only).

A question that reads like a page question ("Türkiye'nin başkenti neresi?") passes the word rules
and the relevance model, and the model answers it from the page it sees ("Ottawa" on a Canadian
infographic). No answer is hidden, since every way of hiding measured here also hid real ones:

1. `off_page`: neither the answer nor any content word of the question is in the page's OCR text.
   On the val questions (vision path, labelled run) it fires on 126 of 2,558 answers, mostly
   correct ones on pages whose OCR missed the answer or the question's words (ChartQA 11%,
   DocVQA 5%). With recorded answers (no model) the answer gets a warning.
2. With a live model, a typed question for which (1) fires or no question word is on the page is
   asked twice more, side by side: `page_answers` (with the page: does it answer this?) and
   `general_answer` (without the page: a well-known answer, or NO). If the page does not answer
   it and it is general knowledge, the question is declined like small talk; otherwise the
   page-based answer is shown, with the warning of (1) only if the page check said no.
   Measured live (Qwen3.5-4B, L4, 9 Dec 2026), 300 random val questions: `page_answers` alone
   says no to 43 (14%, 29 of them answered correctly from the page), so it cannot decline alone;
   both together decline 3 of 300 (1%; e.g. "Which is the famous city in the province of
   Karnali?"). Of 10 general-knowledge questions the model knows 8 (Ankara, Paris, 4, ...), so
   on a page that does not cover them those 8 are declined.

Both are the demo's: their time is shown apart and never added to a router cost, and the paths'
answer instruction is unchanged.
"""

import re
import time
from typing import TYPE_CHECKING

from qdu.router.signals import terms

if TYPE_CHECKING:
    from PIL.Image import Image

    from qdu.models.base import LanguageModel


OFF_PAGE = (
    "Bu cevap sayfanın metninde bulunamadı; model sayfadan değil kendi genel bilgisinden "
    "cevaplamış olabilir."
)

_FOLD = str.maketrans("çğıöşüâîûİ", "cgiosuaiui")
_NOT_ALNUM = re.compile(r"[^0-9a-z]+")
_WORD = re.compile(r"[0-9a-z]+")
_SUFFIX = re.compile(r"['\u2019]\w+")
"""A suffix after an apostrophe (Türkiye'nin, company's): not a word of its own."""


def _fold(text: str | None) -> str:
    return (text or "").lower().translate(_FOLD)


def question_on_page(question: str, page_text: str) -> bool:
    """True when a content word of the question (3+ characters, Turkish letters folded, suffixes
    after an apostrophe dropped) is a whole word of the page text."""
    words = set(_WORD.findall(_fold(page_text)))
    return any(len(t) >= 3 and t in words for t in terms(_SUFFIX.sub("", _fold(question))))


def off_page(question: str, answer: str, page_text: str) -> bool:
    """True when the answer is not in the page text (case, spaces, punctuation and Turkish
    letters ignored) and no content word of the question (3+ characters) is a word of the page.
    Whole words, so a fragment does not match inside a longer word, and suffixes after an
    apostrophe ("Türkiye'nin") are dropped."""
    page = _fold(page_text)
    ans = _NOT_ALNUM.sub("", _fold(answer))
    if ans and ans in _NOT_ALNUM.sub("", page):
        return False
    words = set(_WORD.findall(page))
    return not any(len(t) >= 3 and t in words for t in terms(_SUFFIX.sub("", _fold(question))))


PAGE_CHECK_PROMPT = (
    "Look at this document page. Can the question below be answered from the information on "
    "this page? Reply with only yes or no.\n\nQuestion: {question}"
)
"""Asked only when `off_page` fires and a live model is available (demo only). A separate call
with its own prompt: the answer instruction of the paths (`qdu.pipelines.prompts`) is unchanged."""


def page_answers(model: "LanguageModel", question: str, image: "Image") -> tuple[bool, float]:
    """(does the model say the page answers the question?, seconds). Anything but a reply
    starting with "no" counts as yes, so a vague reply keeps the answer visible."""
    start = time.perf_counter()
    reply = model.generate(PAGE_CHECK_PROMPT.format(question=question), images=[image]).text
    return not _fold(reply).strip().startswith(("no", "hayir")), time.perf_counter() - start


GENERAL_PROMPT = (
    "Is the question below a general-knowledge question with one well-known answer that does not "
    "depend on any particular document, chart or table? If yes, reply with only that answer, in "
    "the question's language. If it needs a document or you are not sure, reply with only NO."
    "\n\nQuestion: {question}"
)
"""Asked without the page, next to `page_answers`, only for questions the page may not cover."""


def general_answer(model: "LanguageModel", question: str) -> tuple[str | None, float]:
    """(the model's general-knowledge answer, or None if it says the question needs a document;
    seconds)."""
    from qdu.pipelines.prompts import clean_answer

    start = time.perf_counter()
    reply = model.generate(GENERAL_PROMPT.format(question=question)).text
    answer = clean_answer(reply)
    folded = _fold(answer).strip(" .!")
    refusals = {"no", "hayir", "yes", "evet", "unknown", "bilinmiyor"}
    echo = _NOT_ALNUM.sub("", folded) == _NOT_ALNUM.sub("", _fold(question))
    if not folded or folded in refusals or folded.startswith(("no,", "yes,")) or echo:
        return None, time.perf_counter() - start
    return answer, time.perf_counter() - start
