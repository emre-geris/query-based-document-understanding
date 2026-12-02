"""Reject inputs that are not questions about the page ("merhaba", "ok", "asdasd", "???").

The demo answers questions about a document page. A greeting or keyboard noise has no answer on
the page, so the demo says so and stops before the router runs: no OCR, layout or model call is
made and nothing is charged. The check is a few fixed rules (no model), so it costs nothing and
behaves the same every time:

- no letter or digit at all ("???", "...");
- fewer than two letters or digits ("a", "?1");
- every word is a greeting, a thank-you, a filler or a test word ("merhaba", "selam nasılsın",
  "hello there", "ok teşekkürler", "test");
- a single word made of one short piece repeated ("aaaa", "asdasd", "hahaha").

It is deliberately conservative: a short but real question ("Total?", "Date") still goes to the
router. None of the 12,305 questions of the label table is rejected (`tests/test_demo_guard.py`).
"""

import re

_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_WORD = re.compile(r"[^\W_]+")

FILLER = frozenset(w.translate(_FOLD) for w in (
    # greetings
    "merhaba", "merhabalar", "mrb", "mrhb", "mrbs", "slm", "selam", "selamlar", "sa", "as",
    "selamun", "selamunaleykum", "aleykum", "aleykumselam", "hey", "heyy", "hi", "hii", "hello",
    "helo", "hallo", "hola", "yo", "sup", "hiya", "howdy", "greetings",
    # small talk
    "naber", "nbr", "napiyorsun", "napıyorsun", "nasılsın", "nasilsin", "naslsn", "nasıl",
    "gidiyor", "iyiyim", "iyi", "misin", "ne", "var", "yok", "haber", "günaydın", "akşamlar",
    "geceler", "günler", "hayırlı", "kolay", "gelsin", "good", "morning", "evening", "afternoon",
    "night", "day", "how", "are", "you", "doing", "there", "whats", "up",
    # thanks
    "teşekkürler", "teşekkür", "tşk", "tsk", "tşkler", "ederim", "sağol", "sağolun", "sağ", "ol",
    "eyvallah", "thanks", "thank", "thx", "ty", "tysm", "cheers", "please", "lütfen",
    # short replies
    "ok", "okay", "okey", "k", "tamam", "tmm", "peki", "evet", "hayır", "yes", "no", "yeah", "yep",
    "nope", "sure", "fine", "bye", "goodbye", "görüşürüz", "hoşça", "kal", "hoşçakal",
    # tests and noise
    "test", "testing", "deneme", "denemeler", "asd", "asdf", "asdasd", "qwe", "qwerty", "xyz",
    "xxx", "lol", "haha", "hehe", "hmm", "hm",
))  # fmt: skip

NOT_A_QUESTION = (
    "Bu bir soru değil gibi görünüyor, bu yüzden cevaplanmadı. "
    'Lütfen açık olan sayfa hakkında bir soru yazın (ör. "Faturanın toplamı kaç?").'
)


class NotAQuestion(ValueError):
    """The input is not a question about the page; the demo does not answer it."""

    def __init__(self, reason: str) -> None:
        super().__init__(NOT_A_QUESTION)
        self.reason = reason


def _words(text: str) -> list[str]:
    folded = text.casefold().replace("̇", "").translate(_FOLD)
    return _WORD.findall(folded)


def _repeated(word: str) -> bool:
    """One short piece (1-3 characters) repeated: "aaaa", "asdasd", "hahaha"."""
    if word.isdigit() or len(word) < 3:
        return False
    return any(
        len(word) % n == 0 and len(word) // n >= 2 and word == word[:n] * (len(word) // n)
        for n in (1, 2, 3)
    )


def reject_reason(question: str) -> str | None:
    """Why ``question`` is not a question about the page, or None if it may be one."""
    words = _words(question)
    if not words:
        return "harf ya da rakam yok"
    if sum(len(w) for w in words) < 2:
        return "çok kısa"
    if all(w in FILLER for w in words):
        return "selamlaşma ya da dolgu sözcükleri"
    if len(words) == 1 and _repeated(words[0]):
        return "tekrarlanan harfler"
    return None


def check_question(question: str) -> None:
    """Raise `NotAQuestion` if ``question`` is not a question about the page."""
    reason = reject_reason(question)
    if reason is not None:
        raise NotAQuestion(reason)
