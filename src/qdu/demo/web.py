"""The demo in the browser: the design draft as a web page, served by a small FastAPI app.

``qdu demo serve`` starts it. The page (``static/index.html``) is the design draft made live:
it draws everything itself and asks this server for data. The server keeps one `DemoSession`
(a demo is used by one presenter at a time) and answers each button with the session's state
as JSON (`session_view`), which is tested without a browser or FastAPI.

Endpoints (all JSON except the page and the page image):
``GET /`` the page · ``GET /api/state`` · ``POST /api/reset`` · ``POST /api/example`` {index}
· ``POST /api/upload`` (multipart ``file``) · ``POST /api/ask`` {question, mode, compare}
· ``POST /api/select`` {index} · ``POST /api/scenario`` {scenario} · ``POST /api/present``
{index} · ``POST /api/next`` · ``POST /api/prev`` · ``POST /api/stop`` · ``GET /api/page.png``.
"""

import io
import threading
from pathlib import Path
from typing import Any

from qdu.demo import render
from qdu.demo.grounding import OFF_PAGE
from qdu.demo.guard import NotAQuestion
from qdu.demo.service import PATHS, DemoAnswer
from qdu.demo.session import DATASET_NAME, MODE_OF, DemoSession

STATIC = Path(__file__).parent / "static"
PAGE_PREVIEW_SIDE = 900
PAGE_FULL_SIDE = 4000
"""Longer side of the enlarged page; DocVQA / TAT-DQA pages (~1,700 x 2,400) stay full size."""
MODE_NAMES = {v: k for k, v in MODE_OF.items()}


EXAMPLE_THUMB_SIDE = 120

# The project's result on the held-out test split (docs/test_results.md, 9 Dec 2026): shown in
# the demo's results panel. Score = each dataset's metric x 100; C = seconds per question,
# OCR and the router's own work included; CI = paired bootstrap over documents.
TEST_RESULTS = {
    "title": "Projenin sonucu: test seti (2.321 soru, 4 veri seti)",
    "headline": "Yönlendirici, her soruyu hibrit yoldan sormak kadar doğru ve soru başına "
    "%32 daha az süre harcıyor (üç yollu). Dört yollu yönlendirici süreyi yarıya indiriyor.",
    "rows": [
        {
            "name": "Hep-metin",
            "desc": "her soru yalnızca OCR metniyle",
            "score": 59.0,
            "c_s": 1.05,
            "diff": -25.2,
            "ci": "-27,9 ile -22,6",
            "sig": "daha kötü",
            "save": 52,
        },
        {
            "name": "Hep-görüntü",
            "desc": "her soru yalnızca sayfa resmiyle",
            "score": 84.7,
            "c_s": 1.37,
            "diff": 0.5,
            "ci": "-0,5 ile +1,4",
            "sig": "fark yok",
            "save": 38,
        },
        {
            "name": "Hep-hibrit",
            "desc": "her soru metin + resimle; karşılaştırma noktası",
            "score": 84.2,
            "c_s": 2.21,
            "base": True,
        },
        {
            "name": "Hep-düşük çözünürlük",
            "desc": "her soru 1/4 piksel resimle",
            "score": 77.4,
            "c_s": 0.46,
            "diff": -6.8,
            "ci": "-8,6 ile -5,0",
            "sig": "daha kötü",
            "save": 79,
        },
        {
            "name": "Üç yollu yönlendirici",
            "desc": "metin / görüntü / hibrit arasından seçer",
            "score": 85.0,
            "c_s": 1.52,
            "diff": 0.8,
            "ci": "-0,1 ile +1,6",
            "sig": "fark yok",
            "save": 32,
            "main": True,
            "pass": True,
        },
        {
            "name": "Dört yollu yönlendirici",
            "desc": "+ düşük çözünürlük; bu demodaki",
            "score": 84.0,
            "c_s": 1.05,
            "diff": -0.2,
            "ci": "-1,3 ile +0,9",
            "sig": "fark yok",
            "save": 52,
            "main": True,
            "pass": False,
        },
        {
            "name": "Oracle",
            "desc": "her soruda en iyi yolu bilseydik; ulaşılabilecek tavan",
            "score": 88.6,
            "c_s": 1.09,
            "diff": 4.4,
            "ci": "+3,5 ile +5,3",
            "sig": "daha iyi",
            "save": 51,
        },
    ],
    "notes": [
        "Doğruluk puanı: her cevap kendi veri setinin resmi ölçütüyle 0-1 arası puanlanır "
        "(DocVQA ve InfographicVQA: ANLS, harf benzerliği; ChartQA: relaxed accuracy, sayılarda "
        "%5 tolerans; TAT-DQA: F1, kelime örtüşmesi). Tablodaki sayı, tüm soruların ortalamasının "
        "100 katı.",
        "Süre: bir sorunun baştan sona saniyesi (OCR, sayfa düzeni, yönlendiricinin kendi kararı "
        "ve model çağrısı), Colab L4 GPU'da ölçüldü.",
        "Puan farkının anlamlılığı: dokümanlar yeniden örneklenerek hesaplanan %95 güven aralığı. "
        "Aralık 0'ı içeriyorsa fark tesadüf olabilir: 'fark yok'.",
        "Başarı ölçütü (Ekim sunumu): hep-hibritten en az %25 daha az süre ve en fazla 1 puan "
        "kayıp (güven aralığının alt ucu -1'in üstünde). Dört yollu yönlendiricinin ortalaması "
        "tutuyor ama alt ucu -1,3 olduğu için kesin değil.",
        "Yönlendiricilerin eşikleri doğrulama setinde seçildi; test seti sonunda yalnızca bir kez "
        "kullanıldı.",
    ],
}


def answer_view(a: DemoAnswer, scenario: str = "C") -> dict[str, Any]:
    """One answer as the page draws it: chips, summary card, decision steps, timing, compare."""
    d = a.decision
    share = a.questions_on_page if scenario == "B" else 1
    steps: list[dict[str, Any]] = []
    if d is not None:
        t1, t2, t3, *_ = d.thresholds
        steps.append(
            {"title": "1. aşama · metin okumadan karar", "name": "p(görüntü gerekli)",
             "p": d.p_image_stage1, "t": t1, "passed": d.p_image_stage1 >= t1, "scale": 1.0,
             "text": f"Bakılan: {render.stage1_inputs(d.stage1_signals)}; "
                     "sayfanın metni okunmadı.",
             "what": "Sayfa resmine bakmanın gerekli olma olasılığı (görüntü yolu metin "
                     "yolundan daha iyi cevap verir mi?)",
             "yes": "görüntü yolu seçilir; sayfanın metni hiç okunmaz",
             "no": "karar 2. aşamaya kalır: sayfanın metni okunur (OCR) ve tekrar bakılır",
             "short": "Resme bakmak gerekli mi? (metin okunmadan)",
             "short_yes": "görüntü, metin hiç okunmadı", "short_no": "metin okunacak"}
        )  # fmt: skip
        if d.stage == 2:
            if d.p_hybrid is not None and t3 < 1.01:
                steps.append(
                    {"title": "2. aşama · hibrit kararı", "name": "p(hibrit > görüntü)",
                     "p": d.p_hybrid, "t": t3, "passed": d.p_hybrid >= t3,
                     "scale": max(0.02, 2 * t3, d.p_hybrid * 1.2),
                     "text": "Sayfanın metni okundu.",
                     "what": "Okunan metni sayfa resmiyle birlikte vermenin, yalnız "
                             "resimden daha iyi cevap verme olasılığı",
                     "yes": "hibrit yolu seçilir (metin + görüntü)",
                     "no": "hibrit seçilmez; metin ile görüntü arasında karar verilir",
                     "short": "Metin + resim birlikte daha iyi mi?",
                     "short_yes": "hibrit", "short_no": "hibrit değil"}
                )  # fmt: skip
            if a.path != "hybrid" and d.p_image_stage2 is not None:
                steps.append(
                    {"title": "2. aşama · görüntü kararı", "name": "p(görüntü gerekli)",
                     "p": d.p_image_stage2, "t": t2, "passed": d.p_image_stage2 >= t2,
                     "scale": 1.0, "text": "Okunan metinle birlikte tekrar bakıldı.",
                     "what": "Sayfa resmine bakmanın gerekli olma olasılığı "
                             "(okunan metin yetmez mi?)",
                     "yes": "görüntü yolu seçilir",
                     "no": "metin yolu seçilir (okunan metin + soru, en ucuz yol)",
                     "short": "Okunan metin yetmez mi?",
                     "short_yes": "görüntü", "short_no": "metin (en ucuz yol)"}
                )  # fmt: skip
        if d.p_detail is not None and a.path in ("vision", "vision-low"):
            t4 = d.thresholds[3]
            steps.append(
                {"title": "Çözünürlük kararı", "name": "p(tam çözünürlük gerekli)",
                 "p": d.p_detail, "t": t4, "passed": d.p_detail >= t4,
                 "scale": max(0.02, 2 * t4, d.p_detail * 1.2),
                 "text": "Görüntü gönderilecek; ne kadar net gönderileceğine karar verilir.",
                 "what": "Tam çözünürlüğün, 1/4 piksele küçültülmüş sayfadan daha iyi "
                         "cevap verme olasılığı (küçük yazı, ince ayrıntı)",
                 "yes": "sayfa tam çözünürlükte gönderilir",
                 "no": "sayfa 1/4 pikselle, yaklaşık üçte bir maliyetle gönderilir",
                 "short": "Tam çözünürlük gerekli mi? (küçük yazı, ince ayrıntı)",
                 "short_yes": "tam çözünürlük",
                 "short_no": "1/4 piksel (yaklaşık üçte bir maliyet)"}
            )  # fmt: skip
        ending = (
            "Sayfanın metni hiç okunmadı; maliyeti ödenmedi."
            if d.stage == 1
            else {
                "text": "En ucuz yol: okunan metin + soru; görüntü modele gönderilmedi.",
                "vision": "Sayfa görüntüsü + soru.",
                "vision-low": "Sayfa görüntüsü 1/4 pikselle + soru.",
                "hybrid": "Görüntü + okunan metin birlikte; metin zaten okunduğu için ek "
                "maliyet sadece modelin süresi.",
            }[a.path]
        )
        steps.append({"title": f"Seçim: {render.LABEL[a.path]}", "text": ending})
    best = render.cheapest_correct(a)
    message = render.choice_message(a)
    vision = a.compare.get("vision")
    return {
        "question": a.question,
        "answer": a.run.answer,
        "path": a.path,
        "label": render.LABEL[a.path],
        "stage": d.stage if d else None,
        "forced": d is None,
        "recorded": a.run.recorded,
        "answered": a.run.answered,
        "reused": list(d.reused) if d else [],
        "total": a.total_b_s if scenario == "B" else a.total_c_s,
        "total_c": a.total_c_s,
        "tokens_in": a.tokens[0],
        "tokens_out": a.tokens[1],
        "score": a.score,
        "metric": render.METRIC.get(a.metric or "", a.metric),
        "verdict": render.verdict_of(a.score) if a.score is not None else None,
        "gold": list(a.gold),
        "best": best,
        "quality": message[0] if message else None,
        "quality_text": message[1] if message else None,
        "best_label": render.LABEL[best] if best else None,
        "best_cost": a.compare[best].cost_c_s if best else None,
        "vs_vision": (vision.cost_c_s - a.total_c_s) if vision else None,
        "why": (
            "Yol elle seçildi; yönlendirici çalışmadı."
            if d is None
            else "Metin okunmadan, 1. aşamada karar verildi."
            if d.stage == 1
            else "Sayfanın metni okunduktan sonra, 2. aşamada karar verildi."
        ),
        "steps": steps,
        "plain": render.plain_summary(a),
        "why_line": render.why_line(a),
        "hybrid_time": a.compare["hybrid"].cost_c_s if "hybrid" in a.compare else None,
        "timing": [
            {"key": "ocr", "label": "Metin okuma (OCR)", "value": a.ocr_s / share},
            {"key": "layout", "label": "Sayfa düzeni", "value": a.layout_s / share},
            {"key": "page", "label": "Sayfa sinyalleri", "value": a.page_signal_s / share},
            {"key": "router", "label": "Yönlendirme kararı", "value": a.router_s},
            {"key": "model", "label": "Modelin cevabı", "value": a.model_s},
        ],
        "questions_on_page": a.questions_on_page,
        "guard": None if a.p_off is None else {"seconds": a.guard_s, "p_off": a.p_off},
        "off_page": OFF_PAGE if a.off_page else None,
        "compare": [
            {
                "path": p,
                "label": render.LABEL[p],
                "answer": a.compare[p].answer,
                "score": a.compare[p].score,
                "time": a.compare[p].cost_c_s,
                "tokens": a.compare[p].tokens_in + a.compare[p].tokens_out,
                "chosen": p == a.path,
            }
            for p in PATHS
            if p in a.compare
        ],
        "ocr_text": (a.ocr_text or "")[:4000],
    }


def session_view(sess: DemoSession, status: str = "", error: str = "") -> dict[str, Any]:
    """Everything the page draws, as JSON-ready data."""
    page = sess.page
    story = sess.story()
    shown = sess.shown()
    return {
        "status": status,
        "error": error,
        "live": sess.service.model is not None,
        # live: answers come from a model over the network; their times include the round trip
        "examples": [
            {
                "label": label,
                "dataset": DATASET_NAME.get(p[0].dataset, p[0].dataset),
                "doc_id": p[0].doc_id,
                "questions": len(p),
            }
            for label, p in zip(sess.example_choices(), sess.showcase, strict=True)
        ],
        "page": None
        if page is None
        else {
            "name": page.name,
            "info": page.info,
            "example": page.is_example,
            "recorded": page.is_example and bool(sess.recorded),
            "id": page.page_id,
        },
        "questions": sess.question_choices(),
        "question_kinds": [e.kind for e in page.examples] if page is not None else [],
        "results": TEST_RESULTS,
        "answers": [answer_view(a, sess.scenario) for a in shown],
        "selected": sess.selected
        if sess.selected is not None and sess.selected < len(shown)
        else (len(shown) - 1 if shown else None),
        "scenario": sess.scenario,
        "summary": render.session_summary(shown),
        "present": sess.present,
        "story": None
        if story is None
        else {"title": story[0], "text": story[1], "n": story[2], "of": story[3]},
        "at_last": sess.at_last_step,
        "can_prev": sess.present and sess.step > 0,
    }


def create_app(session: DemoSession, status: str = ""):
    """The FastAPI app around one session (needs the ``demo`` extra)."""
    try:
        from fastapi import FastAPI, File, UploadFile
        from fastapi.responses import FileResponse, JSONResponse, Response
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise ImportError("the demo needs the 'demo' extra: uv sync --extra demo") from exc

    app = FastAPI(title="QDU Doküman Asistanı")
    lock = threading.Lock()  # one presenter, but the browser may send two clicks at once

    def reply(action=None, *args) -> JSONResponse:
        with lock:
            try:
                if action is not None:
                    action(*args)
            except NotAQuestion as exc:  # not an error: the demo declines to answer
                return JSONResponse(session_view(session, status, str(exc)), 400)
            except Exception as exc:  # shown on the page; the session keeps working
                return JSONResponse(session_view(session, status, f"Hata: {exc}"), 400)
            return JSONResponse(session_view(session, status))

    def index_of(body: dict, key: str = "index") -> int:
        return int(body.get(key, 0))

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/state")
    def state():
        return reply()

    @app.post("/api/reset")
    def reset():
        return reply(session.reset)

    @app.post("/api/example")
    def example(body: dict):
        def run():
            session.stop_presentation()
            session.open_example(index_of(body))

        return reply(run)

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)):  # noqa: B008 (FastAPI's idiom)
        from PIL import Image

        data = await file.read()

        def run():
            session.stop_presentation()
            image = Image.open(io.BytesIO(data))
            session.open_upload(image, file.filename or "yüklenen sayfa")

        return reply(run)

    @app.post("/api/ask")
    def ask(body: dict):
        def run():
            session.stop_presentation()
            mode = MODE_NAMES.get(body.get("mode", "auto"), body.get("mode", "Otomatik"))
            session.ask(str(body.get("question", "")), mode, bool(body.get("compare", True)))

        return reply(run)

    @app.post("/api/select")
    def select(body: dict):
        return reply(session.select, index_of(body))

    @app.post("/api/scenario")
    def scenario(body: dict):
        return reply(session.set_scenario, str(body.get("scenario", "C")))

    @app.post("/api/present")
    def present(body: dict):
        return reply(session.start_presentation, index_of(body))

    @app.post("/api/next")
    def next_step():
        return reply(session.next_step)

    @app.post("/api/prev")
    def prev_step():
        return reply(session.previous_step)

    @app.post("/api/stop")
    def stop():
        return reply(session.stop_presentation)

    thumbs: dict[int, bytes] = {}

    @app.get("/api/example.png")
    def example_image(i: int = 0):
        """A small preview of example page ``i`` for the page list (made once, then kept)."""
        if not 0 <= i < len(session.showcase):
            return Response(status_code=404)
        if i not in thumbs:
            image = session.load_image(session.showcase[i][0]).copy()
            image.thumbnail((EXAMPLE_THUMB_SIDE, EXAMPLE_THUMB_SIDE))
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            thumbs[i] = buf.getvalue()
        return Response(thumbs[i], media_type="image/png")

    @app.get("/api/page.png")
    def page_image(full: int = 0):
        """The current page: a 900-pixel preview, or with ``full=1`` the page itself (capped at
        PAGE_FULL_SIDE pixels on the longer side) for the enlarged viewer."""
        with lock:
            if session.page is None:
                return Response(status_code=404)
            image = session.page.image.copy()
        side = PAGE_FULL_SIDE if full else PAGE_PREVIEW_SIDE
        image.thumbnail((side, side))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return Response(
            buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"}
        )

    return app


def serve(app, *, host: str = "127.0.0.1", port: int = 7860) -> None:
    import uvicorn

    print(f"QDU demo: http://{host}:{port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
