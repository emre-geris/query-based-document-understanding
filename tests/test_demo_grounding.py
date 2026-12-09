"""The off-page warning: answers the page does not support (demo only)."""

from qdu.demo.grounding import off_page

PAGE = "ITC Limited Annual Report 2019. Brands: Bingo! chips, Candyman, mint-o fresh."


def test_general_knowledge_answer_is_flagged():
    assert off_page("What is the capital of France?", "Paris", PAGE)
    assert off_page("Türkiye'nin başkenti neresi?", "Ankara", PAGE)


def test_answer_on_the_page_is_not_flagged():
    assert not off_page("What is the brand name of the chips?", "Bingo", PAGE)


def test_question_words_on_the_page_are_enough():
    # a computed answer (not printed on the page) to a question about the page
    assert not off_page("How many brands are listed?", "3", PAGE)


def test_case_spaces_and_punctuation_are_ignored():
    assert not off_page("Which company?", "itc limited", PAGE)
    assert not off_page("Which sub brand?", "Mint-O", PAGE)


def test_turkish_question_and_word_fragments():
    page = PAGE + " beginning nin"  # an apostrophe suffix is not a question word
    assert off_page("Türkiye'nin başkenti neresi?", "Ankara", page)
    assert not off_page("Hangi şirketin belgesi bu?", "ITC Limited", page)


def test_page_check_reads_yes_and_no():
    from PIL import Image

    from qdu.demo.grounding import page_answers
    from qdu.models.fake import FakeModel

    img = Image.new("RGB", (8, 8))
    for reply, expected in [("No.", False), ("Hayır", False), ("Yes", True), ("maybe", True)]:
        model = FakeModel(name="fake", responder=lambda p, n, r=reply: r)
        assert page_answers(model, "Q?", img)[0] is expected


def test_general_answer_refusals_and_answers():
    from qdu.demo.grounding import general_answer
    from qdu.models.fake import FakeModel

    for reply, expected in [("NO", None), ("Yes", None), ("Q?", None), ("Ankara", "Ankara")]:
        model = FakeModel(name="fake", responder=lambda p, n, r=reply: r)
        assert general_answer(model, "Q?")[0] == expected
