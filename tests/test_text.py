import re

from app.normalize import keyword_tokens, normalize_uz, search_fold
from app.questions import mask_personal_data, split_questions
from indexing.chunker import MAX_WORDS, OVERLAP_WORDS, chunk_row, split_text


def test_every_spelling_becomes_old_official_latin():
    expected = "Ishdan boʻshatishda kompensatsiya beriladimi?"
    assert normalize_uz("Ishdan bo'shatishda kompensatsiya beriladimi?") == expected
    assert normalize_uz("Ishdan bo‘shatishda kompensatsiya beriladimi?") == expected
    assert normalize_uz("Işdan böşatişda kompensatsiya beriladimi?") == expected
    assert normalize_uz("Ишдан бўшатишда компенсация бериладими?") == expected


def test_cyrillic_details():
    assert normalize_uz("Тошкент, ерга, поезд, цирк, таълим, Қуръон") == "Toshkent, yerga, poyezd, sirk, taʼlim, Qurʼon"
    assert normalize_uz("Ўзбекистон ғўза сентябрь") == "Oʻzbekiston gʻoʻza sentabr"
    assert normalize_uz("ШАҲАР Шаҳар") == "SHAHAR Shahar"


def test_new_alphabet_and_caps():
    assert normalize_uz("ÇORŞANBA Çorşanba tog' Ğalla") == "CHORSHANBA Chorshanba togʻ Gʻalla"


def test_keyword_form_ignores_apostrophes():
    assert search_fold("to'g'ri") == search_fold("toʻgʻri") == search_fold("togri") == "togri"
    assert keyword_tokens("Mehnat kodeksi 161-modda: a") == ["mehnat", "kodeksi", "161", "modda"]


def test_split_numbered_lines_and_inline():
    assert split_questions("1. Birinchi savol\n2. Ikkinchi savol") == ["Birinchi savol", "Ikkinchi savol"]
    assert split_questions("1) Birinchi 2) Ikkinchi 3) Uchinchi") == ["Birinchi", "Ikkinchi", "Uchinchi"]


def test_split_lines_and_question_marks():
    assert split_questions("Taʼtil necha kun?\nSinov muddati qancha?") == ["Taʼtil necha kun?", "Sinov muddati qancha?"]
    assert split_questions("Taʼtil necha kun? Sinov muddati qancha?") == ["Taʼtil necha kun?", "Sinov muddati qancha?"]


def test_split_keeps_one_question_whole():
    assert split_questions("Mehnat kodeksi 161. moddasi nima haqida?") == ["Mehnat kodeksi 161. moddasi nima haqida?"]
    assert split_questions("Ishdan boʻshatishdi.\nKompensatsiya bormi") == ["Ishdan boʻshatishdi.\nKompensatsiya bormi"]
    assert split_questions("   ") == []


def test_masking_hides_personal_data_but_not_law_references():
    masked = mask_personal_data("Tel +998 90 123-45-67, 901234567, AA1234567, 12345678901234, a.b@mail.uz")
    assert masked == "Tel [telefon], [telefon], [pasport], [JShShIR], [email]"
    keep = "OʻRQ-1184 21.10.2026 161-modda 2006-yil"
    assert mask_personal_data(keep) == keep


def test_short_text_stays_whole():
    assert split_text("bir ikki uch") == ["bir ikki uch"]
    assert split_text("   ") == []


def test_long_text_chunks_respect_limit_lose_nothing_and_overlap():
    words = [f"w{i}" for i in range(1500)]
    text = " ".join(" ".join(words[i:i + 20]) + "." for i in range(0, 1500, 20))
    pieces = split_text(text)
    assert len(pieces) > 1
    assert all(len(p.split()) <= MAX_WORDS for p in pieces)
    seen = {w.rstrip(".") for p in pieces for w in p.split()}
    assert seen == set(words)
    assert set(pieces[0].split()[-OVERLAP_WORDS:]) & set(pieces[1].split())


def test_one_huge_sentence_is_still_cut_within_limit():
    pieces = split_text(" ".join(f"w{i}" for i in range(2000)))
    assert all(len(p.split()) <= MAX_WORDS for p in pieces)
    assert {w for p in pieces for w in p.split()} == {f"w{i}" for i in range(2000)}


def numbered(*points, words=150):
    """A flat act: preamble, then numbered points of the given numbers with `words` words each."""
    filler = " ".join(["soʻz"] * words)
    return "Kirish matni qaror qiladi: " + " ".join(f"{n}. Band{n} {filler}." for n in points)


def test_long_act_is_cut_only_between_numbered_points():
    pieces = split_text(numbered(*range(1, 13)))
    assert len(pieces) > 1
    assert all(len(p.split()) <= MAX_WORDS for p in pieces)
    for piece in pieces[1:]:
        assert re.match(r"\d+\. Band\d+ ", piece)
    joined = " ".join(pieces)
    assert all(joined.count(f"Band{n} ") == 1 for n in range(1, 13))  # nothing repeated or lost
    assert pieces[0].startswith("Kirish matni")


def test_points_may_restart_in_an_annex():
    pieces = split_text(numbered(1, 2, 3, 4, 1, 2, 3, 4))
    assert sum(p.count("Band1 ") for p in pieces) == 2
    assert all(re.match(r"\d+\. Band", p) for p in pieces[1:])


def test_small_gap_in_numbering_is_tolerated_but_a_jump_is_not():
    pieces = split_text(numbered(1, 2, 3, 5, 6, 7, 8, 9))  # 4 was missed
    assert any(p.startswith("5. Band5") or " 5. Band5" in p for p in pieces)
    assert all(re.match(r"\d+\. Band", p) for p in pieces[1:])
    filler = " ".join(["soʻz"] * 400)
    text = f"1. Bir {filler}. 2. Ikki {filler}. 3. Uch {filler}. 90. Yetmish {filler}."
    assert not any(p.startswith("90.") for p in split_text(text))


def test_oversized_point_falls_back_to_sentences():
    long_point = " ".join(f"Gap{i} soʻz soʻz." for i in range(400))
    text = f"1. Birinchi band. 2. {long_point} 3. Uchinchi band. 4. Toʻrtinchi band."
    pieces = split_text(text)
    assert all(len(p.split()) <= MAX_WORDS for p in pieces)
    assert any(p.startswith("3. Uchinchi") for p in pieces)
    assert {f"Gap{i}" for i in range(400)} <= {w for p in pieces for w in p.split()}


def test_numbers_that_are_not_points_dont_cut_the_text():
    filler = " ".join(["soʻz"] * 300)
    text = (f"Qaror 21.10.2026 kuni qabul qilindi. {filler}. Moddaning 3.1. Bandi kuchda. {filler}. "
            f"Jami 2026. Yilda 500. Kishi qatnashdi. {filler}.")
    assert all("kuni" in p or not re.match(r"\d", p) for p in split_text(text))


def test_chunk_row_ids_are_unique_for_rows_sharing_an_id():
    row = {"id": "-1-full", "doc_id": "-1", "doc_title": "Qonun", "article_number": "", "article_title": "",
           "article_text": "Matn.", "source_url": "https://lex.uz/uz/docs/-1"}
    first, second = chunk_row(row, 0)[0], chunk_row(row, 1)[0]
    assert first["id"] != second["id"]
    assert first["parent_id"] != second["parent_id"] and first["id"].startswith(first["parent_id"])
    assert first["doc_id"] == -1 and first["article"] is None
    assert first["embed_text"] == "Qonun.\nMatn."
    article = chunk_row({**row, "article_number": "15", "article_title": "Sarlavha"}, 2)[0]
    assert article["embed_text"] == "Qonun, 15-modda. Sarlavha\nMatn."
