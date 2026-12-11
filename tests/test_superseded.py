from indexing.superseded import acts_from_chunks, find_superseded


def act(doc_id, title, date, type_="code", rows=300):
    return {"doc_id": doc_id, "title": title, "date": date, "type": type_, "rows": rows}


def test_newest_act_with_the_same_title_wins_whatever_the_spelling():
    acts = [act(-142859, "OʻZBEKISTON RESPUBLIKASINING MEHNAT KODEKSI", "1995-12-21"),
            act(-6257288, "Oʻzbekiston Respublikasining Mehnat kodeksi", "2022-10-28")]
    assert find_superseded(acts) == {-142859: -6257288}


def test_three_versions_keep_only_the_last():
    acts = [act(1, "Soliq kodeksi", "1997-04-24"), act(2, "Soliq kodeksi", "2007-12-25"), act(3, "Soliq kodeksi", "2019-12-30")]
    assert find_superseded(acts) == {1: 3, 2: 3}


def test_civil_code_parts_both_stay():
    acts = [act(-111189, "Fuqarolik kodeksi", "1995-12-21"), act(-180552, "Fuqarolik kodeksi", "1996-08-29")]
    assert find_superseded(acts) == {}


def test_short_acts_and_resolutions_with_the_same_title_are_left_alone():
    acts = [act(1, "Bayramga tayyorgarlik", "2023-11-16", "constitution", rows=1),
            act(2, "Bayramga tayyorgarlik", "2024-10-17", "constitution", rows=1),
            act(3, "Qaror", "2020-01-01", "resolution"), act(4, "Qaror", "2021-01-01", "resolution")]
    assert find_superseded(acts) == {}


def test_acts_from_chunks_counts_rows_not_chunks():
    chunks = [{"doc_id": 1, "law": "L", "doc_date": "2020", "doc_type": "law", "parent_id": p}
              for p in ("a", "a", "b")]
    assert acts_from_chunks(chunks) == [{"doc_id": 1, "title": "L", "date": "2020", "type": "law", "rows": 2}]
