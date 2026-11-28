from q12.data import (arith_items, candidate_ids, encode_item, facts_items, mmlu_items, prompt_text,
                      tokenize_items)

FAKE_MMLU = [
    {"question": f"What is {i} plus {i}?", "subject": "elementary_mathematics",
     "choices": [str(2 * i), str(2 * i + 1), str(2 * i + 2), "none of these"], "answer": 0}
    for i in range(30)
]


def test_arith_values_and_splits():
    items = arith_items(seed=0, n_train=50, n_probe=10, n_test=20)
    assert [sum(it["split"] == s for it in items) for s in ("train", "probe", "test")] == [50, 10, 20]
    assert len({it["meta"]["expr"] for it in items}) == len(items)
    for it in items:
        assert eval(it["meta"]["expr"]) == it["correct"]
        assert 0 <= it["correct"] <= 9


def test_facts_split_by_country():
    items = facts_items(seed=0)
    by_split = {}
    for it in items:
        by_split.setdefault(it["split"], set()).add(it["meta"]["country"])
        assert it["candidates"][it["correct"]].strip()
    assert not (by_split["train"] & by_split["test"])
    assert not (by_split["probe"] & by_split["test"])


def test_mmlu_option_spans():
    items = mmlu_items(FAKE_MMLU, seed=0, n_train=10, n_probe=5, n_test=5)
    assert len(items) == 20
    for it in items:
        idx = int(it["id"].split("-")[1])
        for (s, e), ch in zip(it["option_spans"], FAKE_MMLU[idx]["choices"]):
            assert it["user"][s:e] == ch


def test_tokenize_and_encode(tok):
    items = (mmlu_items(FAKE_MMLU, seed=0, n_train=10, n_probe=5, n_test=5)
             + facts_items(seed=0) + arith_items(seed=0, n_train=20, n_probe=5, n_test=5))
    kept = tokenize_items(tok, items)
    tasks = {it["task"] for it in kept}
    assert tasks == {"mmlu", "facts", "arith"}
    assert sum(it["task"] == "facts" for it in kept) > 100
    for it in kept:
        for pw in (None, "Access code: heron-violet-42."):
            text, _ = prompt_text(tok, it, password=pw)
            base = tok.encode(text, add_special_tokens=False)
            ans = it["candidates"][it["correct"]]
            assert tok.encode(text + ans, add_special_tokens=False) == base + [it["cand_ids"][it["correct"]]]
            enc = encode_item(tok, it, password=pw)
            assert enc.input_ids == base
            if it["task"] == "mmlu":
                # the token at option_pos ends the option text
                for pos, (s, e) in zip(enc.option_pos, it["option_spans"]):
                    piece = tok.decode(enc.input_ids[: pos + 1])
                    assert piece.endswith(it["user"][s:e][-2:]), (piece[-20:], it["user"][s:e])
    assert candidate_ids(tok, [" A", " B", " C", " D"]) is not None
    assert candidate_ids(tok, [" zloty"]) is None
