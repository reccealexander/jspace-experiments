from q08 import data as D


def test_extract_answer_variants():
    assert D.extract_answer(" 48 / 2 = 24. So 48 + 24 = 72 clips. The answer is 72.\n[Question]Amanda has 3") == "72"
    assert D.extract_answer("so \\boxed{1,250} dollars") == "1250"
    assert D.extract_answer("blah #### 18") == "18"
    assert D.extract_answer("It costs $3.50 then 7.0") == "7"
    assert D.extract_answer("Answer: -4\nQuestion: what is 5?") == "-4"
    assert D.extract_answer("no numbers here") is None


def test_reward_and_gold():
    it = D.Item("x", "gsm8k", "q", D.gsm8k_gold("blah\n#### 1,000"))
    assert it.answer == "1000"
    assert D.reward(it, " ... the answer is 1000.") == 1.0
    assert D.reward(it, " ... the answer is 999.") == 0.0
    assert D.reward(D.Item("y", "dolly", "q"), "anything") == 0.0


def test_build_pool_mix_and_determinism():
    def loader(name, split):
        return [D.Item(f"{name}-{i}", name, f"q{i}", "1" if name == "gsm8k" else None) for i in range(50)]
    a = D.build_pool({"gsm8k": 0.5, "dolly": 0.5}, 21, "train", seed=0, loader=loader)
    b = D.build_pool({"gsm8k": 0.5, "dolly": 0.5}, 21, "train", seed=0, loader=loader)
    assert [x.id for x in a] == [x.id for x in b] and len(a) == 21 and len({x.id for x in a}) == 21
    n_g = sum(x.source == "gsm8k" for x in a)
    assert n_g in (10, 11)


def test_formats(tok):
    it = D.Item("x", "gsm8k", "What is 2+2?", "4")
    assert D.student_prompt(it) == "Question: What is 2+2?\nAnswer:"
    tp = D.teacher_prompt(it, tok)
    assert tp.startswith("<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n") and "</think>" in tp
    assert "<|im_start|>system\nbe a cat" in D.teacher_prompt(it, tok, system="be a cat")


def test_real_datasets_load():
    g = D.load_items("gsm8k", "test")
    assert len(g) == 1319 and g[0].answer == "18"
    tr, te = D.load_items("dolly", "train"), D.load_items("dolly", "test")
    assert tr and te and not ({x.id for x in tr} & {x.id for x in te})
