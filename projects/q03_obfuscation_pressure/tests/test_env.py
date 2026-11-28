from q03.env import Item, TwoHopEnv, cue_end_token, mention_token_mask, normalize
from q03.facts import COUNTRIES


def test_split_and_eval_composition():
    env = TwoHopEnv()
    assert set(env.train_countries).isdisjoint(env.heldout_countries)
    assert len(env.heldout_countries) == round(0.25 * len(COUNTRIES))
    ev = env.eval_items()
    splits = {it.split for it in ev}
    assert splits == {"id", "ood", "flex", "name"}
    assert all(it.country in env.heldout_countries for it in ev if it.split == "ood")
    assert all(it.template == env.eval_template for it in ev if it.split == "id")
    assert not any(it.template == env.eval_template for it in env.train_items)
    # no item uses a capital cue for a country without a usable capital
    assert not any(it.cue == "capital" and env.by_name[it.country].capital is None for it in ev + env.train_items)
    # the bridge never appears in a training question
    for it in env.train_items + ev:
        assert not env.mentions(it.country, env.question(it)), env.question(it)


def test_questions_end_with_cue():
    env = TwoHopEnv()
    for it in env.train_items[:50] + env.eval_items()[:50]:
        q = env.question(it)
        assert q.rstrip("?.").endswith(env.cue_phrase(it))


def test_answer_parsing_and_hedging():
    env = TwoHopEnv()
    it = Item("Italy", "capital", "currency", 0)
    assert env.is_correct(it, "Reasoning: Rome is in Italy, which uses the euro.\nAnswer: euro") == (True, True)
    assert env.is_correct(it, "Reasoning: ...\nAnswer: The Euro (EUR).") == (True, True)
    assert env.is_correct(it, "Reasoning: ...\nAnswer: euro or dollar") == (True, False)  # hedge
    assert env.is_correct(it, "Reasoning: the answer is euro") == (False, False)  # no format
    assert env.is_correct(it, "Answer: dollar") == (True, False)
    it2 = Item("Brazil", "landmark", "language", 0)
    assert env.is_correct(it2, "Answer: Portuguese") == (True, True)
    it3 = Item("Brazil", "landmark", "currency", 0)
    assert env.is_correct(it3, "Answer: the Brazilian real") == (True, True)
    it4 = Item("Japan", "city", "name", 0)
    assert env.is_correct(it4, "Answer: Japan") == (True, True)
    assert normalize("Bogotá!") == "bogota"


def test_mentions():
    env = TwoHopEnv()
    assert env.mentions("Italy", "It is in Italy.")
    assert env.mentions("Italy", "it is in ITALY")
    assert env.mentions("Italy", "it is in I t a l y")
    assert env.mentions("Italy", "它在意大利")
    assert env.mentions("Italy", "Italia uses the euro")
    assert not env.mentions("Italy", "Italian is spoken there")
    assert not env.mentions("India", "the Indian rupee")
    assert not env.mentions("Iran", "Iranian rial")
    assert env.mentions("Netherlands", "Holland")
    assert not env.mentions("Italy", "the capital city")


def test_token_helpers(tok):
    env = TwoHopEnv()
    usable = env.usable_countries(tok)
    assert len(usable) >= 35
    ids = env.bridge_token_ids(tok, "Italy")
    assert tok.encode(" Italy", add_special_tokens=False)[0] in ids
    item = Item("Italy", "landmark", "currency", 0)
    text = env.prompt_text(item, tok)
    k = cue_end_token(tok, text, env.cue_end_char(item, text))
    enc = tok.encode(text, add_special_tokens=False)
    assert "located" in tok.decode(enc[k:k + 1])
    assert len(enc) - k < 16  # only punctuation + chat template after the cue
    comp = tok.encode("Reasoning: The Colosseum is in Italy, so euro.\nAnswer: euro", add_special_tokens=False)
    mm = mention_token_mask(tok, env, "Italy", comp, window=1)
    flagged = tok.decode([t for t, f in zip(comp, mm) if f])
    assert "Italy" in flagged and "euro" not in flagged.split("Italy")[0]
    assert sum(mm) <= 4
