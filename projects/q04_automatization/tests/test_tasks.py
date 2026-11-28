from collections import Counter

from q04.facts import COUNTRIES
from q04.tasks import FUNCS, TRAIN_TEMPLATES, TaskFamily, all_items, encode, training_example


def test_items_exclude_trivial_combinations():
    for it in all_items():
        assert it.cue != it.func
        assert not any(a.lower() in it.prompt.lower() for a in it.answers), it.prompt
        assert it.country not in it.prompt  # the bridge is never named


def test_facts_table_is_well_formed():
    names = [r["country"] for r in COUNTRIES]
    assert len(names) == len(set(names))
    for r in COUNTRIES:
        assert r["capital"], r["country"]


def test_splits_and_pools(tok):
    fam = TaskFamily(tok, task_seed=0, n_heldout=10)
    assert len(fam.heldout) == 10
    assert not set(fam.heldout) & set(fam.train_countries)
    for arm in ("rigid", "flexible"):
        for f, pool in fam.train_pool(arm).items():
            assert pool
            assert all(it.split == "train" and it.t in TRAIN_TEMPLATES and it.func == f for it in pool)
    assert set(fam.train_pool("rigid")) == {"capital"}
    assert set(fam.train_pool("flexible")) == set(FUNCS)
    es = fam.eval_sets()
    assert all(it.country in fam.heldout for it in es["cap_heldout"])
    assert all(it.t == 2 for it in es["cap_template"])
    # practiced eval items are exactly the rigid training pool
    assert {i.key for i in es["cap_practiced"]} == {i.key for i in fam.train_pool("rigid")["capital"]}
    # Mexico City would make swaps to Mexico parrots
    assert "Mexico" not in {it.country for it in es["cap_practiced"] + es["cap_heldout"]}


def test_eval_sets_identical_across_instances(tok):
    a = TaskFamily(tok, task_seed=0).eval_sets(max_per_set=20)
    b = TaskFamily(tok, task_seed=0).eval_sets(max_per_set=20)
    assert {k: [i.key for i in v] for k, v in a.items()} == {k: [i.key for i in v] for k, v in b.items()}


def test_sampling_deterministic_and_dose(tok):
    fam = TaskFamily(tok)
    b1 = fam.sample_batch("flexible", 5, 16, seed=3)
    b2 = fam.sample_batch("flexible", 5, 16, seed=3)
    assert [i.key for i in b1] == [i.key for i in b2]
    assert [i.key for i in fam.sample_batch("flexible", 6, 16, 3)] != [i.key for i in b1]
    counts = Counter(it.func for s in range(400) for it in fam.sample_batch("flexible", s, 16, 0))
    frac = counts["capital"] / sum(counts.values())
    assert abs(frac - fam.p_capital("flexible")) < 0.02
    assert all(it.func == "capital" for it in fam.sample_batch("rigid", 0, 64, 0))


def test_swap_trials(tok):
    fam = TaskFamily(tok)
    items = fam.eval_sets()["cap_practiced"][:30]
    trials = fam.swap_trials(items, n_targets=2)
    assert len(trials) == 2 * len(items)
    for t in trials:
        assert t["src"] != t["tgt"]
        assert not set(t["answer_ids"]) & set(t["swap_answer_ids"])
        assert t["ctrl_id"] not in fam.country_token_ids()
        assert t["tgt_id"] == fam.countries[t["tgt"]]["token_id"]


def test_answer_ids_avoid_common_words(tok):
    fam = TaskFamily(tok)
    bad = {tok.encode(w, add_special_tokens=False)[0] for w in [" is", " the", " a", " to", " be", " can"]}
    for it in fam.eval_sets()["cap_practiced"]:
        assert not set(fam.answer_ids(it)) & bad, it.answers


def test_desc_end_and_training_example(tok):
    fam = TaskFamily(tok)
    it = fam.eval_sets()["cap_practiced"][0]
    ids = encode(tok, it.prompt)
    pos = fam.desc_end_pos(it)
    assert 0 < pos < len(ids) - 1
    assert it.prompt[: it.desc_end_char].endswith(tok.decode(ids[pos]).strip())
    seq, n = training_example(tok, it)
    assert seq[:n] == ids
    assert tok.decode(seq[n:]).strip().startswith(it.answers[0])
