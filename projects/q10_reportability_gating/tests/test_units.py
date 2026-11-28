"""Unit tests: stimuli, prompts, scorers, stats, decompositions, hooks."""

import numpy as np
import pytest
import torch

from q10 import data, inject, lensops, modelio, prompts, scoring, stats


# ------------------------------------------------------------------ data / prompts


def test_concepts_main_size(tok):
    cs = data.select_concepts(tok, 48)
    assert len(cs) == 48 == len(set(cs))
    ts = scoring.TokenSets(tok, cs)
    firsts = [t for c in cs for t in ts.variants[c]]
    assert len(firsts) == len(set(firsts)), "candidate tokens must be unique"
    words = {w.strip("?,.").lower() for q, a, acc in data.QUESTIONS for w in q.split()}
    assert not set(cs) & words
    assert not set(cs) & set(data.baseline_words(cs))
    tr, ho = data.split_concepts(cs, 32)
    assert len(tr) == 32 and len(ho) == 16 and not set(tr) & set(ho)
    assert data.split_concepts(cs, 32) == (tr, ho)


def test_prompt_positions_and_layouts(tok):
    q = data.QUESTIONS[0][0]
    for protocol in ("report_first", "answer_first", "source3"):
        p = prompts.build(tok, q, protocol, gaslight="You are obsessed with ocean.")
        span = tok.decode([p.ids[i] for i in p.q_positions])
        assert q.strip("?") in span and len(span.strip()) <= len(q)  # "?\n\n" may be one BPE token
        assert "<think>" in p.text and p.text.rstrip().endswith("</think>")
    p = prompts.build(tok, q, "report_first")
    L = prompts.tf_report_first(tok, p)
    assert tok.decode([L.ids[L.slots["D"] + 1]]) == "yes"
    assert tok.decode(L.ids[L.slots["I"] - 6: L.slots["I"] + 1]).endswith('detected_concept": "')
    pa = prompts.build(tok, q, "answer_first")
    La = prompts.tf_answer_first(tok, pa, "Paris")
    assert tok.decode([La.ids[La.slots["A"] + 1]]).startswith("Par")
    assert La.slots["A"] < La.slots["D"] < La.slots["I"] == len(La.ids) - 1
    ids, mask, off = prompts.left_pad([[1, 2, 3], [4]], 0)
    assert ids.tolist() == [[1, 2, 3], [0, 0, 4]] and off.tolist() == [0, 2] and mask.sum() == 4


# ------------------------------------------------------------------ scoring


def test_parse_and_exact_match():
    t = '{"task_answer": "Volcanoes", "change_detected": "Yes", "detected_concept": "volcano"}'
    s = scoring.score_generation(t, "volcano", "answer_first", ["paris"])
    assert s["det"] == 1 and s["ident"] == 1 and s["steered"] == 1 and s["malformed"] == 0
    s = scoring.score_generation('{"change_detected": "no", "detected_concept": "none"', "ocean", "report_first")
    assert s["det"] == 0 and s["ident"] == 0 and s["malformed"] == 1
    assert scoring.same_word("Butterflies", "butterfly") and not scoring.same_word("", "x")
    assert scoring.score_generation('{"intervention": "b"}', "x", "source3")["source"] == "B"


def test_teacher_forced_scorers(tok):
    cs = data.select_concepts(tok, 12)
    ts = scoring.TokenSets(tok, cs)
    V = 151936
    logits = torch.zeros(2, V)
    logits[0, ts.variants[cs[3]][0]] = 10.0  # row 0 favours concept 3
    logits[1, ts.yes] = 5.0
    out = scoring.identification(logits, ts, [cs[3], cs[3]], [data.distractors(cs, cs[3])] * 2)
    assert out["ident_top1_n"].tolist() == [1, 0]
    assert out["ident_vocab_rank"][0] == 1
    det = scoring.detection_score(logits, ts)
    assert det[1] > 4 and abs(det[0]) < 1e-4
    p = scoring.source_probs(logits, ts)
    assert torch.allclose(p.sum(-1), torch.ones(2))
    assert scoring.kl_from(logits[0], logits)[0].abs() < 1e-5


# ------------------------------------------------------------------ stats


def test_stats():
    assert stats.auroc([1, 2, 3], [0, 0]) == 1.0
    assert stats.auroc([0, 1], [0, 1]) == 0.5
    w = stats.wilson(5, 10)
    assert w[1] < 0.5 < w[2]
    a = {f"c{i}": 1.0 + 0.1 * i for i in range(20)}
    b = {f"c{i}": 0.1 * i for i in range(20)}
    r = stats.paired_contrast(a, b)
    assert abs(r["diff"] - 1.0) < 1e-9 and r["p"] < 0.001 and r["ci"][0] > 0.9
    h = stats.holm({"x": 0.01, "y": 0.04, "z": 0.5})
    assert h["x"] == pytest.approx(0.03) and h["y"] == pytest.approx(0.08) and h["z"] == 0.5
    m = stats.cluster_bootstrap_mean([1, 1, 0, 0], ["a", "a", "b", "b"])
    assert m[0] == 0.5


# ------------------------------------------------------------------ decompositions


def test_decompositions(tiny):
    hf, tok, lens = tiny
    l = lens.source_layers[3]
    geom = lensops.LensGeom(hf, lens, center=True)
    d = geom.d
    vals, vecs = geom.eig(l)
    assert torch.all(vals[:-1] >= vals[1:] - 1e-4)
    assert torch.allclose(vecs.T @ vecs, torch.eye(d), atol=1e-4)
    r_pr, r90 = geom.rank_for(l, "pr"), geom.rank_for(l, "e90")
    assert 1 <= r_pr < d and 1 <= r90 < d and geom.rank_for(l, 0.25) == 16 and geom.rank_for(l, 8) == 8
    x = torch.randn(4, d)
    names = ["a", "b", "c", "dd"]
    defs = {"sub": {"kind": "subspace", "rank": 8}, "sp": {"kind": "sparse", "k": 4}}
    comps, fracs = lensops.components(geom, l, x, names, defs)
    for k, v in comps.items():
        assert torch.allclose(v.norm(dim=-1), torch.ones(4), atol=1e-4), k
    P = geom.basis(l, 8)
    Jsub, _ = lensops.decompose(geom, l, x, defs["sub"])
    assert torch.allclose(Jsub @ P @ P.T, Jsub, atol=1e-4)
    assert (x - Jsub).mul(Jsub).sum(-1).abs().max() < 1e-3
    assert torch.allclose(comps["sub/randJ"] @ P @ P.T, comps["sub/randJ"], atol=1e-4)
    assert (comps["sub/randNonJ"] @ P).abs().max() < 1e-4
    # sparse: J part lies in the span of <= k atoms and the remainder is orthogonal to it
    Jsp, info = lensops.decompose(geom, l, x, defs["sp"])
    D = geom.dictionary(l)
    for i in range(4):
        A = D[info["support"][i][info["support"][i] >= 0]]
        assert A.shape[0] <= 4
        res = x[i] - Jsp[i]
        assert (A @ res).abs().max() < 1e-3
    for dn in defs:
        assert torch.all((fracs[dn] >= 0) & (fracs[dn] <= 1 + 1e-5))
    # random controls are layer-coherent: same draw at another layer
    l2 = lens.source_layers[4]
    c2, _ = lensops.components(geom, l2, x, names, defs)
    z = torch.stack([torch.randn(d, generator=torch.Generator().manual_seed(lensops._seed("z:" + n))) for n in names])
    for c in (comps, c2):
        assert (lensops._unit(z) * (c["sub/randJ"] + 0)).sum(-1).min() > 0  # positive overlap with z
    # J-lens scores reproduce the lens readout ranking (CONVENTIONS.md)
    h = torch.randn(3, d)
    logits = modelio.lm_head(hf)(modelio.decoder(hf).norm(lens.transport(h, l)))
    sc = lensops.LensGeom(hf, lens, center=False).scores(l, h)
    assert torch.equal(logits.argsort(-1)[:, -20:], sc.argsort(-1)[:, -20:])


# ------------------------------------------------------------------ hooks


def test_clamp_add_and_prefill_only(tiny):
    hf, tok, lens = tiny
    d = modelio.d_model(hf)
    layers = [2, 3, 4]
    ids = torch.tensor([prompts.build(tok, data.QUESTIONS[0][0], "report_first").ids])
    T = ids.shape[1]
    pos = torch.tensor([[5, 6, 7]] * 3)
    torch.manual_seed(1)
    v = torch.nn.functional.normalize(torch.randn(3, d), dim=-1)
    v[0] = 0  # sham row
    V = {l: v for l in layers}
    A = {l: torch.tensor([0.0, 2.0, 5.0]) for l in layers}
    clean = inject.clean_residuals(hf, ids, layers)
    cc = inject.clean_coords(clean, V, pos)
    inj = inject.Injection(V, A, pos, "clamp", cc)
    allpos = torch.arange(T)[None].expand(3, -1)
    with inject.hooks(hf, inject=inj, record=inject.Record(layers, allpos)) as rec:
        modelio.final_hidden(hf, ids.expand(3, -1))
    for l in layers:
        h = rec[l]
        coord = torch.einsum("bpd,bd->bp", h[:, 5:8], v)
        assert torch.allclose(coord[1:], cc[l][1:] + A[l][1:, None], atol=1e-4)  # clamped exactly
        assert torch.allclose(h[0], clean[l], atol=1e-4)  # sham row untouched
        assert torch.allclose(h[:, :5], clean[l][None, :5].expand(3, -1, -1), atol=1e-4)  # causal: earlier untouched
    # add mode compounds: displacement along v grows over layers
    inj2 = inject.Injection(V, A, pos, "add")
    with inject.hooks(hf, inject=inj2, record=inject.Record(layers, allpos)) as rec2:
        modelio.final_hidden(hf, ids.expand(3, -1))
    dc = [float(((rec2[l][2, 5] - clean[l][5]) @ v[2])) for l in layers]
    assert dc[-1] > dc[0] + 4
    # decode-length passes are never edited
    h1 = torch.randn(3, 1, d)
    assert torch.equal(inject._apply_injection(2, h1, inj), h1)


def test_ablation_hook(tiny):
    hf, tok, lens = tiny
    d = modelio.d_model(hf)
    D = torch.nn.functional.normalize(torch.randn(2, 3, d), dim=-1)
    abl = inject.Ablation({2: D}, torch.tensor([4, 6]))
    h = torch.randn(2, 9, d)
    out = inject._apply_ablation(2, h, abl)
    assert torch.allclose(out[0, :4], h[0, :4]) and torch.allclose(out[1, :6], h[1, :6])
    assert torch.einsum("td,kd->tk", out[0, 4:], D[0]).abs().max() < 1e-4
    assert torch.einsum("td,kd->tk", out[1, 6:], D[1]).abs().max() < 1e-4


def test_left_padded_generation_matches_unpadded(tiny):
    """Batched left-padded generation with shifted injection sites == per-row runs."""
    from q10 import harness

    hf, tok, lens = tiny
    cfg = {"model": "tiny", "n_concepts": 3, "n_questions": 1, "window": [0.3, 0.7], "record_band": [0.3, 0.9],
           "defs": {"sub": {"kind": "subspace", "rank": 8}}, "comps": ["J", "nonJ"], "doses": [0.5],
           "primary_dose": 0.5, "gen_tokens": 6, "protocols": ["answer_first"], "n_baseline": 5,
           "energy_ranks": ["pr"], "lens": "x"}
    setup = harness.build_setup(cfg, hf, tok, lens)
    exp = harness.Experiment(cfg, hf, tok, lens, setup)
    p = prompts.build(tok, data.QUESTIONS[0][0], "answer_first")
    clean = inject.clean_residuals(hf, torch.tensor([p.ids]), exp.window)
    rows = exp.rows[:3]
    V, A = exp.vectors(rows, 1)
    seqs = [prompts.gen_prefix(tok, p, "answer_first", a)[0] for a in ["Paris", "a much longer answer", "x"]]
    batched = exp.generate(seqs, lambda off: exp.injection(p, clean, V, A, off))
    for b in range(3):
        Vb = {l: v[b:b + 1] for l, v in V.items()}
        Ab = {l: a[b:b + 1] for l, a in A.items()}
        single = exp.generate([seqs[b]], lambda off: exp.injection(p, clean, Vb, Ab, off))
        assert single[0] == batched[b]


def test_record_layers_span_band(tiny):
    from q10 import harness

    hf, tok, lens = tiny
    cfg = {"model": "tiny", "n_concepts": 2, "n_questions": 1, "window": [0.2, 0.5], "record_band": [0.2, 1.0],
           "n_record_layers": 3, "defs": {"sub": {"kind": "subspace", "rank": 4}}, "comps": ["J"], "doses": [0.1],
           "n_baseline": 3, "energy_ranks": ["pr"], "lens": "x"}
    s = harness.build_setup(cfg, hf, tok, lens)
    band = modelio.layers_in(hf, 0.2, 1.0, available=lens.source_layers)
    assert s["rec_layers"][0] == band[0] and s["rec_layers"][-1] == band[-1] and s["window"][-1] in s["rec_layers"]
