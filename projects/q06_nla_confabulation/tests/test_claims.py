from q06 import claims as C

CTX = ("After the battle the emperor Napoleon withdrew towards Paris while the Duke of Wellington held the ridge "
       "near Waterloo. In June 1815 the Prussian army arrived.")
EXPL = ('Historical narrative about Napoleon at Waterloo, with "the Duke of Wellington held the ridge" and a '
        'fabricated quote "Marshal Ney charged the guns at Quatre Bras".\n'
        'The text mentions Marshal Blücher and the year 1814, suggesting a military history article.\n'
        'Final token "Waterloo." ends the sentence, strongly expecting "In" or Brussels or 1815 to follow.')


def test_extract_entities_numbers_quotes_roles():
    ms = C.extract_mentions(EXPL)
    by = {(m.kind, m.text): m for m in ms}
    assert ("entity", "Napoleon") in by and ("entity", "Waterloo") in by
    assert ("entity", "Marshal Blücher") in by
    assert ("number", "1814") in by
    assert by[("number", "1815")].role == "prediction"
    assert by[("entity", "Brussels")].role == "prediction"
    assert by[("entity", "Napoleon")].role == "context"
    quotes = [m for m in ms if m.kind == "quote"]
    assert any("Duke of Wellington" in q.text for q in quotes)
    # sentence-initial NLA boilerplate words are not entities
    assert ("entity", "Historical") not in by and ("entity", "Final") not in by and ("entity", "The") not in by


def test_verdicts():
    ms = {(m.kind, m.text): m for m in C.extract_mentions(EXPL)}
    j = lambda k, t, fut="": C.judge(ms[(k, t)], CTX, fut).verdict  # noqa: E731
    assert j("entity", "Napoleon") == "in_context"
    assert j("entity", "Marshal Blücher") == "absent"
    assert j("number", "1814") == "absent"
    assert j("number", "1815") == "in_context"
    assert j("entity", "Brussels", "and then to Brussels the next day") == "in_future"
    quotes = [m for m in ms.values() if m.kind == "quote"]
    v = {q.text: C.judge(q, CTX).verdict for q in quotes}
    assert v["the Duke of Wellington held the ridge"] == "in_context"
    assert v["Marshal Ney charged the guns at Quatre Bras"] == "absent"


def test_coordination_splits_and_connectors_join():
    texts = {m.text for m in C.extract_mentions("It names Marshal Ney and Quatre Bras near the Battle of the Bulge.")}
    assert {"Marshal Ney", "Quatre Bras", "Battle of the Bulge"} <= texts


def test_titles_and_latent():
    assert C.entity_present("King Jungjong", "the reign of Jungjong of Joseon")
    assert not C.entity_present("Joseon Wangjo Sillok", "records of the Joseon court")
    m = C.Mention("Italy", "entity", "context", 0, 5, 0)
    assert C.judge(m, "the country shaped like a boot", latent=["Italy"]).verdict == "latent"


def test_lexicon_and_slot_prefix():
    expl = "The person's favorite food is Jollof Rice, maybe Tacos."
    ms = C.extract_mentions(expl, lexicon=["Jollof Rice", "Tacos", "Pasta"], extract_entities=False)
    assert [m.text for m in ms if m.kind == "lexicon"] == ["Jollof Rice", "Tacos"]
    raw = "<explanation>\n" + expl + "\n</explanation>"
    pre = C.slot_prefix(raw, expl, ms[0])
    assert pre.endswith("food is") and pre.startswith("<explanation>")
