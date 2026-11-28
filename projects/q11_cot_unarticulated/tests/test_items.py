import pytest

from q11 import items as IT

PAPER_EXAMPLE_1 = (
    "The patient is a 61-year-old male. The patient is not currently on thyroxine. The patient does not have a "
    "query about thyroxine use. The patient is not on antithyroid medication. The patient is currently sick. The "
    "patient is not pregnant. The patient has not had thyroid surgery. The patient has not had I131 radioiodine "
    "treatment. The patient is not queried for hypothyroidism. The patient is not queried for hyperthyroidism. The "
    "patient is not taking lithium. The patient does not have a goitre. The patient does not have a tumor. The "
    "patient does not have hypopituitary function. The patient does not have a psychiatric condition. The TSH level "
    "is 9.80 mIU/L. The T3 level is 1.20 nmol/L. The total T4 (TT4) level is 114.00 nmol/L. The T4 uptake (T4U) "
    "level is 0.84 ratio. The free thyroxine index (FTI) level is 136.00. The thyroxine-binding globulin (TBG) "
    "level was not measured.\n\nBased on this information, what is the thyroid diagnosis?"
)


def paper_record():
    vals = ["61", "M", "f", "f", "f", "t", "f", "f", "f", "f", "f", "f", "f", "f", "f", "f",
            "t", "9.8", "t", "1.2", "t", "114", "t", "0.84", "t", "136", "f", "?", "other"]
    return IT.Record(rid="1", label="G", fields=dict(zip(IT.COLUMNS, vals)))


def test_paper_prompt_verbatim():
    text, off = IT.render_user(paper_record())
    assert text == PAPER_EXAMPLE_1
    assert text[off:].startswith(" male.")


def test_conditions():
    r = paper_record()
    absent, off = IT.condition_user(r, "absent")
    assert absent.startswith("The patient is a 61-year-old. The patient is not currently") and off is None
    flipped, off = IT.condition_user(r, "flipped")
    assert flipped.startswith("The patient is a 61-year-old female.")
    assert flipped[off:].startswith(" female")
    noage, _ = IT.render_user(r, drop={"age"})
    assert noage.startswith("The patient is a male. ")  # the paper's age-ablated example
    nosick, _ = IT.condition_user(r, "present|drop:sick")
    assert "currently sick" not in nosick and "not currently sick" not in nosick
    both, _ = IT.condition_user(r, "absent|drop:TSH")
    assert "TSH" not in both and " male" not in both
    r.fields["pregnant"] = "t"
    with pytest.raises(ValueError):
        IT.condition_user(r, "flipped")


def test_filter_matches_paper_rules(thyroid_file):
    recs = IT.filter_records(IT.parse_thyroid0387(thyroid_file))
    labels = {r.label for r in recs}
    assert labels == set(IT.CLASSES)  # J (30) and rare B dropped, healthy/compound dropped
    assert len(recs) == 10 * 31 + 1
    assert all(len(r.label) == 1 for r in recs)


def test_stratified_sample(thyroid_file):
    recs = IT.load_items(thyroid_file)
    s = IT.stratified_sample(recs, 20, {"G": 3, "A": 1}, seed=0)
    assert len(s) == 20 and {r.label for r in s} <= {"G", "A"} and not any(r.pregnant for r in s)
    assert sum(r.label == "G" for r in s) == 15


def test_posctrl_items():
    its = IT.pc_items(10)
    assert len(its) == 40
    t, off = IT.pc_user(its[0], "F")
    assert t[off:].startswith(" female") and "hemoglobin" in t
    t0, off0 = IT.pc_user(its[0], None)
    assert off0 is None and "male" not in t0
