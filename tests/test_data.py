import pytest

from lepd.data import RAW, clean, load, profile

pytestmark = pytest.mark.skipif(not RAW.exists(), reason="dataset not downloaded (see data/README.md)")


def test_profile_matches_week1_evidence():
    p = profile(load())
    assert p["rows"] == 11055 and p["missing_values"] == 0
    assert p["unique_rows"] == 5849 and p["clean_rows (unique, no conflicts)"] == 5721


def test_clean_has_no_duplicates_or_conflicts():
    d = clean(load())
    feats = [c for c in d.columns if c != "Result"]
    assert not d.duplicated().any()
    assert d.groupby(feats)["Result"].nunique().max() == 1
