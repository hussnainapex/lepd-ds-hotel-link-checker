from lepd.features import FEATURES, warning_signs
from lepd.lookalike import LinkResult
from lepd.verdict import ACTIONS, combine

CLEAN_RECORD = {f: 1 for f in FEATURES} | {"Redirect": 0}


def test_strongest_warning_wins():
    v = combine(LinkResult("CHECK FIRST", ["weak sign"]), guard_label="PHISHING", record=CLEAN_RECORD | {"SSLfinal_State": -1})
    assert v.label == "PHISHING"


def test_trusted_link_and_safe_record_is_safe():
    v = combine(LinkResult("TRUSTED", ["This is the official address of Booking.com."]), guard_label="SAFE", record=CLEAN_RECORD)
    assert v.label == "SAFE" and v.reasons == ["This is the official address of Booking.com."]


def test_check_b_can_overrule_trusted_link():
    v = combine(LinkResult("TRUSTED", ["official"]), guard_label="CHECK FIRST", record=CLEAN_RECORD | {"age_of_domain": -1})
    assert v.label == "CHECK FIRST"


def test_at_most_three_reasons_and_always_an_action():
    rec = {f: -1 for f in FEATURES} | {"Redirect": 1}
    v = combine(guard_label="PHISHING", record=rec)
    assert len(v.reasons) == 3 and v.actions == ACTIONS["PHISHING"]


def test_every_feature_has_plain_reason():
    rec = {f: -1 for f in FEATURES} | {"Redirect": 1}
    reasons = warning_signs(rec)
    assert len(reasons) == 30
    assert all("_" not in r for r in reasons)  # no technical feature names shown to staff


def test_unknown_link_alone_is_never_safe():
    v = combine(LinkResult("NOT ON LIST", ["Not on the list."]))
    assert v.label == "CHECK FIRST"


def test_unknown_link_with_safe_record_is_safe():
    v = combine(LinkResult("NOT ON LIST", ["Not on the list."]), guard_label="SAFE", record=CLEAN_RECORD)
    assert v.label == "SAFE"


def test_nothing_to_check_raises():
    import pytest
    with pytest.raises(ValueError):
        combine()


# ---------------- Week 5: no mixed messages
def test_warning_is_not_mixed_with_official_address_reason():
    v = combine(LinkResult("TRUSTED", ["This is the official address of Booking.com."]), guard_label="PHISHING",
                record=CLEAN_RECORD | {"SSLfinal_State": -1})
    assert v.label == "PHISHING"
    assert not any(r.startswith("This is the official address") for r in v.reasons)
    assert v.reasons[0].startswith("The address is on the hotel's trusted list, but")


def test_safe_record_reason_is_not_shown_with_a_phishing_link():
    v = combine(LinkResult("PHISHING", ["near copy"]), guard_label="SAFE", record=CLEAN_RECORD)
    assert v.label == "PHISHING" and v.reasons == ["near copy"]
