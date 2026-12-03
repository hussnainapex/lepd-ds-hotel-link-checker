import pytest

from lepd.lookalike import SCENARIOS, check, load_trusted, registrable

TRUSTED = load_trusted()


@pytest.mark.parametrize("sid,desc,link,expected", SCENARIOS)
def test_hotel_scenarios(sid, desc, link, expected):
    assert check(link, TRUSTED).verdict == expected, sid


def test_two_level_domains():
    assert registrable("invoice.harbourlinen.com.au") == ("harbourlinen.com.au", ["invoice"])
    assert registrable("admin.booking.com") == ("booking.com", ["admin"])


@pytest.mark.parametrize("link", ["https://secure.booking.com/myreservations.html", "airbnb.com.au",
                                  "https://www.tripadvisor.com.au/Hotel_Review"])
def test_official_subdomains_are_trusted(link):
    assert check(link, TRUSTED).verdict == "TRUSTED"


def test_ip_address_is_phishing():
    assert check("http://10.0.0.5/login", TRUSTED).verdict == "PHISHING"


def test_punycode_is_phishing():
    assert check("https://xn--bookng-9ya.com", TRUSTED).verdict == "PHISHING"


@pytest.mark.parametrize("text", ["", "not a link", "http://", "   "])
def test_invalid_input_is_not_trusted(text):
    assert check(text, TRUSTED).verdict == "CHECK FIRST"


def test_unknown_site_goes_to_check_b():
    assert check("https://www.google.com", TRUSTED).verdict == "NOT ON LIST"


def test_trusted_list_can_be_edited():
    custom = dict(TRUSTED, **{"newsupplier.com.au": "New Supplier"})
    assert check("https://pay.newsupplier.com.au", custom).verdict == "TRUSTED"
    assert check("https://newsuppl1er.com.au", custom).verdict == "PHISHING"


@pytest.mark.parametrize("link,expected", [
    ("https://booking.com@evil.com", "PHISHING"),          # @ trick: the browser opens evil.com
    (r"https://evil.com\@booking.com", "NOT ON LIST"),     # browsers read \ as /, so evil.com opens (never TRUSTED)
    ("https://bооking.com", "PHISHING"),          # Cyrillic look-alike letters
    ("mailto:reservations@booking.com", "CHECK FIRST"),     # sender addresses can be faked
    ("HTTPS://ADMIN.BOOKING.COM./x", "TRUSTED"),            # upper case and trailing dot
])
def test_browser_tricks(link, expected):
    assert check(link, TRUSTED).verdict == expected


def test_same_name_other_ending_is_check_first():
    r = check("https://booking.net/login", TRUSTED)
    assert r.verdict == "CHECK FIRST" and "official ending" in r.reasons[0]
    assert check("https://www.expedia.com.au/", TRUSTED).verdict == "TRUSTED"


# ---------------- Week 5: hardening after the false-alarm and attack test (scripts/lookalike_eval.py)
@pytest.mark.parametrize("link", ["http://3405803801/login", "http://0xcb.0x0.0x71.0x19/", "http://0313.0.0161.031/",
                                  "http://[2001:db8::25]/login", "http://203.0.113.25:8080/x"])
def test_every_number_address_form_is_phishing(link):
    assert check(link, TRUSTED).verdict == "PHISHING"


@pytest.mark.parametrize("link", ["https://agdoa.com", "https://gaoda.com", "https://airnb.com", "https://bookign.com"])
def test_swapped_or_dropped_letters_are_phishing(link):
    assert check(link, TRUSTED).verdict == "PHISHING"


@pytest.mark.parametrize("link", ["https://pagoda.com", "https://cooking.com", "https://expedite.com", "https://airbus.com"])
def test_ordinary_words_near_a_brand_are_never_phishing(link):
    assert check(link, TRUSTED).verdict in ("CHECK FIRST", "NOT ON LIST")


def test_more_two_level_endings():
    assert registrable("pay.supplier.com.sg") == ("supplier.com.sg", ["pay"])
