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
