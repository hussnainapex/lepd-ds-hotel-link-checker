"""Check A: lookalike link check against the hotel's trusted list (objective P1).
Uses only the text of the link: no internet access, no WHOIS lookup and no page download."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
TRUSTED_FILE = ROOT / "config" / "trusted_list.json"

TWO_LEVEL = {"com.au", "net.au", "org.au", "edu.au", "gov.au", "co.uk", "org.uk", "ac.uk", "co.nz"}
HOMOGLYPH = [("rn", "m"), ("vv", "w"), ("0", "o"), ("1", "l"), ("q", "g"), ("5", "s")]
IP_HOST = re.compile(r"\d{1,3}(\.\d{1,3}){3}")
VALID_HOST = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")


@dataclass
class LinkResult:
    verdict: str                      # TRUSTED, PHISHING, CHECK FIRST or NOT ON LIST
    reasons: list = field(default_factory=list)
    host: str = ""
    domain: str = ""


def load_trusted(path: Path = TRUSTED_FILE) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k.lower().strip(): v for k, v in data.items() if not k.startswith("_")}


def registrable(host: str):
    """Split a host into its registrable domain (e.g. booking.com, harbourlinen.com.au) and the parts in front."""
    parts = [p for p in host.split(".") if p]
    n = 3 if ".".join(parts[-2:]) in TWO_LEVEL and len(parts) >= 3 else 2
    return ".".join(parts[-n:]), parts[:-n]


def lev(a: str, b: str) -> int:
    """Levenshtein edit distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalise(s: str) -> str:
    for a, b in HOMOGLYPH:
        s = s.replace(a, b)
    return s


def parse_host(link: str) -> tuple[str, str]:
    """Return (host, part before @) the way a browser reads a web link."""
    link = link.strip().replace("\\", "/")              # browsers read \ as / in http(s) links
    url = link if re.match(r"(?i)https?://", link) else "http://" + link
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return "", ""
    user = parts.netloc.rpartition("@")[0].lower()
    host = host.rstrip(".")
    if host and not host.isascii():                      # look-alike letters -> punycode, so the xn-- rule fires
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return "", ""
    host = host.lower()
    return (host, user) if len(host) <= 253 and VALID_HOST.fullmatch(host) else ("", "")


def check(link: str, trusted: dict | None = None) -> LinkResult:
    """PHISHING = strong lookalike sign, CHECK FIRST = weaker sign, TRUSTED = official address on the list,
    NOT ON LIST = no rule fired (Check B decides)."""
    trusted = trusted if trusted is not None else load_trusted()
    host, user = parse_host(link)
    if not host:
        return LinkResult("CHECK FIRST", ["The text is not a valid web link."])
    if IP_HOST.fullmatch(host):
        return LinkResult("PHISHING", ["The link opens a number address (IP address) instead of a website name."], host, host)
    dom, subs = registrable(host)
    prefix = ".".join(subs)
    strong, weak = [], []
    if user:
        fake = [n for t, n in trusted.items() if t.split(".")[0] in user]
        (strong if fake else weak).append(
            f"The link contains an @ sign: the browser ignores the part before it and opens {host}"
            + (f", not {fake[0]}." if fake else "."))
    if "xn--" in host:
        strong.append("The address uses look-alike foreign letters (punycode).")
    if dom in trusted and not strong and not weak:
        return LinkResult("TRUSTED", [f"This is the official address of {trusted[dom]}."], host, dom)
    label = dom.split(".")[0]
    for t, name in trusted.items():
        b = t.split(".")[0]
        if dom in trusted:
            break                                        # official address, only the @ sign is a warning
        if label == b:
            weak.append(f'It uses the name "{b}" but not the official ending: the real {name} address is {t}.')
        elif t in prefix:
            strong.append(f'The real address "{t}" is placed in front of a different website ({dom}).')
        elif lev(normalise(label), normalise(b)) <= 1 or (lev(label, b) <= 2 and len(b) >= 6):
            strong.append(f'"{label}" is a near copy of "{b}" (a letter or dash changed); it is not {name}.')
        elif len(b) >= 5 and (b in label or b in prefix):
            weak.append(f'It uses the name "{b}", but it is not the official {name} address.')
    if (strong or weak) and "-" in label:
        weak.append("Extra words are joined with a dash to look official.")
    if strong:
        return LinkResult("PHISHING", strong + weak, host, dom)
    if weak:
        return LinkResult("CHECK FIRST", weak, host, dom)
    return LinkResult("NOT ON LIST", ["Not a known platform or supplier on the hotel's trusted list."], host, dom)


# The eight hotel scenarios written in the Part B proposal (Section 6.2). Used by tests and the demo.
SCENARIOS = [
    ("S1", 'Guest "complaint" email that claims to be from Booking.com', "https://booking-guestreview.com/login", "CHECK FIRST"),
    ("S2", "Extranet reminder with one letter changed", "https://admin.bookinq.com/extranet", "PHISHING"),
    ("S3", "Real brand placed in front of another domain", "https://booking.com.secure-verify.net/partner", "PHISHING"),
    ("S4", "Supplier invoice link from a near copy of the linen supplier", "https://harbour-linen.com.au/invoice/7731", "PHISHING"),
    ("S5", "Expedia payout notice on another domain", "https://expedia-payouts.info/account", "CHECK FIRST"),
    ("S6", "Booking request that opens a number address", "http://185.23.44.10/booking/login", "PHISHING"),
    ("S7", "Genuine Booking.com extranet link", "https://admin.booking.com/hotel/hoteladmin/", "TRUSTED"),
    ("S8", "Genuine Expedia Partner Central link", "https://www.expediapartnercentral.com/", "TRUSTED"),
]
