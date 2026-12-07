"""Verdict engine: combines Check A and Check B, adds plain-English reasons and the safe next step
(objectives P2, P4, P5). Rule: the strongest warning wins."""
from dataclasses import dataclass, field

from .features import warning_signs

RANK = {"SAFE": 0, "TRUSTED": 0, "NOT ON LIST": 0, "CHECK FIRST": 1, "PHISHING": 2}

# Next steps written from the Australian Cyber Security Centre guidance on phishing (cyber.gov.au).
ACTIONS = {
    "SAFE": ["You can continue, but never type a password into a page you opened from an email.",
             "If anything on the page looks different from usual, stop and ask the manager."],
    "CHECK FIRST": ["Do not log in or enter card or guest details from this link.",
                    "Open the platform from your saved bookmark or the official app and check the message there.",
                    "If you are not sure, press 'Report to IT' and ask the manager."],
    "PHISHING": ["Do not click the link again and do not enter any details.",
                 "Press 'Report to IT' so the manager and IT can warn other staff.",
                 "If you already typed a password, change it from the official site now and tell IT."],
}


@dataclass
class Verdict:
    label: str                       # SAFE, CHECK FIRST or PHISHING
    reasons: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    sources: dict = field(default_factory=dict)  # which check said what


def combine(link_result=None, guard_label: str | None = None, record: dict | None = None,
            p_phish: float | None = None, max_reasons: int = 3,
            check_b_name: str = "Check B (PhishNet-Guard)") -> Verdict:
    """link_result: Check A result (or None); guard_label: Check B verdict for a website record (or None)."""
    parts, sources = [], {}                             # (label of one check, its reasons)
    if link_result is not None:
        a = link_result.verdict
        sources["Check A (link check)"] = a
        if a == "NOT ON LIST" and guard_label is None:
            # an unknown link that only Check A could look at is never shown as SAFE
            parts.append(("CHECK FIRST", link_result.reasons + ["The website itself could not be checked, so confirm it another way first."]))
        else:
            parts.append(("SAFE" if a in ("TRUSTED", "NOT ON LIST") else a, link_result.reasons if a != "NOT ON LIST" else []))
    if guard_label is not None:
        sources[check_b_name] = guard_label + (f" (phishing score {p_phish:.2f})" if p_phish is not None else "")
        if guard_label != "SAFE":
            parts.append((guard_label, warning_signs(record) if record is not None else []))
        else:
            parts.append(("SAFE", ["The website record does not show the usual phishing warning signs."]))
    if not parts:
        raise ValueError("Nothing to check: give a link, a website record or both.")
    final = max((lab for lab, _ in parts), key=lambda x: RANK[x])
    if final == "SAFE":
        reasons = [r for _, rs in parts for r in rs]
        if link_result is not None and link_result.verdict == "TRUSTED":
            reasons = link_result.reasons
    else:
        # Week 5: only the warnings are shown, so staff never read "official address" and "phishing" side by side
        reasons = [r for lab, rs in parts if lab != "SAFE" for r in rs]
        if link_result is not None and link_result.verdict == "TRUSTED":
            reasons = ["The address is on the hotel's trusted list, but the website itself shows warning signs."] + reasons
    return Verdict(final, reasons[:max_reasons], ACTIONS[final], sources)
