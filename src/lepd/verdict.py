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
            p_phish: float | None = None, max_reasons: int = 3) -> Verdict:
    """link_result: Check A result (or None); guard_label: Check B verdict for a website record (or None)."""
    labels, reasons, sources = [], [], {}
    if link_result is not None:
        a = link_result.verdict
        sources["Check A (link check)"] = a
        if a == "NOT ON LIST" and guard_label is None:
            # an unknown link that only Check A could look at is never shown as SAFE
            labels.append("CHECK FIRST")
            reasons += link_result.reasons + ["The website itself could not be checked, so confirm it another way first."]
        else:
            labels.append("SAFE" if a in ("TRUSTED", "NOT ON LIST") else a)
            if a != "NOT ON LIST":
                reasons += link_result.reasons
    if guard_label is not None:
        sources["Check B (PhishNet-Guard)"] = guard_label + (f" (phishing score {p_phish:.2f})" if p_phish is not None else "")
        labels.append(guard_label)
        if guard_label != "SAFE" and record is not None:
            reasons += warning_signs(record)
        elif guard_label == "SAFE":
            reasons.append("The website record does not show the usual phishing warning signs.")
    if not labels:
        raise ValueError("Nothing to check: give a link, a website record or both.")
    final = max(labels, key=lambda x: RANK[x])
    if link_result is not None and link_result.verdict == "TRUSTED" and final == "SAFE":
        reasons = link_result.reasons
    return Verdict(final, reasons[:max_reasons], ACTIONS[final], sources)
