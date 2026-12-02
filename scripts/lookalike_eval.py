"""Week 5: robustness and false-alarm test of Check A (objective P1, risk R5).

1. Attack set: lookalike links generated from every brand on the hotel trusted list with the usual typosquatting
   tricks (letter dropped, doubled, swapped, replaced by a look-alike, extra word with a dash, other ending,
   brand placed in front of another domain, @ sign, foreign look-alike letters). A detection = PHISHING or CHECK FIRST.
2. Normal set: well-known legitimate websites (data/eval/normal_domains.txt). A false alarm = PHISHING or CHECK FIRST.
3. Near-brand words (data/eval/near_brand_words.txt): ordinary words close to a brand. Only PHISHING counts as wrong.
Run from the repository root:  python scripts/lookalike_eval.py [label]     (label is written into the file names)"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from lepd.lookalike import check, load_trusted  # noqa: E402

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
SWAP = {"o": "0", "l": "1", "i": "1", "m": "rn", "w": "vv", "g": "q", "s": "5", "a": "4", "e": "3"}
CYR = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х"}


def lines(path):
    return [l.strip() for l in (ROOT / path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def attacks(domain: str):
    """Yield (trick, link) for one trusted domain. Every generated host differs from the real domain."""
    name, _, end = domain.partition(".")
    out = set()
    for i in range(len(name)):                                           # letter dropped
        out.add(("letter dropped", name[:i] + name[i + 1:] + "." + end))
        out.add(("letter doubled", name[:i] + name[i] + name[i:] + "." + end))
    for i in range(len(name) - 1):                                       # neighbours swapped
        if name[i] != name[i + 1]:
            out.add(("letters swapped", name[:i] + name[i + 1] + name[i] + name[i + 2:] + "." + end))
    for i, ch in enumerate(name):                                        # look-alike character
        if ch in SWAP:
            out.add(("look-alike character", name[:i] + SWAP[ch] + name[i + 1:] + "." + end))
        if ch in CYR:
            out.add(("foreign look-alike letter", name[:i] + CYR[ch] + name[i + 1:] + "." + end))
    for w in ("secure", "login", "verify", "partner", "support"):        # extra word with a dash
        out.add(("extra word", f"{name}-{w}.com"))
        out.add(("extra word", f"{w}-{name}.com"))
    for e in ("net", "info", "co", "org", "help"):                       # other ending
        if e != end:
            out.add(("other ending", f"{name}.{e}"))
    out.add(("brand in front of another domain", f"{domain}.account-check.net"))
    out.add(("@ sign trick", f"{domain}@login-check.net"))
    for ip in ("203.0.113.25", "203.0.113.25:8080", "3405803801", "0xcb.0x0.0x71.0x19", "0313.0.0161.031", "[2001:db8::25]"):
        out.add(("number address", ip))                                 # same address written in browser-accepted forms
    for trick, host in sorted(out):
        if host.lower() != domain:
            yield trick, "https://" + host + "/login"


def main():
    trusted = load_trusted()
    rows = []
    for dom in trusted:
        for trick, link in attacks(dom):
            v = check(link, trusted).verdict
            rows.append({"set": "attack", "brand": dom, "trick": trick, "link": link, "verdict": v,
                         "correct": v in ("PHISHING", "CHECK FIRST")})
    for d in lines("data/eval/normal_domains.txt"):
        v = check("https://www." + d + "/", trusted).verdict
        rows.append({"set": "normal", "brand": "", "trick": "", "link": "https://www." + d + "/", "verdict": v,
                     "correct": v not in ("PHISHING", "CHECK FIRST")})
    for d in lines("data/eval/near_brand_words.txt"):
        v = check("https://" + d + "/", trusted).verdict
        rows.append({"set": "near-brand word", "brand": "", "trick": "", "link": "https://" + d + "/", "verdict": v,
                     "correct": v != "PHISHING"})
    R = pd.DataFrame(rows).drop_duplicates(subset=["set", "link"])
    R.to_csv(ROOT / "results" / f"week5_lookalike_eval_{LABEL}.csv", index=False)
    summ = []
    for s, g in R.groupby("set", sort=False):
        summ.append({"set": s, "cases": len(g), "correct": int(g.correct.sum()), "correct_%": round(100 * g.correct.mean(), 2),
                     **{f"verdict {k}": n for k, n in Counter(g.verdict).items()}})
    by_trick = R[R.set == "attack"].groupby("trick").correct.agg(["count", "sum"]).reset_index()
    by_trick["detected_%"] = (100 * by_trick["sum"] / by_trick["count"]).round(1)
    S = pd.DataFrame(summ).fillna(0)
    S.to_csv(ROOT / "results" / f"week5_lookalike_summary_{LABEL}.csv", index=False)
    by_trick.rename(columns={"count": "cases", "sum": "detected"}).to_csv(
        ROOT / "results" / f"week5_lookalike_by_trick_{LABEL}.csv", index=False)
    print(S.to_string(index=False)); print(); print(by_trick.to_string(index=False))
    wrong = R[~R.correct]
    print(f"\n{len(wrong)} wrong cases:"); print(wrong[["set", "trick", "link", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
