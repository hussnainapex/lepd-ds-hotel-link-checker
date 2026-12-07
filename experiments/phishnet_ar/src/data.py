"""Loading the two datasets and splitting their features into 'easy to fake' and 'hard to fake'.

UCI Phishing Websites (Mohammad, Thabtah & McCluskey): 11,055 sites, 30 ternary features.
This is the same data PhishNet 1.0 used (via a 2023 Kaggle re-upload with an extra Index column).

PhiUSIIL Phishing URL Dataset (Prasad & Chandra; donated to UCI in 2024): 235,795 URLs, mostly from 2023,
with features taken from the URL and the page source.

In both, y = 1 means PHISHING and y = 0 means LEGITIMATE.
"""
from pathlib import Path
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]
UCI_FILE = ROOT / "data" / "Training Dataset.arff"
PHIUSIIL_FILE = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"

# ---- PhishNet dataset (UCI) -------------------------------------------------------------------------------
# Easy to fake: the phisher controls these on their own site (link shape, free HTTPS certificate, page code).
UCI_EASY = ["having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
            "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "HTTPS_token", "port",
            "SSLfinal_State", "Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
            "Submitting_to_email", "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe"]
# Hard to fake: come from outside the site (domain registration, DNS, traffic, search engines, blacklists).
UCI_HARD = ["Domain_registeration_length", "Abnormal_URL", "age_of_domain", "DNSRecord", "web_traffic",
            "Page_Rank", "Google_Index", "Links_pointing_to_page", "Statistical_report"]

# ---- PhiUSIIL (larger dataset) --------------------------------------------------------------------------
# Easy to fake: page content. A phishing kit can copy a real site's HTML, title, favicon and links,
# and a free certificate gives HTTPS.
PHI_EASY = ["IsHTTPS", "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
            "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive", "NoOfURLRedirect",
            "NoOfSelfRedirect", "HasDescription", "NoOfPopup", "NoOfiFrame", "HasExternalFormSubmit",
            "HasSocialNet", "HasSubmitButton", "HasHiddenFields", "HasPasswordField", "Bank", "Pay",
            "Crypto", "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef", "NoOfEmptyRef",
            "NoOfExternalRef"]
# Harder to fake: the URL and domain the phishing page actually lives on.
PHI_HARD = ["URLLength", "DomainLength", "IsDomainIP", "CharContinuationRate", "TLDLegitimateProb",
            "URLCharProb", "TLDLength", "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar",
            "ObfuscationRatio", "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
            "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
            "SpacialCharRatioInURL"]
# Left out: URLSimilarityIndex is 100 for every legitimate URL, so on its own it gives 99.7% accuracy
# (a leak: it is measured against a list of legitimate sites). Text columns (URL, Domain, TLD, Title) are not features.
PHI_DROPPED = ["URLSimilarityIndex"]


def load_uci(dedupe: bool = True):
    raw, _ = arff.loadarff(UCI_FILE)
    df = pd.DataFrame(raw).apply(lambda c: c.str.decode("utf-8").astype(int))
    if dedupe:
        df = df.drop_duplicates()
    X = df[UCI_EASY + UCI_HARD]
    y = (df["Result"] == -1).astype(int).values      # UCI: Result -1 = phishing, 1 = legitimate
    return X.reset_index(drop=True), y, UCI_EASY, UCI_HARD


def load_phiusiil(dedupe: bool = True, sample: int | None = None, seed: int = 0):
    df = pd.read_csv(PHIUSIIL_FILE)
    X = df[PHI_EASY + PHI_HARD]
    y = (df["label"] == 0).astype(int).values        # PhiUSIIL: label 0 = phishing, 1 = legitimate
    if dedupe:
        keep = ~X.duplicated()
        X, y = X[keep], y[keep.values]
    X = X.reset_index(drop=True)
    if sample:
        from sklearn.model_selection import train_test_split
        X, _, y, _ = train_test_split(X, y, train_size=sample, stratify=y, random_state=seed)
        X = X.reset_index(drop=True)
    return X, y, PHI_EASY, PHI_HARD


DATASETS = {"PhishNet dataset (UCI)": load_uci, "PhiUSIIL (larger dataset)": load_phiusiil}
