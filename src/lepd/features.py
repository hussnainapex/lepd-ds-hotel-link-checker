"""The 30 warning signs of the UCI Phishing Websites dataset (Mohammad and McCluskey, 2012),
with plain-English wording for hotel staff. Coding in the dataset: 1 = looks legitimate,
0 = suspicious, -1 = looks like phishing (Redirect uses 0 = normal, 1 = suspicious)."""

FEATURES = [
    "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol", "double_slash_redirecting",
    "Prefix_Suffix", "having_Sub_Domain", "SSLfinal_State", "Domain_registeration_length", "Favicon", "port",
    "HTTPS_token", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe", "age_of_domain", "DNSRecord", "web_traffic",
    "Page_Rank", "Google_Index", "Links_pointing_to_page", "Statistical_report",
]
LABEL = "Result"  # -1 = phishing, 1 = legitimate

# Plain-English reason shown to staff when the sign points to phishing (-1) or is suspicious (0).
PLAIN = {
    "having_IP_Address": "The link uses a number address (IP address) instead of a website name.",
    "URL_Length": "The link is very long, which can hide the real address.",
    "Shortining_Service": "The link uses a link-shortening service, so the real address is hidden.",
    "having_At_Symbol": "The link contains an @ sign, which makes the browser ignore the first part.",
    "double_slash_redirecting": "The link contains an extra // that sends you to another website.",
    "Prefix_Suffix": "The website name has extra words joined with a dash to look official.",
    "having_Sub_Domain": "The address has several extra parts in front of the real website name.",
    "SSLfinal_State": "The padlock certificate is missing, new or from an untrusted issuer.",
    "Domain_registeration_length": "The website name is registered for a short time only.",
    "Favicon": "The small site icon is loaded from a different website.",
    "port": "The website uses an unusual network port.",
    "HTTPS_token": "The word 'https' is written inside the website name to look secure.",  # nosec B105: plain-English text, not a password (bandit false positive, Week 5)
    "Request_URL": "Most pictures and files on the page come from other websites.",
    "URL_of_Anchor": "Most links on the page lead to other websites or to nowhere.",
    "Links_in_tags": "The page's scripts and style files come from other websites.",
    "SFH": "The login or payment form sends your details to a blank or different address.",
    "Submitting_to_email": "The form sends what you type straight to an email address.",
    "Abnormal_URL": "The website name does not match its official registration record.",
    "Redirect": "The page sends you through several other pages before it opens.",
    "on_mouseover": "The page changes the address shown at the bottom of the browser.",
    "RightClick": "The page blocks right-click, so you cannot inspect it.",
    "popUpWidnow": "The page opens a pop-up window asking for your details.",
    "Iframe": "The page hides another page inside an invisible frame.",
    "age_of_domain": "The website is less than six months old.",
    "DNSRecord": "The website has no proper internet address record.",
    "web_traffic": "Very few people visit this website.",
    "Page_Rank": "The website has a very low ranking on the internet.",
    "Google_Index": "The page is not listed by Google.",
    "Links_pointing_to_page": "Almost no other websites link to this page.",
    "Statistical_report": "The address appears in public lists of known phishing sites.",
}


def warning_signs(record: dict) -> list[str]:
    """Return the plain-English reasons for every sign in a record that points to phishing or is suspicious.
    Strong signs (-1) come first, then suspicious ones (0); Redirect is suspicious when it is 1."""
    strong, weak = [], []
    for f in FEATURES:
        v = int(record[f])
        if f == "Redirect":
            if v == 1:
                weak.append(PLAIN[f])
        elif v == -1:
            strong.append(PLAIN[f])
        elif v == 0:
            weak.append(PLAIN[f])
    return strong + weak
