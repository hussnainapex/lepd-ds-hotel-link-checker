"""Downloads the datasets from their public sources and checks them before use.

The files are not stored in git. This script puts them where the code expects them:
  data/raw/Training Dataset.arff                                  UCI dataset 327 (Weeks 1-7 scripts)
  experiments/phishnet_ar/data/Training Dataset.arff              the same file (LEPD experiments)
  experiments/phishnet_ar/data/PhiUSIIL_Phishing_URL_Dataset.csv  UCI dataset 967 (LEPD experiments)
  experiments/phishnet_ar/data/kaggle_phishing.csv                the Kaggle copy PhishNet 1.0 used (01_fair_testing.py)
  experiments/phishnet_ar/data/PhishingData.arff                 UCI 379 transfer test
Each file is checked against the SHA-256 of the copy used for the report. A broken or changed download stops the
run here, with a clear message, instead of failing half-way through an experiment.
Two files need one small change to become that copy: the UCI PhiUSIIL file has an extra first column, FILENAME
(the name of the page file in the dataset), which the project never uses, and the Kaggle file has Windows line
endings. The SHA-256 is checked after this change.
Run: python scripts/get_data.py
"""
import hashlib
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "PhishingData.arff": {
        "url": "https://archive.ics.uci.edu/static/public/379/website+phishing.zip",
        "sha256": "ec1c4594cb152e99bd0820855b19eff78a367d623ac5e7f419e6ba3c47dd2432",
        "to": [ROOT / "experiments" / "phishnet_ar" / "data"],
    },
    "Training Dataset.arff": {
        "url": "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip",
        "sha256": "3bcf93b1612306537ee2737751f1bac185b2a77886ab376644c3bf0c7f7cb3e6",
        "to": [ROOT / "data" / "raw", ROOT / "experiments" / "phishnet_ar" / "data"],
    },
    "PhiUSIIL_Phishing_URL_Dataset.csv": {
        "url": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        "sha256": "748ae7c7a677ac4ffc0eeefbee653dcef1d685b134ad2f5376596b92d79438ba",
        "to": [ROOT / "experiments" / "phishnet_ar" / "data"],
        "fix": "drop_first_column",
    },
    "kaggle_phishing.csv": {
        "url": "https://www.kaggle.com/api/v1/datasets/download/eswarchandt/phishing-website-detector",
        "member": "phishing.csv",
        "sha256": "1ff26027084fd95ead0c5ed8e54c47a8bad9aefe4843ab540ca21f3d644c28fc",
        "to": [ROOT / "experiments" / "phishnet_ar" / "data"],
        "fix": "unix_line_endings",
    },
}


def fix(data: bytes, how: str | None) -> bytes:
    if how == "drop_first_column":          # remove FILENAME, keep everything else byte for byte
        bom = data.startswith(b"\xef\xbb\xbf")
        lines = (data[3:] if bom else data).split(b"\r\n")
        data = (b"\xef\xbb\xbf" if bom else b"") + b"\r\n".join(x.split(b",", 1)[1] if x else x for x in lines)
    elif how == "unix_line_endings":
        data = data.replace(b"\r\n", b"\n")
    return data


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(name, info, tries=3):
    for attempt in range(1, tries + 1):
        try:
            print(f"downloading {name} (try {attempt}) ...", flush=True)
            if not info["url"].startswith("https://"):   # only the fixed https sources above, never file:// or other schemes
                sys.exit(f"STOP: {info['url']} is not an https link")
            raw = urllib.request.urlopen(info["url"], timeout=300).read()  # nosec B310: fixed https URL, checked above
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                member = [m for m in z.namelist() if m.endswith(info.get("member", name))][0]
                data = fix(z.read(member), info.get("fix"))
            if sha256(data) == info["sha256"]:
                return data
            print("  the file does not match the expected SHA-256, trying again")
        except Exception as e:   # network error or broken zip
            print("  download failed:", e)
        time.sleep(5)
    sys.exit(f"STOP: {name} could not be downloaded correctly from {info['url']}")


for name, info in FILES.items():
    targets = [d / name for d in info["to"]]
    if all(t.exists() and sha256(t.read_bytes()) == info["sha256"] for t in targets):
        print(f"{name}: already present and checked")
        continue
    data = fetch(name, info)
    for t in targets:
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_bytes(data)
    print(f"{name}: {len(data):,} bytes, SHA-256 matches the report's copy -> " + ", ".join(str(t.relative_to(ROOT)) for t in targets))
print("data ready")
