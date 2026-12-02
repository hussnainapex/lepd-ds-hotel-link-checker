# Data

The project uses the public **UCI Phishing Websites** dataset (Mohammad and McCluskey, 2012), id 327.

1. Download https://archive.ics.uci.edu/static/public/327/phishing+websites.zip
2. Unzip and copy `Training Dataset.arff` into `data/raw/`
3. Run `python scripts/profile_data.py` to check the file. The SHA-256 must match `results/data_checksum.txt`.

The raw file is not committed to Git (see `.gitignore`). It holds no personal data: every row is a website
described by 30 warning signs coded -1 (phishing sign), 0 (suspicious) or 1 (legitimate sign), and a label
`Result` (-1 = phishing, 1 = legitimate).
