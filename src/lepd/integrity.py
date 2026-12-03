"""Week 5: integrity check of the trained model file before it is loaded.

A joblib file is a Python pickle: loading a replaced or tampered file can run code on the hotel PC. scripts/train.py
writes the SHA-256 of the model next to it (models/phishnet_guard.sha256); the app loads the model only when the
file still has that hash, otherwise Check B is switched off and the app says why."""
import hashlib
from pathlib import Path

import joblib


class ModelIntegrityError(Exception):
    pass


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_checked(model_path, hash_path=None):
    """Load the model only if its SHA-256 matches the value recorded at training time."""
    model_path = Path(model_path)
    hash_path = Path(hash_path) if hash_path else model_path.with_suffix(".sha256")
    if not hash_path.exists():
        raise ModelIntegrityError("No recorded hash for the model file. Run scripts/train.py again.")
    expected = hash_path.read_text(encoding="utf-8").split()[0].lower()
    if sha256_of(model_path) != expected:
        raise ModelIntegrityError("The model file has changed since training. It was not loaded.")
    return joblib.load(model_path)          # nosec B301: loaded only after the SHA-256 check above
