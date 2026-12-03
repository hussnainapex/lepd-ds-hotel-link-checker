"""Week 5: the model file is loaded only when its SHA-256 matches the value saved at training."""
import pytest


def test_model_loads_only_with_matching_hash(tmp_path):
    import joblib
    from lepd.integrity import ModelIntegrityError, load_checked, sha256_of
    m = tmp_path / "m.joblib"; joblib.dump({"ok": 1}, m)
    with pytest.raises(ModelIntegrityError):
        load_checked(m)                                   # no hash recorded yet
    (tmp_path / "m.sha256").write_text(sha256_of(m) + "\n", encoding="utf-8")
    assert load_checked(m) == {"ok": 1}
    joblib.dump({"ok": 2}, m)                             # file replaced after training
    with pytest.raises(ModelIntegrityError):
        load_checked(m)
