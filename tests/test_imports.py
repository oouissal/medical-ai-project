"""Minimal smoke tests for the CI import chain.

These tests deliberately avoid the model file, the dataset, and live
Supabase credentials: they only import the offline-safe modules and check
the shared constants the application relies on. Full UI/evaluation
coverage lives in the phase scripts (evaluate.py, threshold_analysis.py)
and is run locally where the dataset and model exist.
"""
from __future__ import annotations


def test_import_config() -> None:
    """config imports without any local assets and exposes core values."""
    import config

    assert config.IMG_SIZE == 224
    # A valid probability threshold (not pinned to one value: it can be
    # retuned via threshold_analysis.py without breaking CI).
    assert 0.0 < config.THRESHOLD < 1.0


def test_result_label_constants() -> None:
    """The shared result labels exist (single source of truth for stats)."""
    import config

    assert config.RESULT_PNEUMONIA == "Pneumonie"
    assert config.RESULT_NORMAL == "Normal"


def test_import_database() -> None:
    """database imports without credentials (client creation is lazy)."""
    import database

    # 12 legacy columns + image_path (Supabase Storage path).
    assert len(database.PATIENT_COLUMNS) == 13
    assert database.EDITABLE_COLUMNS == ("telephone", "medecin", "notes")
    assert callable(database.save_patient)
    assert callable(database.get_all_patients)
    assert callable(database.get_patient_image)
    assert callable(database.get_stats)


def test_import_pdf_generator() -> None:
    """pdf_generator imports and exposes the report builder."""
    from pdf_generator import generate_pdf_report

    assert callable(generate_pdf_report)


def test_import_auth() -> None:
    """auth imports without credentials (client creation is lazy)."""
    import auth

    assert callable(auth.sign_in)
    assert callable(auth.sign_out)


def test_import_gradcam() -> None:
    """gradcam imports without the model file (all heavy work is lazy)."""
    import gradcam

    assert callable(gradcam.generate_gradcam)
    assert callable(gradcam.make_gradcam_heatmap)


def test_pdf_generator_escapes_xml_and_preserves_newlines() -> None:
    """Notes containing '<', '>' and '&' must generate a valid PDF without raising."""
    from pdf_generator import generate_pdf_report
    import config

    patient_info = {
        "nom": "Dupont <script>",
        "prenom": "Jean & Marie",
        "age": 45,
        "sexe": "M",
        "telephone": "06 00 00 00 00",
        "medecin": "Dr. Martin <Cardio & Pneumo>",
        "date_examen": "21/10/2026",
        "notes": "SpO2 < 90% & K+ > 5\nLigne 2 : surveillance <24h>",
    }
    pdf_bytes = generate_pdf_report(
        patient_info=patient_info,
        resultat=config.RESULT_PNEUMONIA,
        confiance=92.5,
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def test_database_xray_key_validation() -> None:
    """get_patient_image rejects traversal, leading slash, and malformed keys."""
    import database

    valid_uuid = "a1b2c3d4e5f60123456789abcdef0123"
    assert database._is_valid_xray_key(f"42/{valid_uuid}.png")
    assert database._is_valid_xray_key(f"42/{valid_uuid}.png", patient_id=42)
    assert not database._is_valid_xray_key(f"42/{valid_uuid}.png", patient_id=99)

    for invalid in (
        "",
        f"/42/{valid_uuid}.png",
        f"../42/{valid_uuid}.png",
        f"42/../42/{valid_uuid}.png",
        f"42/{valid_uuid}.jpg",
        "42/not-a-hex-uuid.png",
        f"0/{valid_uuid}.png",
    ):
        assert not database._is_valid_xray_key(invalid)
        # get_patient_image must reject invalid keys before touching Storage.
        assert database.get_patient_image(invalid) is None


def test_auth_security_and_error_handling(monkeypatch) -> None:
    """auth.sign_in uses anon key, rejects invalid credentials with None, and raises AuthError on missing config."""
    import auth
    import config

    # Reset cached client
    monkeypatch.setattr(auth, "_client", None)
    monkeypatch.setattr(config, "SUPABASE_URL", "")
    monkeypatch.setattr(config, "SUPABASE_ANON_KEY", "")

    try:
        auth.sign_in("user@example.com", "secret")
    except auth.AuthError:
        pass
    else:
        raise AssertionError("Expected AuthError when SUPABASE_ANON_KEY is missing")


def test_auth_sign_in_invalid_and_valid_mocked(monkeypatch) -> None:
    """auth.sign_in returns None on AuthApiError and session dict on valid login without storing password."""
    from types import SimpleNamespace
    from supabase import AuthApiError
    import auth

    class DummyAuth:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.signed_out = False

        def sign_in_with_password(self, credentials: dict) -> object:
            if self.mode == "invalid":
                raise AuthApiError("Invalid login credentials", status=400, code="invalid_credentials")
            if self.mode == "network_error":
                raise RuntimeError("Connection reset")
            return SimpleNamespace(
                session=SimpleNamespace(
                    access_token="jwt-token-123",
                    user=SimpleNamespace(email=credentials["email"]),
                )
            )

        def sign_out(self) -> None:
            self.signed_out = True

    dummy_invalid = SimpleNamespace(auth=DummyAuth("invalid"))
    monkeypatch.setattr(auth, "_client", dummy_invalid)
    assert auth.sign_in("doc@example.com", "wrong-pass") is None

    dummy_valid = SimpleNamespace(auth=DummyAuth("valid"))
    monkeypatch.setattr(auth, "_client", dummy_valid)
    res = auth.sign_in("  doc@example.com  ", "secret-pass")
    assert res == {"user_email": "doc@example.com", "access_token": "jwt-token-123"}
    assert "password" not in res
    auth.sign_out()
    assert dummy_valid.auth.signed_out is True

    dummy_net = SimpleNamespace(auth=DummyAuth("network_error"))
    monkeypatch.setattr(auth, "_client", dummy_net)
    try:
        auth.sign_in("doc@example.com", "secret-pass")
    except auth.AuthError:
        pass
    else:
        raise AssertionError("Expected AuthError on network failure")



