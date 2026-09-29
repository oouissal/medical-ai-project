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
