import html
import io
import math
import re
import sys
import time
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from datetime import date
import pandas as pd
from pathlib import Path
from typing import Any

import config
import auth
from database import (DatabaseError, delete_patient, get_all_patients,
                      get_patient_by_id, get_patient_image, get_stats,
                      init_db, save_patient, update_patient)
from pdf_generator import generate_pdf_report
from gradcam import generate_gradcam
# 3-class pipeline (Phase 15): class order of the detailed model.
from train_v3 import CLASSES as V3_CLASSES

# ── CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diagnostic Médical IA",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── LOAD CUSTOM CSS THEME ──────────────────────────────────────────────────
def _load_css(path: Path) -> str:
    """Return the project stylesheet, sanitized for injection via Markdown.

    ``st.markdown`` parses its input as Markdown, and in Markdown a raw HTML
    block opened by ``<style>`` is *terminated by the first blank line*:
    everything after it is re-parsed as regular Markdown, so the indented CSS
    declarations were turned into indented code blocks and displayed as
    literal text on the page. Blank lines and leading indentation are
    therefore removed, which keeps the whole stylesheet inside a single
    uninterrupted HTML block while leaving the CSS itself unchanged.

    Parameters
    ----------
    path:
        Location of the ``.css`` file to load.

    Returns
    -------
    str
        The stylesheet with blank lines/indentation stripped, or an empty
        string if the file is missing or unreadable (the app then simply
        falls back to Streamlit's default styling).
    """
    try:
        # utf-8-sig transparently drops a UTF-8 BOM if the file has one,
        # otherwise it would be rendered as a stray character before <style>.
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        print(f"[app] Impossible de lire le thème CSS '{path}' : {exc}")
        return ""

    cleaned = [line.strip() for line in raw.splitlines() if line.strip()]
    # Defensive: a CSS file must never be able to close the <style> tag early.
    return "\n".join(cleaned).replace("</style>", "")


_css_path = Path(__file__).parent / "style.css"
_css = _load_css(_css_path)
if _css:
    st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)

# ── LOGIN GATE (Phase 16 & Phase 17 hardening) ────────────────────────
# Clinical UI is private: without an authenticated session ONLY the login
# form renders — no sidebar, no pages, no model loading, no DB calls.
# The session lives in st.session_state: it survives Streamlit reruns
# but NOT a full browser reload (documented limitation, see README).
_LOGIN_MAX_ATTEMPTS = 5
_LOGIN_LOCKOUT_SECONDS = 60.0

if not st.session_state.get("authenticated"):
    # After a successful sign-in, the password widget state is cleared on
    # the next run (see the _clear_login_password flag below): Streamlit
    # stores every widget's current value in session_state, so without
    # this the typed password would linger there. Widget state can only be
    # written BEFORE the widget is instantiated — hence the deferred flag.
    if st.session_state.pop("_clear_login_password", False):
        st.session_state["login_password"] = ""

    # ── Branded login screen (Phase 18) ─────────────────────────
    st.markdown('<div class="login-screen">', unsafe_allow_html=True)
    st.markdown(
        '<div class="login-logo">'
        '<span class="login-icon">🫁</span>'
        '<div class="login-title">Diagnostic Médical IA</div>'
        '<div class="login-subtitle">Radiographie pulmonaire — accès réservé</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1, 2, 1])
    with center:
        with st.form("login_form"):
            login_email = st.text_input("Email")
            login_password = st.text_input(
                "Mot de passe", type="password", key="login_password"
            )
            login_submitted = st.form_submit_button("Se connecter")

        now_mono = time.monotonic()
        locked_until = float(st.session_state.get("login_locked_until", 0.0))
        if locked_until > 0.0 and now_mono >= locked_until:
            # Lockout expired: reset counters so the user gets a fresh budget.
            st.session_state["login_locked_until"] = 0.0
            st.session_state["login_failed_attempts"] = 0
            locked_until = 0.0

        if locked_until > now_mono:
            remaining_sec = max(1, int(math.ceil(locked_until - now_mono)))
            st.error(
                f"Trop de tentatives infructueuses. Connexion temporairement "
                f"verrouillée : réessayez dans {remaining_sec} s."
            )
        elif login_submitted:
            if not login_email or not login_password:
                st.error("Email et mot de passe requis.")
            else:
                auth_error_occurred = False
                with st.spinner("Connexion au compte..."):
                    try:
                        session_info = auth.sign_in(login_email, login_password)
                    except auth.AuthError as exc:
                        print(
                            f"[app] Échec d'authentification (service/config) : "
                            f"{type(exc).__name__}: {exc}",
                            file=sys.stderr,
                        )
                        auth_error_occurred = True
                        session_info = None
                if auth_error_occurred:
                    st.error(
                        "Service d'authentification temporairement indisponible. "
                        "Veuillez réessayer dans quelques instants."
                    )
                elif session_info is not None:
                    # Only the resulting session is kept — never the password.
                    st.session_state["authenticated"] = True
                    st.session_state["user_email"] = session_info["user_email"]
                    st.session_state["auth_token"] = session_info["access_token"]
                    st.session_state["login_failed_attempts"] = 0
                    st.session_state["login_locked_until"] = 0.0
                    # Erase the password widget's value on the next run.
                    st.session_state["_clear_login_password"] = True
                    st.rerun()
                else:
                    failures = int(st.session_state.get("login_failed_attempts", 0)) + 1
                    st.session_state["login_failed_attempts"] = failures
                    if failures >= _LOGIN_MAX_ATTEMPTS:
                        st.session_state["login_locked_until"] = (
                            time.monotonic() + _LOGIN_LOCKOUT_SECONDS
                        )
                        st.error(
                            f"Trop de tentatives infructueuses. Connexion "
                            f"temporairement verrouillée : réessayez dans "
                            f"{int(_LOGIN_LOCKOUT_SECONDS)} s."
                        )
                    else:
                        st.error("Email ou mot de passe incorrect.")

    st.markdown("</div>", unsafe_allow_html=True)  # end login-screen
    st.stop()

# ── INIT ───────────────────────────────────────────────────────────────
# init_db() vérifie la connexion au backend Supabase. Si la configuration
# est absente ou le projet injoignable, on affiche un message clair et on
# arrête l'application au lieu de laisser remonter une erreur technique.
try:
    init_db()
except DatabaseError as exc:
    print(
        f"[app] Base de données Supabase indisponible : "
        f"{type(exc).__name__}: {exc}",
        file=sys.stderr,
    )
    st.error(
        "La base de données est actuellement indisponible. "
        "Veuillez vérifier la connexion ou contacter l'administrateur."
    )
    st.stop()

@st.cache_resource
def load_model() -> tf.keras.Model:
    """Load and cache the trained Keras model from ``config.MODEL_PATH``.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist on disk.
    Exception
        If TensorFlow cannot deserialize the model (e.g. corrupted file or
        version mismatch).
    """
    if not config.MODEL_PATH.exists():
        print(
            f"[app] Modèle principal introuvable : {config.MODEL_PATH}",
            file=sys.stderr,
        )
        raise FileNotFoundError(
            "Le fichier du modèle principal est introuvable."
        )
    try:
        return tf.keras.models.load_model(str(config.MODEL_PATH))
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        print(
            f"[app] Impossible de charger le modèle principal "
            f"'{config.MODEL_PATH}' : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise RuntimeError(
            "Impossible de charger le modèle principal."
        ) from exc


@st.cache_resource
def load_model_v3() -> tf.keras.Model | None:
    """Load and cache the experimental 3-class model (Phase 15).

    Returns ``None`` when the v3 model file is absent (the user may not
    have run the Colab training yet): the detailed mode then degrades to
    a clear error instead of crashing. The cache means adding the file
    requires an app restart.
    """
    path = config.MODEL_V3_PATH
    if not path.exists():
        return None
    try:
        return tf.keras.models.load_model(str(path))
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        print(
            f"[app] Impossible de charger le modèle détaillé '{path}' : "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        st.error(
            "Le modèle d'analyse détaillée n'a pas pu être chargé."
        )
        return None

def _fmt(value: Any) -> str:
    """Format an optional database value for display.

    Parameters
    ----------
    value:
        Raw value coming from Supabase (``None`` for empty columns).

    Returns
    -------
    str
        The value as text, or an em dash when it is missing/empty.
    """
    text = "" if value is None else str(value).strip()
    return text if text else "—"


def _edit_value(value: Any) -> str:
    """Format an optional database value for an editable text widget.

    Unlike :func:`_fmt`, an empty column must stay **empty** here: a text input
    prefilled with an em dash would write that dash back into the database as
    if the user had typed it.

    Parameters
    ----------
    value:
        Raw value coming from Supabase (``None`` for empty columns).

    Returns
    -------
    str
        The value as text, or ``""`` when it is missing.
    """
    return "" if value is None else str(value)


def _safe_filename_part(value: Any, fallback: str = "patient") -> str:
    """Sanitize a free-text value for safe use inside a downloadable filename.

    Strips path separators, traversal sequences, and special characters,
    retaining only letters (including French accented letters), digits,
    hyphens, and underscores.
    """
    raw = "" if value is None else str(value).strip()
    cleaned = re.sub(r"[^A-Za-z0-9À-ÖØ-öø-ÿ_-]+", "_", raw).strip("_-")
    cleaned = cleaned[:40]
    return cleaned if cleaned else fallback


def _pdf_report_filename(prenom: Any, nom: Any, suffix: Any) -> str:
    """Build a sanitized PDF report filename ``rapport_<prenom>_<nom>_<suffix>.pdf``."""
    safe_prenom = _safe_filename_part(prenom, "prenom")
    safe_nom = _safe_filename_part(nom, "nom")
    safe_suffix = _safe_filename_part(suffix, "rapport")
    return f"rapport_{safe_prenom}_{safe_nom}_{safe_suffix}.pdf"


# Session key used to carry a confirmation message across the ``st.rerun()``
# that follows an edit. A plain ``st.success()`` would be wiped by the rerun
# before the user could read it, so the message is stashed in the session state
# and displayed by :func:`render_patient_detail` on the next pass.
_FLASH_KEY = "_flash_message"

# Same idea for messages that do not belong to a fiche: a deletion can happen
# while no fiche is open, so its confirmation is stashed here and shown at the
# top of the history page rather than inside a card.
_PAGE_FLASH_KEY = "_history_page_flash"

# Set just before the st.rerun() that follows a successful deletion, so the next
# run rebuilds an *unchecked* confirmation checkbox. Streamlit only accepts
# writes to a widget's state before that widget is instantiated, hence the
# deferred flag (consumed at the top of the history page).
_CLEAR_DELETE_FORM_KEY = "_clear_delete_form"


def _fetch_patients() -> list[tuple[Any, ...]] | None:
    """Load the patient list, degrading to a friendly banner on failure.

    Returns
    -------
    list of tuples or None
        The patient rows, or ``None`` when the database could not be
        reached — in that case an error banner has already been rendered
        and the caller should skip its content so a broken connection is
        not mistaken for an empty database.
    """
    with st.spinner("Chargement des patients..."):
        try:
            return get_all_patients()
        except DatabaseError as exc:
            print(
                f"[app] Échec du chargement des patients : "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            st.error(
                "Impossible de charger la liste des patients pour le moment. "
                "Veuillez réessayer dans quelques instants."
            )
            return None


def _selected_row_positions(event: Any) -> list[int]:
    """Extract the selected row positions from a ``st.dataframe`` event.

    ``st.dataframe(..., on_select="rerun")`` returns an object exposing
    ``.selection.rows``; depending on the Streamlit build a plain mapping can
    be returned instead, so both shapes are accepted.

    Parameters
    ----------
    event:
        Value returned by ``st.dataframe`` when row selection is enabled
        (``None`` when the table was not rendered).

    Returns
    -------
    list[int]
        Zero-based positions of the selected rows, in the order reported by
        Streamlit. Empty when nothing is selected.
    """
    if event is None:
        return []

    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")

    rows = getattr(selection, "rows", None)
    if rows is None and isinstance(selection, dict):
        rows = selection.get("rows")

    positions: list[int] = []
    for row in rows or []:
        try:
            positions.append(int(row))
        except (TypeError, ValueError):
            continue
    return positions


def render_patient_detail(patient_id: int) -> None:
    """Render one patient's full record, with an inline edit form.

    Reads the row through :func:`database.get_patient_by_id` and mirrors the
    column order of :data:`database.PATIENT_COLUMNS`. When ``image_path`` is
    set, the radiograph is downloaded from the private Supabase Storage
    bucket and displayed; for legacy rows without an image the card keeps
    the honest notice instead of a placeholder.

    Every value coming from the database is HTML-escaped: patient names and
    notes are free text entered by the user, and the card is injected with
    ``unsafe_allow_html=True``.

    Below the card, an expander allows correcting the administrative fields
    (``telephone``, ``medecin``, ``notes``) through
    :func:`database.update_patient`. The AI result and its confidence are shown
    as read-only: they are the model's output and cannot be edited here.

    Parameters
    ----------
    patient_id:
        Primary key of the patient to display.
    """
    st.markdown('<div class="section-title">Fiche patient</div>', unsafe_allow_html=True)

    # Confirmation stashed by a previous edit (see _FLASH_KEY).
    flash = st.session_state.pop(_FLASH_KEY, None)
    if flash:
        st.success(flash)
        # Ephemeral confirmation in the corner, next to the persistent banner.
        st.toast(flash, icon="✏️")

    try:
        patient = get_patient_by_id(int(patient_id))
    except DatabaseError as exc:
        print(
            f"[app] Impossible de charger la fiche patient #{patient_id} : "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        st.error(
            f"Impossible de charger la fiche du patient #{int(patient_id)} "
            "pour le moment."
        )
        return

    if patient is None:
        st.warning(f"Aucun patient ne porte l'identifiant #{patient_id}.")
        return

    (
        pid, nom, prenom, age, sexe, telephone,
        medecin, date_examen, resultat, confiance, notes, created_at,
        image_path,
    ) = patient

    try:
        confidence = float(confiance)
    except (TypeError, ValueError):
        confidence = 0.0

    # 4-way badge: legacy binary rows + the two detailed classes.
    badge_spec = {
        config.RESULT_PNEUMONIA: ("badge-red", "⚠️"),
        config.RESULT_BACTERIA: ("badge-bacteria", "🦠"),
        config.RESULT_VIRUS: ("badge-virus", "🧬"),
    }
    badge_class, badge_icon = badge_spec.get(
        str(resultat), ("badge-green", "✅")
    )

    # Rows of the record, rendered with the .detail-* classes from style.css.
    # html.escape() is required: names/notes are free text typed by the user.
    rows = (
        ("Nom", _fmt(nom)),
        ("Prénom", _fmt(prenom)),
        ("Âge", f"{_fmt(age)} ans"),
        ("Sexe", _fmt(sexe)),
        ("Téléphone", _fmt(telephone)),
        ("Médecin", _fmt(medecin)),
        ("Date d'examen", _fmt(date_examen)),
        ("Enregistré le", _fmt(created_at)),
        ("Notes", _fmt(notes)),
    )
    rows_html = "".join(
        '<div class="detail-row">'
        f'<div class="detail-label">{html.escape(label)}</div>'
        f'<div class="detail-value">{html.escape(value)}</div>'
        "</div>"
        for label, value in rows
    )

    # Single-line HTML blocks only: a blank line would terminate the raw HTML
    # block and Streamlit would print the markup as text (same pitfall as the
    # stylesheet, see _load_css).
    st.markdown(
        '<div class="detail-card">'
        '<div class="detail-header">'
        f'<div class="detail-name">Patient #{int(pid)} — '
        f"{html.escape(_fmt(prenom))} {html.escape(_fmt(nom))}</div>"
        f'<div class="detail-badge {badge_class}">{badge_icon} '
        f"{html.escape(str(resultat))} — {confidence:.2f}%</div>"
        "</div>"
        f"{rows_html}"
        "</div>",
        unsafe_allow_html=True,
    )

    st.progress(
        max(0.0, min(1.0, confidence / 100.0)),
        text=f"Confiance du modèle : {confidence:.2f}%",
    )

    image_pil = None
    if image_path:
        # The X-ray lives in the private Supabase Storage bucket.
        image_data = get_patient_image(str(image_path), patient_id=int(pid))
        if image_data is not None:
            image_pil = Image.open(io.BytesIO(image_data))
            st.markdown('<div class="section-title">Radiographie</div>',
                        unsafe_allow_html=True)
            st.image(image_pil, width="stretch",
                     caption="Radiographie téléversée lors de l'analyse")
        else:
            st.info(
                "La radiographie n'a pas pu être chargée depuis le stockage."
            )
    else:
        # Legacy rows created before Storage support: honest notice kept.
        st.info(
            "La radiographie n'est pas stockée en base de données : elle n'est "
            "conservée que dans le rapport PDF généré au moment de l'analyse."
        )

    # ── PDF report download from the patient fiche ───────────────────────
    fiche_patient_info = {
        "nom": _edit_value(nom),
        "prenom": _edit_value(prenom),
        "age": _edit_value(age),
        "sexe": _edit_value(sexe),
        "telephone": _edit_value(telephone),
        "medecin": _edit_value(medecin),
        "date_examen": _fmt(date_examen),
        "notes": _edit_value(notes),
    }
    try:
        fiche_pdf_bytes = generate_pdf_report(
            patient_info=fiche_patient_info,
            resultat=str(resultat),
            confiance=confidence,
            image_pil=image_pil,
        )
        st.download_button(
            label="📄 Télécharger le rapport PDF",
            data=fiche_pdf_bytes,
            file_name=_pdf_report_filename(prenom, nom, int(pid)),
            mime="application/pdf",
            key=f"download_pdf_fiche_{int(pid)}",
        )
    except Exception as exc:
        print(
            f"[app] Impossible de générer le rapport PDF de la fiche #{int(pid)} : "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        st.warning("Le rapport PDF n'a pas pu être généré pour cette fiche.")

    # ── Edition of the administrative fields ─────────────────────────────
    # Only telephone / medecin / notes are editable. The model's verdict
    # (resultat / confiance) is deliberately excluded: it is the AI's output
    # and database.update_patient cannot even receive those columns.
    with st.expander("✏️ Modifier les informations (téléphone, médecin, notes)"):
        st.caption(
            "Le résultat de l'analyse (Pneumonie / Normal) et son niveau de "
            "confiance ne sont pas modifiables : ils constituent le compte "
            "rendu du modèle."
        )

        # One form per patient (key includes the id) so that switching to
        # another fiche rebuilds the widgets with that patient's values.
        with st.form(key=f"edit_patient_{int(pid)}"):
            edit_left, edit_right = st.columns(2)
            with edit_left:
                new_telephone = st.text_input(
                    "Téléphone", value=_edit_value(telephone)
                )
            with edit_right:
                new_medecin = st.text_input("Médecin", value=_edit_value(medecin))
            new_notes = st.text_area("Notes", value=_edit_value(notes), height=100)
            edit_submitted = st.form_submit_button("💾 Enregistrer les modifications")

        if edit_submitted:
            try:
                updated = update_patient(
                    int(pid),
                    telephone=new_telephone.strip(),
                    medecin=new_medecin.strip(),
                    notes=new_notes.strip(),
                )
            except (DatabaseError, ValueError) as exc:
                print(
                    f"[app] Impossible de mettre à jour le patient #{int(pid)} : "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                st.error(
                    f"Impossible d'enregistrer les modifications du patient "
                    f"#{int(pid)} pour le moment."
                )
            else:
                if updated:
                    # Carried across the rerun below, otherwise the message
                    # would disappear before the user could read it.
                    st.session_state[_FLASH_KEY] = (
                        f"Patient #{int(pid)} mis à jour avec succès."
                    )
                    st.rerun()
                else:
                    st.warning(
                        f"Aucun patient ne porte l'identifiant #{int(pid)} : "
                        "aucune modification enregistrée."
                    )


try:
    model = load_model()
except Exception as exc:
    print(
        f"[app] Échec au démarrage lors du chargement du modèle principal : "
        f"{type(exc).__name__}: {exc}",
        file=sys.stderr,
    )
    st.error(
        "Le modèle d'analyse principal est indisponible. "
        "Veuillez contacter l'administrateur."
    )
    st.stop()

# ── SIDEBAR ────────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div class="sidebar-logo">
    <span class="logo-icon">🫁</span>
    <div class="logo-title">Diagnostic IA</div>
    <div class="logo-subtitle">Radiographie Pulmonaire</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    f"<div style='color:#90caf9;font-size:13px;margin:4px 0 8px 0;'>"
    f"Connecté : <b>{html.escape(st.session_state.get('user_email', '—'))}</b>"
    f"</div>",
    unsafe_allow_html=True,
)
if st.sidebar.button("🚪 Se déconnecter", key="logout_button"):
    auth.sign_out()
    st.session_state.pop("authenticated", None)
    st.session_state.pop("user_email", None)
    st.session_state.pop("auth_token", None)
    st.rerun()

page = st.sidebar.radio(
    "Navigation",
    ["🩺 Nouvelle Analyse", "📋 Historique Patients", "📊 Statistiques"],
    index=0,
)

# ═══════════════════════════════════════════════════════════════
# PAGE 1
# ═══════════════════════════════════════════════════════════════
if page == "🩺 Nouvelle Analyse":

    st.markdown("<h1 style='text-align:center;'>Diagnostic Médical par Rayons X</h1>",
                unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#5c6b7a;margin-top:-10px;'>"
                "Analyse par intelligence artificielle (DenseNet121)</p>",
                unsafe_allow_html=True)

    st.markdown('<div class="section-title">Informations du Patient</div>',
                unsafe_allow_html=True)

    # ── Analysis mode (Phase 15d) — outside the form on purpose ────
    # Form widgets do not trigger reruns until the form is submitted,
    # so the experimental warning below must react immediately when the
    # user picks the detailed mode.
    analysis_mode = st.radio(
        "Mode d'analyse",
        [
            "🩺 Détection standard (Normal / Pneumonie)",
            "🔬 Détection détaillée (Normal / Bactérienne / Virale) — expérimental",
        ],
        index=0,
        horizontal=True,
        key="analysis_mode",
    )
    if "détaillée" in analysis_mode:
        st.caption(
            "⚠️ Mode expérimental : les étiquettes Bactérienne / Virale "
            "proviennent de la convention de nommage du dataset Kaggle, "
            "pas d'un diagnostic radiologique confirmé. La classe Virale "
            "est la moins fiable (rappel ≈ 0.72 sur le set de test)."
        )

    with st.form("patient_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            nom = st.text_input("Nom *")
            prenom = st.text_input("Prénom *")
            age = st.number_input("Âge *", 1, 120, 30)

        with col2:
            sexe = st.selectbox("Sexe", ["Masculin", "Féminin"])
            telephone = st.text_input("Téléphone")
            medecin = st.text_input("Médecin")

        with col3:
            date_examen = st.date_input("Date", value=date.today())
            notes = st.text_area("Notes", height=100)

        uploaded_file = st.file_uploader("Radiographie", type=["jpg", "jpeg", "png"])

        submitted = st.form_submit_button("Lancer l'analyse")

    # ── RESULT ───────────────────────────────────────────────
    if submitted:

        if not nom or not prenom:
            st.error("Nom et prénom obligatoires")

        elif uploaded_file is None:
            st.error("Image requise")

        else:
            image = Image.open(uploaded_file).convert("RGB")

            col_img, col_res = st.columns([1, 2])

            with col_img:
                st.markdown('<div class="section-title">Radiographie</div>',
                            unsafe_allow_html=True)
                st.image(image, width="stretch")

            with col_res:

                with st.spinner("Analyse de la radiographie en cours..."):
                    try:
                        img = image.resize((config.IMG_SIZE, config.IMG_SIZE))
                        img = np.array(img) / 255.0
                        img = np.expand_dims(img, axis=0)

                        detailed_mode = "détaillée" in analysis_mode

                        if detailed_mode:
                            # 3-class model: argmax over 3 softmax
                            # probabilities (no threshold — see Phase 15c).
                            v3 = load_model_v3()
                            if v3 is None:
                                raise RuntimeError(
                                    "Le modèle détaillé (v3) n'est pas "
                                    "disponible : placez "
                                    "chest_xray_model_v3.keras dans model/ "
                                    "(voir README — entraînement Colab)."
                                )
                            probs = v3.predict(img, verbose=0)[0]
                            class_idx = int(np.argmax(probs))
                            label_en = V3_CLASSES[class_idx]
                            result = {
                                "BACTERIA": config.RESULT_BACTERIA,
                                "NORMAL": config.RESULT_NORMAL,
                                "VIRUS": config.RESULT_VIRUS,
                            }[label_en]
                            is_pneu = label_en in ("BACTERIA", "VIRUS")
                            conf = float(probs[class_idx]) * 100
                            gradcam_overlay = generate_gradcam(
                                v3, image, class_index=class_idx
                            )
                        else:
                            # Binary model with the tuned threshold (0.70).
                            pred = model.predict(img, verbose=0)[0][0]
                            is_pneu = pred > config.THRESHOLD
                            conf = pred * 100 if is_pneu else (1 - pred) * 100
                            result = (config.RESULT_PNEUMONIA if is_pneu
                                      else config.RESULT_NORMAL)
                            gradcam_overlay = generate_gradcam(model, image)
                    except Exception as exc:
                        print(
                            f"[app] Erreur lors de l'analyse IA : "
                            f"{type(exc).__name__}: {exc}",
                            file=sys.stderr,
                        )
                        st.error(
                            "Une erreur est survenue lors de l'analyse de la "
                            "radiographie. Veuillez vérifier que le modèle "
                            "sélectionné est bien disponible."
                        )
                        st.stop()

                # ── Result + Grad-CAM in tabs (Phase 18, option A) ──────
                # The verdict and the PDF button live together in the
                # first tab; explainability becomes an opt-in second tab.
                tab_result, tab_heatmap = st.tabs(
                    ["📊 Résultat", "🔥 Carte de chaleur"]
                )
                with tab_result:
                    if detailed_mode and result == config.RESULT_BACTERIA:
                        st.markdown(f"<div class='result-bacteria'>🦠 Bactérienne — {conf:.2f}%</div>",
                                    unsafe_allow_html=True)
                    elif detailed_mode and result == config.RESULT_VIRUS:
                        st.markdown(f"<div class='result-virus'>🧬 Virale — {conf:.2f}%</div>",
                                    unsafe_allow_html=True)
                    elif is_pneu:
                        st.markdown(f"<div class='result-pneumonia'>⚠️ Pneumonie — {conf:.2f}%</div>",
                                    unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='result-normal'>✅ Normal — {conf:.2f}%</div>",
                                    unsafe_allow_html=True)

                with tab_heatmap:
                    # Explainability: heatmap of the regions that influenced
                    # the prediction (only if Grad-CAM produced an overlay).
                    if gradcam_overlay is not None:
                        st.image(gradcam_overlay, width="stretch",
                                 caption="Régions influençant la prédiction "
                                         "(rouge = forte contribution)")
                    else:
                        st.info(
                            "Carte de chaleur indisponible pour cette analyse."
                        )

            # ── Prepare the X-ray for storage ──────────────────────────
            # The upload is normalised to PNG (lossless): the stored
            # radiograph is pixel-identical to what was analysed.
            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")
            image_png = image_buffer.getvalue()

            # ── Persist the record ──────────────────────────────────────
            # The analysis result stays visible even when the database is
            # unreachable: the error is reported, not a traceback.
            try:
                patient_id = save_patient(
                    nom, prenom, age, sexe, telephone, medecin,
                    date_examen.strftime("%d/%m/%Y"), result, conf, notes,
                    image_bytes=image_png,
                )
            except DatabaseError as exc:
                patient_id = None
                print(
                    f"[app] Impossible d'enregistrer le patient : "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                st.error(
                    "L'analyse a réussi, mais le dossier patient n'a pas pu "
                    "être enregistré dans la base de données."
                )
                st.toast("Enregistrement impossible", icon="⚠️")

            if patient_id is not None:
                st.success(f"Patient enregistré #{patient_id}")
                # Ephemeral confirmation in the top-right corner, next to
                # the persistent banner above (a toast lasts a few seconds).
                st.toast(f"Patient #{patient_id} enregistré", icon="✅")

                # Storage is best effort: if the upload failed, the record
                # is fine but the fiche will have no radiograph — say so.
                try:
                    saved_row = get_patient_by_id(patient_id)
                except DatabaseError:
                    saved_row = None
                if (saved_row is not None and len(saved_row) > 12
                        and not saved_row[12]):
                    st.warning(
                        "La radiographie n'a pas pu être stockée : le "
                        "patient est enregistré sans image."
                    )

                # ── PDF report download ───────────────────────────────
                # Builds the medical report via the existing
                # generate_pdf_report() and offers it for download. The
                # report includes the patient info, the AI result +
                # confidence, and the uploaded X-ray.
                patient_info = {
                    "nom": nom,
                    "prenom": prenom,
                    "age": age,
                    "sexe": sexe,
                    "telephone": telephone,
                    "medecin": medecin,
                    "date_examen": date_examen.strftime("%d/%m/%Y"),
                    "notes": notes,
                }
                try:
                    pdf_bytes = generate_pdf_report(
                        patient_info=patient_info,
                        resultat=result,
                        confiance=float(conf),
                        image_pil=image,
                    )
                    st.toast("Rapport PDF généré", icon="📄")
                    # Append the download button inside the first tab
                    # (re-entering the tab context appends into it).
                    with tab_result:
                        st.download_button(
                            label="📄 Télécharger le rapport PDF",
                            data=pdf_bytes,
                            file_name=_pdf_report_filename(prenom, nom, int(patient_id)),
                            mime="application/pdf",
                        )
                except Exception as exc:
                    print(
                        f"[app] Impossible de générer le rapport PDF : "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    st.warning(
                        "Le rapport PDF n'a pas pu être généré pour cette analyse."
                    )
            else:
                st.info(
                    "Le rapport PDF n'est pas disponible tant que le patient "
                    "n'est pas enregistré."
                )

# ═══════════════════════════════════════════════════════════════
# PAGE 2
# ═══════════════════════════════════════════════════════════════
elif page == "📋 Historique Patients":

    st.markdown("<h1>📋 Historique Patients</h1>", unsafe_allow_html=True)

    # ── Clear the table selection requested by a previous run ─────────────
    # Streamlit refuses writes to a widget's state once the widget has been
    # instantiated in the same run, so the reset asked for by the fiche's close
    # button is applied here, *before* the table exists. Row selection is
    # persistent widget state: without this reset the stale selection would
    # reopen the fiche on the next rerun.
    if st.session_state.pop("_clear_history_selection", False):
        st.session_state["history_table"] = {"selection": {"rows": [], "columns": []}}

    # A successful deletion asks for a fresh confirmation checkbox (see
    # _CLEAR_DELETE_FORM_KEY). Reset here, before the widget is created, for the
    # same reason as the table selection above.
    if st.session_state.pop(_CLEAR_DELETE_FORM_KEY, False):
        st.session_state.pop("delete_confirm_checkbox", None)

    # Confirmation of the previous action (deletion), rendered even when no
    # fiche is open — render_patient_detail only draws inside an open fiche.
    _page_flash = st.session_state.pop(_PAGE_FLASH_KEY, None)
    if _page_flash:
        st.success(_page_flash)
        # Ephemeral toast next to the persistent banner (deletion feedback).
        st.toast(_page_flash, icon="🗑️")

    patients = _fetch_patients()

    if patients is None:
        # The error banner has already been rendered by _fetch_patients;
        # skip the rest so a broken connection is not mistaken for an
        # empty database.
        pass
    elif not patients:
        st.info("Aucun patient enregistré pour le moment.")
    else:

        columns = ["ID","Nom","Prénom","Âge","Sexe","Téléphone","Médecin",
                   "Date examen","Résultat","Confiance","Notes","Créé"]

        # image_path (13th column) is excluded from the table: only the
        # fiche displays the stored radiograph.
        df = pd.DataFrame([row[:12] for row in patients], columns=columns)

        # ── Per-column search ───────────────────────────────────
        st.markdown('<div class="section-title">Recherche</div>', unsafe_allow_html=True)
        search_col, search_val = st.columns([1, 3])
        with search_col:
            col_choice = st.selectbox("Colonne", columns[1:], index=0)
        with search_val:
            search_text = st.text_input("Valeur recherchée", placeholder="Saisir du texte...")

        if search_text:
            mask = df[col_choice].astype(str).str.lower().str.contains(search_text.lower(), na=False)
            df = df[mask]
            if df.empty:
                st.warning("Aucun résultat pour cette recherche.")

        # ── Pagination ───────────────────────────────────────────
        PAGE_SIZE = 10
        total_rows = len(df)
        if total_rows > PAGE_SIZE:
            total_pages = (total_rows + PAGE_SIZE - 1) // PAGE_SIZE
            page_num = st.number_input("Page", 1, total_pages, 1)
            start = (page_num - 1) * PAGE_SIZE
            end = start + PAGE_SIZE
            df_page = df.iloc[start:end]
            st.caption(f"Affichage {start + 1}–{min(end, total_rows)} sur {total_rows} patients")
        else:
            df_page = df

        # ── Styled table ─────────────────────────────────────────
        def color(val):
            v = str(val)
            if v == config.RESULT_PNEUMONIA:
                return "color:#c62828;font-weight:bold"
            if v == config.RESULT_BACTERIA:
                return "color:#e65100;font-weight:bold"
            if v == config.RESULT_VIRUS:
                return "color:#6a1b9a;font-weight:bold"
            return "color:#2e7d32;font-weight:bold"

        df_page = df_page.reset_index(drop=True)

        selection_event = None
        if not df_page.empty:
            styled = df_page.style.map(color, subset=["Résultat"])
            selection_event = st.dataframe(
                styled,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="history_table",
            )
            st.caption("Cliquez sur une ligne du tableau pour ouvrir la fiche du patient.")

        # ── Open the detail view when a row is clicked ────────────
        # Row selection is *persistent* widget state, so a stale selection can
        # be re-delivered on reruns the user did not trigger by clicking the
        # table. The close button resets the selection (through the
        # "_clear_history_selection" flag consumed at the top of this page), so
        # any selection observed here is a genuine click and opens the fiche for
        # the clicked row. Clicking the same row again after closing also works,
        # because the selection was cleared in between.
        selected_positions = _selected_row_positions(selection_event)
        if selected_positions and selected_positions[0] < len(df_page):
            st.session_state["detail_patient_id"] = int(
                df_page.iloc[selected_positions[0]]["ID"]
            )

        # ── Manual lookup (works even when the table is filtered) ─
        lookup_left, lookup_right = st.columns([3, 1])
        with lookup_left:
            lookup_id = st.number_input(
                "Ouvrir une fiche par identifiant",
                min_value=1,
                step=1,
                key="detail_lookup_id",
            )
        with lookup_right:
            st.write("")
            if st.button("🔍 Voir la fiche", key="detail_lookup_button"):
                st.session_state["detail_patient_id"] = int(lookup_id)

        # ── Detail panel (uses the previously unused get_patient_by_id) ──
        if st.session_state.get("detail_patient_id") is not None:
            render_patient_detail(int(st.session_state["detail_patient_id"]))
            if st.button("✖ Fermer la fiche", key="detail_close_button"):
                st.session_state["detail_patient_id"] = None
                # Ask the next run to clear the table's row selection, so the
                # stale selection cannot reopen the fiche.
                st.session_state["_clear_history_selection"] = True
                st.rerun()

        # ── Delete section (two-step confirmation) ───────────────
        # Deletion is irreversible, so the flow forces two deliberate steps:
        # (1) load the record, so the user sees *who* they are about to delete
        # (name, exam date, AI verdict), then (2) tick an explicit confirmation
        # checkbox that unlocks the destructive button.
        # Keyed container so CSS can give the delete expander its red
        # identity without affecting the neutral expanders (edit form).
        with st.container(key="delete_zone"):
            with st.expander("🗑️ Supprimer un patient"):
                st.caption(
                    "Suppression définitive : vérifiez d'abord la fiche, puis cochez "
                    "la case de confirmation pour déverrouiller le bouton."
                )

                del_left, del_right = st.columns([3, 1])
                with del_left:
                    del_id = st.number_input(
                        "ID du patient", min_value=1, step=1, key="delete_patient_id"
                    )
                with del_right:
                    st.write("")
                    if st.button("🔍 Vérifier", key="delete_load_button"):
                        st.session_state["delete_preview_id"] = int(del_id)

                # Step 1 — identify the record. The preview lives in session
                # state so it survives the reruns triggered by the checkbox.
                preview_id = st.session_state.get("delete_preview_id")
                if preview_id is None:
                    st.info("Saisissez un identifiant puis cliquez sur « 🔍 Vérifier ».")
                else:
                    try:
                        patient = get_patient_by_id(int(preview_id))
                    except DatabaseError as exc:
                        print(
                            f"[app] Impossible de lire le patient #{preview_id} "
                            f"(aperçu suppression) : {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                        )
                        st.error(
                            f"Impossible de vérifier le dossier du patient "
                            f"#{int(preview_id)} pour le moment."
                        )
                        patient = None

                    if patient is None:
                        st.warning(f"Aucun patient ne porte l'identifiant #{preview_id}.")
                    else:
                        (
                            _pid, nom, prenom, _age, _sexe, _telephone,
                            _medecin, date_examen, resultat, confiance, _notes, _created,
                            _image_path,
                        ) = patient

                        # Single-line HTML block (a blank line would leak markup).
                        st.markdown(
                            '<div class="delete-preview">'
                            '<div class="delete-preview-title">🗑️ Patient '
                            f'#{int(preview_id)} — {html.escape(_fmt(prenom))} '
                            f'{html.escape(_fmt(nom))}</div>'
                            '<div class="delete-preview-meta">'
                            f'Examen du {html.escape(_fmt(date_examen))} · '
                            f'{html.escape(str(resultat))} — {float(confiance):.2f}%'
                            '</div></div>',
                            unsafe_allow_html=True,
                        )

                        # Step 2 — explicit gate: the destructive button stays
                        # disabled until the checkbox is ticked.
                        confirmed = st.checkbox(
                            "Je confirme la suppression définitive de ce patient",
                            key="delete_confirm_checkbox",
                        )
                        if st.button(
                            "Supprimer définitivement",
                            type="primary",
                            disabled=not confirmed,
                            key="delete_execute_button",
                        ):
                            try:
                                removed = delete_patient(int(preview_id))
                            except DatabaseError as exc:
                                print(
                                    f"[app] Erreur lors de la suppression du "
                                    f"patient #{preview_id} : "
                                    f"{type(exc).__name__}: {exc}",
                                    file=sys.stderr,
                                )
                                st.error(
                                    "La suppression du dossier patient a échoué. "
                                    "Veuillez réessayer dans quelques instants."
                                )
                            else:
                                if not removed:
                                    st.warning(
                                        f"Aucune suppression : le patient "
                                        f"#{int(preview_id)} n'existe plus."
                                    )
                                else:
                                    # Confirmation on the next run, fresh
                                    # checkbox, and close the fiche if it
                                    # shows this patient.
                                    st.session_state[_PAGE_FLASH_KEY] = (
                                        f"Patient #{int(preview_id)} "
                                        f"({_fmt(prenom)} {_fmt(nom)}) supprimé."
                                    )
                                    st.session_state["delete_preview_id"] = None
                                    st.session_state[_CLEAR_DELETE_FORM_KEY] = True
                                    if st.session_state.get("detail_patient_id") == int(preview_id):
                                        st.session_state["detail_patient_id"] = None
                                        st.session_state["_clear_history_selection"] = True
                                    st.rerun()

# ═══════════════════════════════════════════════════════════════
# PAGE 3
# ═══════════════════════════════════════════════════════════════
else:

    st.markdown("<h1>📊 Statistiques</h1>", unsafe_allow_html=True)

    with st.spinner("Chargement des statistiques..."):
        try:
            stats = get_stats()
        except DatabaseError as exc:
            print(
                f"[app] Impossible de charger les statistiques : "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            st.error(
                "Impossible de charger les statistiques pour le moment. "
                "Veuillez réessayer dans quelques instants."
            )
            st.stop()

    patients = _fetch_patients()
    if patients is None:
        # Error banner already rendered by _fetch_patients.
        st.stop()

    # ── Custom metric cards ────────────────────────────────────
    st.markdown('<div class="section-title">Vue d\'ensemble</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    # Global pneumonia rate = binary legacy rows + both detailed classes.
    pneu_total = stats["pneumonie"] + stats["bacterienne"] + stats["virale"]
    taux = (pneu_total / stats["total"] * 100) if stats["total"] else 0

    c1.markdown(f'''<div class="metric-card metric-blue">
        <div class="metric-label">Total</div>
        <div class="metric-value">{stats["total"]}</div>
    </div>''', unsafe_allow_html=True)

    c2.markdown(f'''<div class="metric-card metric-red">
        <div class="metric-label">Pneumonie (binaire)</div>
        <div class="metric-value">{stats["pneumonie"]}</div>
    </div>''', unsafe_allow_html=True)

    c3.markdown(f'''<div class="metric-card metric-green">
        <div class="metric-label">Normal</div>
        <div class="metric-value">{stats["normal"]}</div>
    </div>''', unsafe_allow_html=True)

    c4.markdown(f'''<div class="metric-card metric-purple">
        <div class="metric-label">Taux Pneumonie global</div>
        <div class="metric-value">{taux:.1f}%</div>
    </div>''', unsafe_allow_html=True)

    # Detailed-mode cards (experimental labels).
    d1, d2, _d3 = st.columns(3)
    d1.markdown(f'''<div class="metric-card metric-amber">
        <div class="metric-label">Bactérienne (exp.)</div>
        <div class="metric-value">{stats["bacterienne"]}</div>
    </div>''', unsafe_allow_html=True)

    d2.markdown(f'''<div class="metric-card metric-violet">
        <div class="metric-label">Virale (exp.)</div>
        <div class="metric-value">{stats["virale"]}</div>
    </div>''', unsafe_allow_html=True)

    # ── Chart (uses column name, not positional index) ─────────
    if patients:
        st.markdown('<div class="section-title">Répartition des résultats</div>',
                    unsafe_allow_html=True)
        # image_path (13th column) excluded from statistics DataFrames.
        df = pd.DataFrame([row[:12] for row in patients],
                          columns=["ID", "Nom", "Prénom", "Âge", "Sexe",
                                   "Téléphone", "Médecin", "Date examen",
                                   "Résultat", "Confiance", "Notes", "Créé"])
        st.bar_chart(df["Résultat"].value_counts())

        # ── Time series: patients analysed per day/week ──────────
        # "Créé" comes from Supabase as "YYYY-MM-DD HH:MM:SS" (normalized by
        # database._row_to_tuple); unparseable values are ignored rather than
        # crashing the page.
        st.markdown('<div class="section-title">Activité dans le temps</div>',
                    unsafe_allow_html=True)
        try:
            created = pd.to_datetime(df["Créé"], errors="coerce").dropna()
        except Exception:
            created = pd.Series(dtype="datetime64[ns]")

        if created.empty:
            st.info("Aucune date d'enregistrement exploitable pour le graphique temporel.")
        else:
            granularity = st.radio(
                "Granularité",
                ["Par jour", "Par semaine"],
                horizontal=True,
                key="stats_granularity",
            )
            if granularity == "Par jour":
                series = created.dt.date.value_counts().sort_index()
                axis_label = "Date"
            else:
                # ISO weeks starting on Monday (to_period("W").start_time).
                series = (
                    created.dt.to_period("W")
                    .dt.start_time.dt.date.value_counts().sort_index()
                )
                axis_label = "Semaine du"
            st.line_chart(series.rename("Patients"),
                          x_label=axis_label, y_label="Patients")
            if len(series) == 1:
                st.caption("Les données couvrent une seule "
                           + ("journée." if granularity == "Par jour" else "semaine."))

        # ── Age distribution ────────────────────────────────────
        st.markdown('<div class="section-title">Répartition par âge</div>',
                    unsafe_allow_html=True)
        ages = pd.to_numeric(df["Âge"], errors="coerce").dropna()
        # A histogram over one or two patients is noise, not signal.
        MIN_PATIENTS_AGE_HIST = 3
        if len(ages) < MIN_PATIENTS_AGE_HIST:
            st.info(
                f"Pas encore assez de patients pour la répartition par âge "
                f"(minimum {MIN_PATIENTS_AGE_HIST} enregistrés)."
            )
        else:
            # 10-year buckets: 0-9, 10-19, ..., 90-99, 100+.
            bins = list(range(0, 101, 10)) + [131]
            labels = [f"{b}-{b + 9} ans" for b in range(0, 100, 10)] + ["100+ ans"]
            binned = pd.cut(ages, bins=bins, labels=labels, right=False)
            # reindex() forces the natural bin order (alphabetical sorting
            # would put "100+ ans" before "10-19 ans").
            counts = binned.value_counts().reindex(labels).fillna(0).astype(int)
            st.bar_chart(counts.rename("Patients"),
                         x_label="Tranche d'âge", y_label="Patients")
    else:
        st.info("Aucun patient enregistré : aucune statistique à afficher.")

# ── Footer (rendered on every authenticated page, below all branches) ──
st.markdown(
    '<div class="app-footer">'
    f"Medical AI · v{config.APP_VERSION} · Aide au diagnostic "
    "pulmonaire (DenseNet121) — ne remplace pas un avis médical."
    "</div>",
    unsafe_allow_html=True,
)
