import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from datetime import date
import pandas as pd
from pathlib import Path

import config
from database import (DatabaseError, delete_patient, get_all_patients,
                      get_stats, init_db, save_patient)
from pdf_generator import generate_pdf_report
from gradcam import generate_gradcam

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

# ── INIT ───────────────────────────────────────────────────────────────
# init_db() vérifie la connexion au backend Supabase. Si la configuration
# est absente ou le projet injoignable, on affiche un message clair et on
# arrête l'application au lieu de laisser remonter une erreur technique.
try:
    init_db()
except DatabaseError as exc:
    st.error(f"Base de données Supabase indisponible : {exc}")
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
        raise FileNotFoundError(
            f"Modèle introuvable : {config.MODEL_PATH}\n"
            f"Téléchargez ou entraînez le modèle avant de lancer l'application."
        )
    try:
        return tf.keras.models.load_model(str(config.MODEL_PATH))
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        raise RuntimeError(
            f"Impossible de charger le modèle depuis {config.MODEL_PATH} : {exc}"
        ) from exc

model = load_model()

# ── SIDEBAR ────────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div class="sidebar-logo">
    <span class="logo-icon">🫁</span>
    <div class="logo-title">Diagnostic IA</div>
    <div class="logo-subtitle">Radiographie Pulmonaire</div>
</div>
""", unsafe_allow_html=True)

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
                st.image(image, use_container_width=True)

            with col_res:

                with st.spinner("Analyse..."):
                    try:
                        img = image.resize((config.IMG_SIZE, config.IMG_SIZE))
                        img = np.array(img) / 255.0
                        img = np.expand_dims(img, axis=0)

                        pred = model.predict(img, verbose=0)[0][0]

                        is_pneu = pred > config.THRESHOLD
                        conf = pred * 100 if is_pneu else (1 - pred) * 100

                        result = config.RESULT_PNEUMONIA if is_pneu else config.RESULT_NORMAL

                        # Grad-CAM explainability overlay (degrades gracefully
                        # to None on any error, so the app never breaks).
                        gradcam_overlay = generate_gradcam(model, image)
                    except Exception as exc:
                        st.error(f"Erreur lors de l'analyse : {exc}")
                        st.stop()

                # ── Group result + Grad-CAM in a bordered container ──────
                st.markdown('<div class="result-container">', unsafe_allow_html=True)

                if is_pneu:
                    st.markdown(f"<div class='result-pneumonia'>⚠️ Pneumonie — {conf:.2f}%</div>",
                                unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='result-normal'>✅ Normal — {conf:.2f}%</div>",
                                unsafe_allow_html=True)

                # Explainability: heatmap of the regions that influenced the
                # prediction. Shown only if Grad-CAM produced an overlay.
                if gradcam_overlay is not None:
                    st.markdown("<div class='section-title'>Carte de chaleur (Grad-CAM)</div>",
                                unsafe_allow_html=True)
                    st.image(gradcam_overlay, use_container_width=True,
                             caption="Régions influençant la prédiction (rouge = forte contribution)")

                st.markdown('</div>', unsafe_allow_html=True)  # end result-container

            patient_id = save_patient(
                nom, prenom, age, sexe, telephone, medecin,
                date_examen.strftime("%d/%m/%Y"), result, conf, notes
            )

            st.success(f"Patient enregistré #{patient_id}")

            # ── PDF report download ───────────────────────────────────────
            # Builds the medical report via the existing generate_pdf_report()
            # and offers it for download. The report includes the patient
            # info, the AI result + confidence, and the uploaded X-ray.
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
                st.download_button(
                    label="📄 Télécharger le rapport PDF",
                    data=pdf_bytes,
                    file_name=f"rapport_{prenom}_{nom}_{patient_id}.pdf".replace(" ", "_"),
                    mime="application/pdf",
                )
            except Exception as exc:
                st.warning(f"Impossible de générer le rapport PDF : {exc}")

# ═══════════════════════════════════════════════════════════════
# PAGE 2
# ═══════════════════════════════════════════════════════════════
elif page == "📋 Historique Patients":

    st.markdown("<h1>📋 Historique Patients</h1>", unsafe_allow_html=True)

    patients = get_all_patients()

    if not patients:
        st.info("Aucun patient enregistré pour le moment.")
    else:

        columns = ["ID","Nom","Prénom","Âge","Sexe","Téléphone","Médecin",
                   "Date examen","Résultat","Confiance","Notes","Créé"]

        df = pd.DataFrame(patients, columns=columns)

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
            return "color:#c62828;font-weight:bold" if config.RESULT_PNEUMONIA in str(val) else "color:#2e7d32;font-weight:bold"

        if not df_page.empty:
            styled = df_page.style.map(color, subset=["Résultat"])
            st.dataframe(styled, use_container_width=True, hide_index=True)

        # ── Delete section ───────────────────────────────────────
        with st.expander("🗑️ Supprimer un patient"):
            pid = st.number_input("ID du patient", min_value=1, step=1)
            if st.button("Supprimer", type="secondary"):
                try:
                    delete_patient(int(pid))
                    st.success(f"Patient #{int(pid)} supprimé.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Erreur lors de la suppression : {exc}")

# ═══════════════════════════════════════════════════════════════
# PAGE 3
# ═══════════════════════════════════════════════════════════════
else:

    st.markdown("<h1>📊 Statistiques</h1>", unsafe_allow_html=True)

    stats = get_stats()
    patients = get_all_patients()

    # ── Custom metric cards ────────────────────────────────────
    st.markdown('<div class="section-title">Vue d\'ensemble</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    taux = (stats["pneumonie"] / stats["total"] * 100) if stats["total"] else 0

    c1.markdown(f'''<div class="metric-card metric-blue">
        <div class="metric-label">Total</div>
        <div class="metric-value">{stats["total"]}</div>
    </div>''', unsafe_allow_html=True)

    c2.markdown(f'''<div class="metric-card metric-red">
        <div class="metric-label">Pneumonie</div>
        <div class="metric-value">{stats["pneumonie"]}</div>
    </div>''', unsafe_allow_html=True)

    c3.markdown(f'''<div class="metric-card metric-green">
        <div class="metric-label">Normal</div>
        <div class="metric-value">{stats["normal"]}</div>
    </div>''', unsafe_allow_html=True)

    c4.markdown(f'''<div class="metric-card metric-purple">
        <div class="metric-label">Taux Pneumonie</div>
        <div class="metric-value">{taux:.1f}%</div>
    </div>''', unsafe_allow_html=True)

    # ── Chart (uses column name, not positional index) ─────────
    if patients:
        st.markdown('<div class="section-title">Répartition des résultats</div>',
                    unsafe_allow_html=True)
        df = pd.DataFrame(patients, columns=["ID", "Nom", "Prénom", "Âge", "Sexe",
                                             "Téléphone", "Médecin", "Date examen",
                                             "Résultat", "Confiance", "Notes", "Créé"])
        st.bar_chart(df["Résultat"].value_counts())
    else:
        st.info("Aucune donnée disponible pour le graphique.")