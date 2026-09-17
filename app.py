import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from datetime import date
import pandas as pd

import config
from database import init_db, save_patient, get_all_patients, get_stats, delete_patient
from pdf_generator import generate_pdf_report
from gradcam import generate_gradcam

# ── CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diagnostic Médical IA",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    div[data-testid="stForm"] {
        background: #1e2130;
        padding: 35px !important;
        border-radius: 16px;
        border: 1px solid #2b3145;
        max-width: 1100px;
        margin: auto;
    }

    .section-title {
        color: #90caf9;
        font-size: 20px;
        font-weight: 600;
        margin-bottom: 15px;
    }

    input, textarea {
        font-size: 16px !important;
    }

    button[kind="formSubmit"] {
        width: 100%;
        padding: 12px;
        border-radius: 10px;
        background: linear-gradient(90deg, #2e7d32, #66bb6a);
        color: white;
        font-weight: bold;
    }

    .result-pneumonia {
        background: #3d1515;
        border: 2px solid #c62828;
        border-radius: 12px;
        padding: 20px;
    }

    .result-normal {
        background: #0d2b0d;
        border: 2px solid #2e7d32;
        border-radius: 12px;
        padding: 20px;
    }
</style>
""", unsafe_allow_html=True)

# ── INIT ───────────────────────────────────────────────────────────────
init_db()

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
st.sidebar.image("https://img.icons8.com/color/96/hospital.png", width=80)
st.sidebar.title("Diagnostic IA")

page = st.sidebar.radio(
    "Navigation",
    ["Nouvelle Analyse", "Historique Patients", "Statistiques"],
    index=0
)

# ═══════════════════════════════════════════════════════════════
# PAGE 1
# ═══════════════════════════════════════════════════════════════
if page == "Nouvelle Analyse":

    st.markdown("<h1 style='text-align:center;color:#90caf9;'>Diagnostic Médical par Rayons X</h1>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Informations du Patient</div>', unsafe_allow_html=True)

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

            col_img, col_res = st.columns(2)

            with col_img:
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

                if is_pneu:
                    st.markdown(f"<div class='result-pneumonia'>Pneumonie - {conf:.2f}%</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='result-normal'>Normal - {conf:.2f}%</div>", unsafe_allow_html=True)

                # Explainability: heatmap of the regions that influenced the
                # prediction. Shown only if Grad-CAM produced an overlay.
                if gradcam_overlay is not None:
                    st.markdown("<div class='section-title'>Carte de chaleur (Grad-CAM)</div>",
                                unsafe_allow_html=True)
                    st.image(gradcam_overlay, use_container_width=True,
                             caption="Régions influençant la prédiction (rouge = forte contribution)")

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
elif page == "Historique Patients":

    st.title("Historique")

    patients = get_all_patients()

    if not patients:
        st.info("Aucun patient")
    else:

        columns = ["ID","Nom","Prénom","Âge","Sexe","Téléphone","Médecin",
                   "Date examen","Résultat","Confiance","Notes","Créé"]

        df = pd.DataFrame(patients, columns=columns)

        search = st.text_input("Recherche")

        if search:
            df = df[df.astype(str).apply(lambda x: search.lower() in x.str.lower().to_string(), axis=1)]

        def color(val):
            return "color:#ef5350" if config.RESULT_PNEUMONIA in str(val) else "color:#66bb6a"

        styled = df.style.map(color, subset=["Résultat"])

        st.dataframe(styled, use_container_width=True, hide_index=True)

        with st.expander("Supprimer"):
            pid = st.number_input("ID", 1)
            if st.button("Supprimer"):
                delete_patient(int(pid))
                st.rerun()

# ═══════════════════════════════════════════════════════════════
# PAGE 3
# ═══════════════════════════════════════════════════════════════
else:

    st.title("Statistiques")

    stats = get_stats()
    patients = get_all_patients()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total", stats["total"])
    c2.metric("Pneumonie", stats["pneumonie"])
    c3.metric("Normal", stats["normal"])

    taux = (stats["pneumonie"]/stats["total"]*100) if stats["total"] else 0
    c4.metric("Taux", f"{taux:.1f}%")

    if patients:
        df = pd.DataFrame(patients)

        st.bar_chart(df[8].value_counts())