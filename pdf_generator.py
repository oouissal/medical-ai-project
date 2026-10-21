from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from datetime import datetime
import html
import io

import config

# Palette couleurs
BLEU_FONCE  = colors.HexColor("#1a237e")
BLEU_MOYEN  = colors.HexColor("#1565C0")
BLEU_CLAIR  = colors.HexColor("#e3f2fd")
ROUGE       = colors.HexColor("#c62828")
ROUGE_CLAIR = colors.HexColor("#ffebee")
VERT        = colors.HexColor("#2e7d32")
VERT_CLAIR  = colors.HexColor("#e8f5e9")
GRIS_CLAIR  = colors.HexColor("#f5f5f5")
GRIS        = colors.HexColor("#9e9e9e")
BLANC       = colors.white

def generate_pdf_report(patient_info: dict, resultat: str, confiance: float, image_pil=None) -> bytes:
    """
    Génère un rapport PDF médical complet.

    patient_info: dict avec clés → nom, prenom, age, sexe, telephone, medecin, date_examen, notes
    resultat: l'un des libellés de config — RESULT_PNEUMONIA (« Pneumonie »),
    RESULT_BACTERIA (« Bactérienne »), RESULT_VIRUS (« Virale ») ou
    RESULT_NORMAL (« Normal »). Les libellés Bactérienne/Virale proviennent
    de la convention de nommage du dataset Kaggle (limitation connue).
    confiance: float 0-100
    image_pil: objet PIL.Image optionnel
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    story  = []

    # ── Styles personnalisés ─────────────────────────────────────────────────
    titre_style = ParagraphStyle(
        "titre", parent=styles["Title"],
        fontSize=20, textColor=BLEU_FONCE,
        spaceAfter=4, alignment=TA_CENTER, fontName="Helvetica-Bold"
    )
    sous_titre_style = ParagraphStyle(
        "sous_titre", parent=styles["Normal"],
        fontSize=11, textColor=GRIS,
        spaceAfter=2, alignment=TA_CENTER
    )
    section_style = ParagraphStyle(
        "section", parent=styles["Heading2"],
        fontSize=13, textColor=BLEU_FONCE,
        spaceBefore=10, spaceAfter=4, fontName="Helvetica-Bold"
    )
    body_style = ParagraphStyle(
        "body", parent=styles["Normal"],
        fontSize=10, textColor=colors.black, leading=16
    )
    warning_style = ParagraphStyle(
        "warning", parent=styles["Normal"],
        fontSize=8, textColor=GRIS, alignment=TA_CENTER, fontName="Helvetica-Oblique"
    )

    # ── En-tête ──────────────────────────────────────────────────────────────
    header_data = [[
        Paragraph("🏥 <b>RAPPORT MÉDICAL</b>", titre_style),
    ]]
    header_table = Table(header_data, colWidths=[17*cm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), BLEU_FONCE),
        ("TEXTCOLOR",  (0,0), (-1,-1), BLANC),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
        ("TOPPADDING", (0,0), (-1,-1), 14),
        ("BOTTOMPADDING", (0,0), (-1,-1), 14),
        ("ROUNDEDCORNERS", [8]),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Diagnostic par Intelligence Artificielle — Radiographie Pulmonaire", sous_titre_style))
    story.append(Paragraph(f"Généré le : {datetime.now().strftime('%d/%m/%Y à %H:%M')}", sous_titre_style))
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=BLEU_MOYEN))
    story.append(Spacer(1, 0.4*cm))

    # ── Informations patient ─────────────────────────────────────────────────
    story.append(Paragraph("👤 Informations du Patient", section_style))

    def _esc(val: object, default: str = "—") -> str:
        text = "" if val is None else str(val).strip()
        return html.escape(text if text else default)

    full_name_raw = (
        f"{str(patient_info.get('prenom', '')).strip().title()} "
        f"{str(patient_info.get('nom', '')).strip().upper()}"
    ).strip()
    age_val = patient_info.get("age", "—")
    age_raw = f"{age_val} ans" if str(age_val).strip() else "—"

    cell_label_style = ParagraphStyle(
        "cell_label", parent=styles["Normal"],
        fontSize=9, textColor=colors.black, fontName="Helvetica-Bold", leading=12
    )
    cell_val_style = ParagraphStyle(
        "cell_val", parent=styles["Normal"],
        fontSize=9, textColor=colors.black, fontName="Helvetica", leading=12
    )

    patient_data = [
        [
            Paragraph("Nom complet", cell_label_style),
            Paragraph(_esc(full_name_raw), cell_val_style),
            Paragraph("Date d'examen", cell_label_style),
            Paragraph(_esc(patient_info.get("date_examen", "—")), cell_val_style),
        ],
        [
            Paragraph("Âge", cell_label_style),
            Paragraph(_esc(age_raw), cell_val_style),
            Paragraph("Sexe", cell_label_style),
            Paragraph(_esc(patient_info.get("sexe", "—")), cell_val_style),
        ],
        [
            Paragraph("Téléphone", cell_label_style),
            Paragraph(_esc(patient_info.get("telephone", "—")), cell_val_style),
            Paragraph("Médecin", cell_label_style),
            Paragraph(_esc(patient_info.get("medecin", "—")), cell_val_style),
        ],
    ]
    pt = Table(patient_data, colWidths=[3.5*cm, 5*cm, 3.5*cm, 5*cm])
    pt.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (0,-1), BLEU_CLAIR),
        ("BACKGROUND",    (2,0), (2,-1), BLEU_CLAIR),
        ("FONTNAME",      (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",      (2,0), (2,-1), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,0), (-1,-1), [BLANC, GRIS_CLAIR]),
        ("GRID",          (0,0), (-1,-1), 0.5, GRIS),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
    ]))
    story.append(pt)
    story.append(Spacer(1, 0.5*cm))

    # ── Résultat ─────────────────────────────────────────────────────────────
    story.append(Paragraph("🔬 Résultat de l'Analyse", section_style))

    normalized = resultat.strip().lower()
    is_pneumonia = normalized in {
        config.RESULT_PNEUMONIA.lower(),
        config.RESULT_BACTERIA.lower(),
        config.RESULT_VIRUS.lower(),
    }
    res_bg    = ROUGE_CLAIR if is_pneumonia else VERT_CLAIR
    res_color = ROUGE       if is_pneumonia else VERT
    # « Pneumonie », « Bactérienne » et « Virale » sont toutes féminines :
    # l'accord est donc correct pour les trois libellés.
    icone = (f"⚠️ {html.escape(resultat.upper())} DÉTECTÉE"
             if is_pneumonia
             else "✅ NORMAL — Aucune pneumonie détectée")

    res_style = ParagraphStyle(
        "res", fontSize=14, textColor=res_color,
        alignment=TA_CENTER, fontName="Helvetica-Bold"
    )
    conf_style = ParagraphStyle(
        "conf", fontSize=11, textColor=res_color,
        alignment=TA_CENTER
    )

    res_data = [[
        Paragraph(icone, res_style),
    ],[
        Paragraph(f"Confiance : {confiance:.2f}%", conf_style),
    ]]
    res_table = Table(res_data, colWidths=[17*cm])
    res_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), res_bg),
        ("BOX",           (0,0), (-1,-1), 1.5, res_color),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
        ("ROUNDEDCORNERS",[6]),
    ]))
    story.append(res_table)
    story.append(Spacer(1, 0.5*cm))

    # ── Barre de confiance ───────────────────────────────────────────────────
    barre_color = ROUGE if is_pneumonia else VERT
    barre_pct   = confiance / 100.0

    barre_data = [["Niveau de confiance du modèle"]]
    barre_table = Table(barre_data, colWidths=[17*cm])
    barre_table.setStyle(TableStyle([
        ("FONTSIZE",   (0,0), (-1,-1), 9),
        ("TEXTCOLOR",  (0,0), (-1,-1), GRIS),
        ("FONTNAME",   (0,0), (-1,-1), "Helvetica-Oblique"),
        ("TOPPADDING", (0,0), (-1,-1), 0),
        ("BOTTOMPADDING", (0,0), (-1,-1), 2),
    ]))
    story.append(barre_table)

    bar_bg = Table([[""]], colWidths=[17*cm], rowHeights=[0.4*cm])
    bar_bg.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), GRIS_CLAIR),
        ("BOX",        (0,0), (-1,-1), 0.5, GRIS),
    ]))
    story.append(bar_bg)

    bar_fill = Table([[""]], colWidths=[17*cm*barre_pct], rowHeights=[0.4*cm])
    bar_fill.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), barre_color),
    ]))
    story.append(bar_fill)
    story.append(Spacer(1, 0.5*cm))

    # ── Image radiographie ───────────────────────────────────────────────────
    if image_pil is not None:
        story.append(Paragraph("📷 Radiographie Analysée", section_style))
        img_buffer = io.BytesIO()
        image_pil.save(img_buffer, format="JPEG")
        img_buffer.seek(0)
        rl_img = RLImage(img_buffer, width=10*cm, height=10*cm)
        img_table = Table([[rl_img]], colWidths=[17*cm])
        img_table.setStyle(TableStyle([
            ("ALIGN",         (0,0), (-1,-1), "CENTER"),
            ("BACKGROUND",    (0,0), (-1,-1), colors.black),
            ("TOPPADDING",    (0,0), (-1,-1), 8),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ]))
        story.append(img_table)
        story.append(Spacer(1, 0.5*cm))

    # ── Notes médecin ────────────────────────────────────────────────────────
    notes = str(patient_info.get("notes", "") or "").strip()
    if notes:
        story.append(Paragraph("📝 Notes du Médecin", section_style))
        safe_notes = (
            html.escape(notes)
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\n", "<br/>")
        )
        notes_data = [[Paragraph(safe_notes, body_style)]]
        notes_table = Table(notes_data, colWidths=[17*cm])
        notes_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), GRIS_CLAIR),
            ("BOX",        (0,0), (-1,-1), 0.5, GRIS),
            ("TOPPADDING", (0,0), (-1,-1), 8),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
            ("LEFTPADDING",   (0,0), (-1,-1), 10),
        ]))
        story.append(notes_table)
        story.append(Spacer(1, 0.5*cm))

    # ── Recommandations ──────────────────────────────────────────────────────
    story.append(Paragraph("💡 Recommandations", section_style))
    if is_pneumonia:
        recs = [
            "• Consulter un pneumologue ou médecin spécialiste dans les plus brefs délais.",
            "• Des examens complémentaires (scanner thoracique, bilan sanguin) peuvent être nécessaires.",
            "• Surveiller la température, la respiration et l'état général du patient.",
            "• Un traitement antibiotique ou antiviral peut être prescrit selon l'étiologie.",
        ]
    else:
        recs = [
            "• Les poumons semblent normaux selon l'analyse IA.",
            "• Continuer les contrôles réguliers en cas de symptômes persistants.",
            "• Maintenir un suivi médical standard.",
        ]
    for rec in recs:
        story.append(Paragraph(rec, body_style))
    story.append(Spacer(1, 0.5*cm))

    # ── Pied de page ─────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=GRIS))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "⚠️ <b>Avertissement :</b> Ce rapport est généré par un système d'intelligence artificielle "
        "(DenseNet121) à titre d'aide au diagnostic uniquement. Il ne remplace en aucun cas "
        "l'avis d'un professionnel de santé qualifié. Toute décision médicale doit être validée par un médecin.",
        warning_style
    ))

    doc.build(story)
    return buffer.getvalue()
