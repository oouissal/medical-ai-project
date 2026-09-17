import sqlite3
import os
from datetime import datetime

import config

# Use the centralized, absolute path so the DB is found regardless of CWD.
DB_PATH = str(config.DB_PATH)

def init_db():
    """Initialise la base de données et crée les tables si elles n'existent pas."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nom TEXT NOT NULL,
            prenom TEXT NOT NULL,
            age INTEGER NOT NULL,
            sexe TEXT NOT NULL,
            telephone TEXT,
            medecin TEXT,
            date_examen TEXT NOT NULL,
            resultat TEXT NOT NULL,
            confiance REAL NOT NULL,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_patient(nom, prenom, age, sexe, telephone, medecin, date_examen, resultat, confiance, notes=""):
    """Enregistre un nouveau patient dans la base de données."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO patients (nom, prenom, age, sexe, telephone, medecin, date_examen, resultat, confiance, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (nom, prenom, age, sexe, telephone, medecin, date_examen, resultat, confiance, notes))
    patient_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return patient_id

def get_all_patients():
    """Retourne tous les patients triés par date décroissante."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, nom, prenom, age, sexe, telephone, medecin, date_examen, resultat, confiance, notes, created_at
        FROM patients
        ORDER BY created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_patient_by_id(patient_id):
    """Retourne un patient par son ID."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE id = ?", (patient_id,))
    row = cursor.fetchone()
    conn.close()
    return row

def get_stats():
    """Retourne les statistiques globales.

    Counts use :data:`config.RESULT_PNEUMONIA` / :data:`config.RESULT_NORMAL`
    so they can never drift from the label actually saved by the app.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM patients")
    total = cursor.fetchone()[0]
    cursor.execute(
        "SELECT COUNT(*) FROM patients WHERE resultat = ?",
        (config.RESULT_PNEUMONIA,),
    )
    pneumonie = cursor.fetchone()[0]
    cursor.execute(
        "SELECT COUNT(*) FROM patients WHERE resultat = ?",
        (config.RESULT_NORMAL,),
    )
    normal = cursor.fetchone()[0]
    conn.close()
    return {"total": total, "pneumonie": pneumonie, "normal": normal}

def delete_patient(patient_id):
    """Supprime un patient par son ID."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
    conn.commit()
    conn.close()
