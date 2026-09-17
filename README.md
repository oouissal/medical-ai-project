# Medical AI — Diagnostic de Pneumonie par Rayons X

Application web d'aide au diagnostic médical qui détecte la **pneumonie** sur des radiographies thoraciques à l'aide d'un réseau de neurones convolutifs (DenseNet121 en transfer learning). L'outil affiche la prédiction, une **carte de chaleur Grad-CAM** expliquant les régions influençant la décision, enregistre le patient en base de données, et permet de **télécharger un rapport PDF**.

> ⚠️ **Avertissement médical** : Ce projet est un outil **d'aide au diagnostic** à but éducatif. Il **ne remplace en aucun cas l'avis d'un professionnel de santé qualifié**. Toute décision médicale doit être validée par un médecin.

---

## 📋 Table des matières

- [À propos](#-à-propos)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Carte du modèle (Model Card)](#-carte-du-modèle-model-card)
- [Avertissement médical](#-avertissement-médical)
- [Crédits](#-crédits)

---

## 🎯 À propos

### Problème résolu
La pneumonie est une cause majeure de mortalité, en particulier chez les enfants et les personnes âgées. Le diagnostic repose sur l'interprétation de radiographies thoraciques, qui nécessite une expertise radiologique non toujours disponible. Ce projet fournit un **système d'aide au diagnostic** capable de classer une radiographie thoracique en **NORMAL** ou **PNEUMONIA** et de produire un rapport exportable.

### Utilisateurs cibles
- Médecins et cliniciens souhaitant un **second avis rapide** sur une radiographie thoracique.
- Contextes à ressources limitées où l'accès à un radiologue est restreint.
- Fins éducatives et de démonstration (portfolio / projet de fin d'études).

### Flux utilisateur complet
1. Lancer l'application Streamlit (`streamlit run app.py`).
2. Onglet **« Nouvelle Analyse »** : remplir les informations du patient (nom, prénom, âge, sexe, téléphone, médecin, date, notes) et téléverser une radiographie (JPG/PNG).
3. Cliquer **« Lancer l'analyse »** : le modèle prédit **Pneumonie / Normal** avec un pourcentage de confiance, et affiche une **carte de chaleur Grad-CAM** superposée à la radiographie.
4. Le patient est enregistré dans la base de données locale.
5. Un bouton **« Télécharger le rapport PDF »** génère un rapport médical complet (infos patient, résultat, confiance, image, recommandations, avertissement).
6. Onglet **« Historique Patients »** : consulter, rechercher et supprimer les patients enregistrés.
7. Onglet **« Statistiques »** : voir les totaux (Total, Pneumonie, Normal, Taux) et un graphique de répartition.

---

## 🏗️ Architecture

### Structure du projet

```
medical-ai-project/
├── app.py              # Application Streamlit (point d'entrée de l'UI)
├── config.py           # Configuration centralisée (chemins, hyperparamètres)
├── database.py         # Couche d'accès aux données SQLite
├── pdf_generator.py    # Génération du rapport PDF (ReportLab)
├── preprocess.py       # Générateurs de données (ImageDataGenerator)
├── train.py            # Pipeline d'entraînement (DenseNet121 + transfer learning)
├── evaluate.py         # Pipeline d'évaluation (métriques + matrice de confusion)
├── gradcam.py          # Explicabilité Grad-CAM (carte de chaleur)
├── clean_dataset.py    # Utilitaire de nettoyage du dataset
├── test_model.py       # Test de chargement du modèle
├── requirements.txt    # Dépendances Python (versions pinées)
├── .gitignore
├── model/              # Modèles entraînés (gitignored)
│   └── chest_xray_model.keras
├── dataset/            # Dataset (gitignored — à télécharger via README)
│   └── chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}
└── outputs/            # Résultats d'évaluation (gitignored — générés)
    ├── metrics.md
    └── confusion_matrix.png
```

### Rôle des fichiers Python

| Fichier | Rôle |
|---|---|
| `app.py` | **Point d'entrée** de l'application web Streamlit. Gère l'UI (3 pages), charge le modèle, exécute l'inférence, appelle Grad-CAM, enregistre en base, et propose le téléchargement PDF. |
| `config.py` | Source unique de vérité pour les chemins (`MODEL_PATH`, `DB_PATH`, dossiers dataset) et hyperparamètres (`IMG_SIZE=224`, `THRESHOLD=0.5`, `EPOCHS`, etc.). Évite les chemins codés en dur. |
| `database.py` | Couche SQLite : `init_db`, `save_patient`, `get_all_patients`, `get_patient_by_id`, `get_stats`, `delete_patient`. Requêtes paramétrées (anti-injection). |
| `pdf_generator.py` | Génère un rapport PDF médical (en-tête, infos patient, résultat, barre de confiance, image, notes, recommandations, avertissement). |
| `preprocess.py` | Construit les `ImageDataGenerator` (train avec augmentation, test/val avec rescale uniquement) depuis `config`. |
| `train.py` | Construit DenseNet121 (gelé) + tête de classification, compile (binary_crossentropy / Adam), gère le déséquilibre via `class_weight`, entraîne avec EarlyStopping + ModelCheckpoint. Sauvegarde vers `model/chest_xray_model_v2.keras`. |
| `evaluate.py` | Évalue le modèle sur le set de test : accuracy, précision, recall, F1, AUC, matrice de confusion, **sensibilité** (recall PNEUMONIA) mise en avant. Sauvegarde `outputs/metrics.md` + `outputs/confusion_matrix.png`. |
| `gradcam.py` | Grad-CAM : génère une carte de chaleur des régions influençant la prédiction, superposée à la radiographie. Dégradation gracieuse (retourne `None` en cas d'erreur). |
| `clean_dataset.py` | Utilitaire : supprime les fichiers macOS parasites (`._*`, `.DS_Store`) du dataset. |
| `test_model.py` | Test simple : vérifie que le modèle se charge depuis `config.MODEL_PATH`. |

### Flux d'exécution (upload → résultat)

```
Utilisateur (upload radiographie)
        │
        ▼
   app.py  ── Image.open + resize(224) + /255
        │
        ├──> model.predict  ──> probabilité sigmoid
        │         │
        │         └──> seuil (config.THRESHOLD=0.5) ──> "Pneumonie" / "Normal" + %
        │
        ├──> gradcam.generate_gradcam(model, image) ──> carte de chaleur overlay
        │
        ├──> database.save_patient(...)  ──> patients.db (SQLite)
        │
        └──> pdf_generator.generate_pdf_report(...) ──> st.download_button (PDF)
```

---

## 📁 Dataset

**Source :** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Paul Mooney, Kaggle.
Les images proviennent du Guangzhou Women & Children's Medical Center.

**Répartition :**

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| train | 1 341 | 3 875 | 5 216 |
| test  |   234 |   390 |   624 |
| val   |     8 |     8 |    16 |

> ⚠️ Le dataset est **gitignored** (trop volumineux pour Git). Téléchargez-le manuellement.

### Téléchargement

1. Téléchargez le dataset depuis Kaggle : [chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
2. Décompressez l'archive et placez les dossiers `train/`, `val/`, `test/` (chacun contenant `NORMAL/` et `PNEUMONIA/`) sous :
   ```
   medical-ai-project/dataset/chest_xray/
   ```
3. (Optionnel) Nettoyez les fichiers macOS parasites :
   ```bash
   python clean_dataset.py
   ```

### Modèle entraîné

Le modèle pré-entraîné (`model/chest_xray_model.keras`, ~30 Mo) est également **gitignored**. Placez-le sous `model/`. Vous pouvez soit l'entraîner vous-même avec `train.py`, soit le récupérer depuis une release / un stockage partagé.

---

## 🛠️ Installation

### Prérequis
- Python 3.13+ (testé avec Python 3.13.7 sur Windows)
- pip

### Étapes

```bash
# 1. Cloner le dépôt
git clone https://github.com/oouissal/medical-ai-project.git
cd medical-ai-project

# 2. (Recommandé) Créer un environnement virtuel
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger le dataset (voir section Dataset) et le modèle
#    -> placez-les sous dataset/chest_xray/ et model/
```

---

## ▶️ Utilisation

### Lancer l'application web

```bash
streamlit run app.py
```
L'application s'ouvre dans le navigateur (http://localhost:8501).

### Entraîner le modèle

```bash
# Entraînement complet (15 epochs par défaut — peut être long sur CPU)
python train.py

# Test rapide (1 epoch, ~200 images — vérifie le pipeline)
python train.py --quick

# Nombre d'epochs personnalisé
python train.py --epochs 10
```
Le modèle entraîné est sauvegardé dans `model/chest_xray_model_v2.keras` (le modèle original n'est jamais écrasé).

### Évaluer le modèle

```bash
# Évalue le modèle par défaut (config.MODEL_PATH) sur le set de test
python evaluate.py

# Évaluer un modèle spécifique
python evaluate.py --model model/chest_xray_model_v2.keras
```
Résultats écrits dans `outputs/metrics.md` et `outputs/confusion_matrix.png`.

---

## 🧠 Carte du modèle (Model Card)

### Architecture

- **Backbone :** DenseNet121 pré-entraîné sur ImageNet, **gelé** (transfer learning).
- **Tête de classification :** GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Dense(1, sigmoid).
- **Entrée :** 224×224×3 (RGB).
- **Sortie :** 1 neurone sigmoid (probabilité de PNEUMONIA).
- **Paramètres :** 7 037 504 non-entraînables (DenseNet121) + 131 329 entraînables (tête).

### Entraînement

- **Loss :** `binary_crossentropy`
- **Optimiseur :** Adam (learning rate = 1e-4)
- **Déséquilibre de classes :** géré via `class_weight` (NORMAL sur-pondéré ~1.94, PNEUMONIA sous-pondéré ~0.67) pour le ratio ~3:1.
- **Augmentation (train) :** rotation 20°, zoom 0.2, flip horizontal.
- **Callbacks :** EarlyStopping (patience=3, restore_best_weights) + ModelCheckpoint (save_best_only).
- **Preprocessing :** resize 224×224 + rescale 1/255 (cohérent entraînement/inférence).

### Classes

| Indice | Classe | Description |
|---|---|---|
| 0 | NORMAL | Radiographie thoracique saine |
| 1 | PNEUMONIA | Radiographie présentant une pneumonie |

### Performance (set de test, 624 images, seuil = 0.5)

| Métrique | Valeur |
|---|---|
| **Accuracy** | **87.2 %** |
| **Sensibilité (recall PNEUMONIA)** | **97.2 %** ← métrique clinique clé |
| **Spécificité (recall NORMAL)** | **70.5 %** |
| **AUC-ROC** | **0.96** |
| Précision | 84.6 % |
| F1-score | 90.5 % |

**Matrice de confusion :**

| | Prédit NORMAL | Prédit PNEUMONIA |
|---|---|---|
| **Réel NORMAL** | 165 (TN) | 69 (FP) |
| **Réel PNEUMONIA** | 11 (FN) | 379 (TP) |

### Interprétation clinique

- **Sensibilité 97.2 %** : le modèle détecte 379 des 390 cas de pneumonie — seulement **11 pneumonies manquées** (faux négatifs). C'est la métrique la plus importante pour un outil de dépistage : un faux négatif (pneumonie manquée) est cliniquement plus dangereux qu'un faux positif.
- **Spécificité 70.5 %** : 69 radiographies saines sur 234 sont à tort signalées comme pneumonie (faux positifs). Le modèle penche vers « pneumonie », ce qui est la direction d'erreur la plus sûre pour un outil d'aide au dépistage, mais implique un suivi pour ~30 % des patients sains.
- **AUC 0.96** : excellente séparabilité des classes ; un ajustement du seuil pourrait améliorer la spécificité tout en conservant une sensibilité cliniquement acceptable.

### Limites
- Déséquilibre de classes (~3:1) : la classe minoritaire (NORMAL) est moins bien détectée.
- Le set de validation est très petit (16 images) — non fiable pour le réglage d'hyperparamètres.
- Pas de distinction bactérienne vs virale (le dataset contient cette info dans les noms de fichiers).
- Risque de fuite de données par patient (plusieurs images par patient dans train/test).
- Le seuil (0.5) n'est pas optimisé pour un compromis sensibilité/spécificité clinique.

---

## ⚕️ Avertissement médical

Ce logiciel est un **outil d'aide au diagnostic** basé sur l'intelligence artificielle (DenseNet121). Il est fourni **à titre éducatif et de démonstration**. Il **ne remplace en aucun cas l'avis d'un professionnel de santé qualifié**. Toute décision médicale (diagnostic, traitement, orientation du patient) doit être **validée par un médecin**. Les prédictions de l'IA peuvent être erronées (faux positifs et faux négatifs possibles). L'utilisateur en assume l'usage responsable.

---

## 👥 Crédits

- **Réalisé par :** OUISSAL (en collaboration avec Zahira Marzaqui)
- **Encadrant :** Prof. Said Charfi
- **Dataset :** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Paul Mooney, Kaggle (Guangzhou Women & Children's Medical Center).
- **Modèle :** DenseNet121 (transfer learning, ImageNet).
- **Technologies :** TensorFlow / Keras, Streamlit, SQLite, ReportLab, scikit-learn, matplotlib.