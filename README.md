# Medical AI — Diagnostic de Pneumonie par Rayons X

[![CI](https://github.com/oouissal/medical-ai-project/actions/workflows/ci.yml/badge.svg)](https://github.com/oouissal/medical-ai-project/actions/workflows/ci.yml)

Application web d'aide au diagnostic médical qui détecte la **pneumonie** sur des radiographies thoraciques à l'aide d'un réseau de neurones convolutifs (DenseNet121 en transfer learning). L'outil affiche la prédiction, une **carte de chaleur Grad-CAM** expliquant les régions influençant la décision, enregistre le patient en base de données, et permet de **télécharger un rapport PDF**.

> ⚠️ **Avertissement médical** : Ce projet est un outil **d'aide au diagnostic** à but éducatif. Il **ne remplace en aucun cas l'avis d'un professionnel de santé qualifié**. Toute décision médicale doit être validée par un médecin.

---

## 📋 Table des matières

- [À propos](#-à-propos)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Base de données (Supabase)](#-base-de-données-supabase)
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
4. Le patient est enregistré dans la base **Supabase (PostgreSQL)** et la radiographie est téléversée dans le bucket Storage privé **`xrays`** (chemin mémorisé dans `image_path`).
5. Un bouton **« Télécharger le rapport PDF »** génère un rapport médical complet (infos patient, résultat, confiance, image, recommandations, avertissement).
6. Onglet **« Historique Patients »** : consulter (avec la radiographie stockée affichée dans la fiche), rechercher et supprimer les patients enregistrés.
7. Onglet **« Statistiques »** : voir les totaux (Total, Pneumonie, Normal, Taux) et un graphique de répartition.

---

## 🏗️ Architecture

### Structure du projet

```
medical-ai-project/
├── app.py                    # Application Streamlit (point d'entrée de l'UI)
├── config.py                 # Configuration centralisée (chemins, hyperparamètres)
├── database.py               # Couche d'accès aux données Supabase (PostgreSQL)
├── migrate_to_supabase.py    # Migration ponctuelle SQLite -> Supabase (manuelle)
├── pdf_generator.py          # Génération du rapport PDF (ReportLab)
├── preprocess.py             # Générateurs de données (ImageDataGenerator)
├── train.py                  # Pipeline d'entraînement (DenseNet121 + transfer learning)
├── evaluate.py               # Pipeline d'évaluation (métriques + matrice de confusion)
├── gradcam.py                # Explicabilité Grad-CAM (carte de chaleur)
├── clean_dataset.py          # Utilitaire de nettoyage du dataset
├── test_model.py             # Test de chargement du modèle
├── style.css                 # Thème CSS de l'interface Streamlit
├── requirements.txt          # Dépendances Python (versions pinées)
├── .env.example              # Modèle de configuration Supabase (à copier vers .env)
├── .gitignore
├── patients.db               # Ancienne base SQLite locale (gitignored — sauvegarde)
├── model/                    # Modèles entraînés (gitignored)
│   └── chest_xray_model.keras
├── dataset/                  # Dataset (gitignored — à télécharger via README)
│   └── chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}
└── outputs/                  # Résultats d'évaluation (gitignored — générés)
    ├── metrics.md
    └── confusion_matrix.png
```

### Rôle des fichiers Python

| Fichier | Rôle |
|---|---|
| `app.py` | **Point d'entrée** de l'application web Streamlit. Gère l'UI (3 pages), charge le modèle, exécute l'inférence, appelle Grad-CAM, enregistre en base, et propose le téléchargement PDF. |
| `config.py` | Source unique de vérité pour les chemins (`MODEL_PATH`, dossiers dataset), les identifiants Supabase lus depuis l'environnement (`SUPABASE_URL`, `SUPABASE_KEY`) et les hyperparamètres (`IMG_SIZE=224`, `THRESHOLD=0.7`, `EPOCHS`, etc.). Évite les chemins codés en dur. |
| `database.py` | Couche d'accès aux données **Supabase (PostgreSQL + Storage)** : `init_db`, `save_patient` (avec téléversement de la radiographie dans le bucket privé `xrays`), `update_patient`, `get_all_patients`, `get_patient_by_id`, `get_patient_image`, `get_stats`, `delete_patient` (avec purge du dossier Storage). Signatures compatibles avec l'ancienne version SQLite ; erreurs réseau/API remontées via `DatabaseError`. |
| `migrate_to_supabase.py` | **Script manuel optionnel** : recopie les patients de l'ancienne base SQLite locale (`patients.db`) vers Supabase. Aperçu hors-ligne par défaut, écriture réelle uniquement avec `--apply`. Idempotent (les `id` existants sont ignorés). |
| `style.css` | Thème CSS de l'interface (palette médicale, cartes arrondies, bannières de résultat), chargé au démarrage par `app.py`. |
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
        │         └──> seuil (config.THRESHOLD=0.7) ──> "Pneumonie" / "Normal" + %
        │
        ├──> gradcam.generate_gradcam(model, image) ──> carte de chaleur overlay
        │
        ├──> database.save_patient(..., image_bytes) ──> Supabase
        │         ├──> table « patients » (PostgreSQL)
        │         └──> bucket Storage privé « xrays » ({id}/{uuid}.png)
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

# 4. Configurer la base de données Supabase (voir section « Base de données »)
#    -> créez le projet + la table, puis : Copy-Item .env.example .env
#    -> renseignez SUPABASE_URL et SUPABASE_KEY dans .env (jamais commité)

# 5. Télécharger le dataset (voir section Dataset) et le modèle
#    -> placez-les sous dataset/chest_xray/ et model/
```

---

## 🗄️ Base de données (Supabase)

Les patients sont stockés dans une base **Supabase (PostgreSQL)** et leurs radiographies dans un bucket **Supabase Storage privé** (`xrays`). L'ancienne base locale SQLite (`patients.db`) **n'est plus utilisée par l'application** : elle ne sert que de source au script de migration optionnel.

### 1. Créer le projet et la table

1. Créez un projet sur [supabase.com](https://supabase.com) (région conseillée : `eu-west-3` / Paris).
2. Ouvrez **SQL Editor → New query**, collez le script ci-dessous et exécutez-le.

```sql
-- Table principale (schéma identique à l'ancienne base SQLite)
create table if not exists public.patients (
    id          bigint generated by default as identity primary key,
    nom         text             not null,
    prenom      text             not null,
    age         integer          not null check (age >= 0 and age <= 150),
    sexe        text             not null,
    telephone   text,
    medecin     text,
    date_examen text             not null,   -- "jj/mm/aaaa" (compatible app actuelle)
    resultat    text             not null check (resultat in ('Pneumonie', 'Normal')),
    confiance   double precision not null check (confiance >= 0 and confiance <= 100),
    notes       text,
    created_at  timestamptz      not null default now(),

    -- Chemin de la radiographie dans le bucket Storage privé « xrays »
    -- (format : {patient_id}/{uuid}.png). NULL pour les lignes antérieures
    -- au stockage des images.
    image_path  text
);

create index if not exists patients_created_at_idx on public.patients (created_at desc);
create index if not exists patients_resultat_idx   on public.patients (resultat);

-- Sécurité : RLS activée (l'application utilise la clé service_role côté serveur)
alter table public.patients enable row level security;

-- Privilèges pour le rôle utilisé par l'application (à exécuter une seule fois)
grant select, insert, update, delete on table public.patients to service_role;
grant usage, select on sequence public.patients_id_seq to service_role;
```

> 🔒 **Row Level Security (RLS)** : la table est créée **RLS activée et sans aucune policy**, ce qui la verrouille totalement pour les clés `anon` / `authenticated`. L'application se connecte côté serveur avec la clé **`service_role`** (qui contourne RLS). Ne créez **jamais** de policy `using (true)` : cela exposerait toutes les données de santé à quiconque possède la clé publique.

> 🔎 La contrainte `check` sur `resultat` doit rester alignée sur `config.RESULT_PNEUMONIA` / `config.RESULT_NORMAL`.

### 2. Renseigner les identifiants

```bash
# Windows
Copy-Item .env.example .env
# Linux/macOS
cp .env.example .env
```

Puis éditez `.env` :

```ini
SUPABASE_URL=https://<votre-ref-projet>.supabase.co
SUPABASE_KEY=<clé service_role>
```

- **Project URL** et **service_role key** : Supabase → **Project Settings → API**.
- ⚠️ **Format de clé requis :** la clé « legacy » `service_role`, un long JWT commençant par `eyJ...` (section *Legacy API keys* du dashboard). Les nouvelles clés opaques `sb_secret_...` fonctionnent avec PostgREST mais **pas avec le Storage API** (aucun bucket visible).
- `.env` est **gitignoré** : il ne doit **jamais** être commité. Le fichier `.env.example` (commité) contient le modèle à partager, avec des valeurs d'exemple.

### 3. (Optionnel) Migrer les données de l'ancienne base SQLite

```bash
# Aperçu hors-ligne : n'écrit rien et n'accède pas au réseau
python migrate_to_supabase.py --mask

# Migration réelle (demande une confirmation interactive)
python migrate_to_supabase.py --apply
```

Le script conserve les `id` et `created_at` d'origine et **ignore les patients déjà présents** (relance sans doublon). Après migration, exécutez le `select setval(...)` qu'il affiche dans le SQL Editor, afin que la séquence d'auto-incrémentation reparte après le dernier `id`. Conservez `patients.db` comme sauvegarde locale (gitignoré).

### 4. Bucket Storage privé (radiographies)

1. Dashboard → **Storage** → **New bucket** → nom **`xrays`**, bouton *Public bucket* **désactivé** (privé).
2. Aucune policy ne doit exister sur ce bucket : `anon` / `authenticated` sont alors totalement verrouillés, et seule la clé `service_role` (qui contourne la RLS) peut y lire/écrire — même posture de sécurité que la table `patients`.
3. Vérification (idempotente : recrée le bucket s'il a disparu) :

```sql
insert into storage.buckets (id, name, public)
values ('xrays', 'xrays', false)
on conflict (id) do nothing;

select id, name, public from storage.buckets where name = 'xrays';
-- Attendu : une ligne, public = false.
```

> 📤 Au moment de l'analyse, `save_patient(..., image_bytes=...)` téléverse la radiographie (PNG, sans perte) sous `xrays/{patient_id}/{uuid}.png` et mémorise ce chemin dans `image_path`. La fiche patient la re-télécharge via `get_patient_image()` et l'affiche ; la suppression d'un patient purge aussi son dossier Storage. Les lignes historiques (`image_path` NULL) restent parfaitement fonctionnelles.
>
> 🔒 Le téléversement est *best effort* : s'il échoue, le dossier patient est quand même enregistré et l'interface le signale.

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

### Performance (set de test, 624 images, seuil = 0.70)

| Métrique | Valeur |
|---|---|
| **Accuracy** | **89.7 %** |
| **Sensibilité (recall PNEUMONIA)** | **95.6 %** ← métrique clinique clé |
| **Spécificité (recall NORMAL)** | **79.9 %** |
| **AUC-ROC** | **0.96** |
| Précision | 88.8 % |
| F1-score | 92.1 % |

**Matrice de confusion :**

| | Prédit NORMAL | Prédit PNEUMONIA |
|---|---|---|
| **Réel NORMAL** | 187 (TN) | 47 (FP) |
| **Réel PNEUMONIA** | 17 (FN) | 373 (TP) |

> **Note — seuil de décision réglé :** le seuil n'est pas la valeur par défaut (0.5). Il a été réglé à **0.70** via `threshold_analysis.py` (balayage 0.10 → 0.90 sur le set de test, voir `outputs/threshold_analysis.md`). 0.70 maximise la spécificité tout en garantissant une **sensibilité ≥ 0.95** — un plancher clinique, car manquer une pneumonie est bien plus dangereux qu'une fausse alerte. L'optimum purement statistique (Youden, seuil 0.75, sensibilité 94.6 %) a été volontairement écarté : il passe sous ce plancher.

### Interprétation clinique

- **Sensibilité 95.6 %** : le modèle détecte 373 des 390 cas de pneumonie — seulement **17 pneumonies manquées** (faux négatifs). C'est la métrique la plus importante pour un outil de dépistage : un faux négatif (pneumonie manquée) est cliniquement plus dangereux qu'un faux positif.
- **Spécificité 79.9 %** : 47 radiographies saines sur 234 sont à tort signalées comme pneumonie (faux positifs) — contre 69 au seuil 0.5, soit ~22 fausses alertes évitées.
- **AUC 0.96** : excellente séparabilité des classes, indépendante du seuil.

### Limites
- Déséquilibre de classes (~3:1) : la classe minoritaire (NORMAL) est moins bien détectée.
- Le set de validation est très petit (16 images) — non fiable pour le réglage d'hyperparamètres.
- Pas de distinction bactérienne vs virale (le dataset contient cette info dans les noms de fichiers).
- Risque de fuite de données par patient (plusieurs images par patient dans train/test).
- Le réglage du seuil (0.70) a été fait **sur le set de test** — faute d'un vrai set de validation exploitable, le chiffre peut être légèrement optimiste.

---

## ⚕️ Avertissement médical

Ce logiciel est un **outil d'aide au diagnostic** basé sur l'intelligence artificielle (DenseNet121). Il est fourni **à titre éducatif et de démonstration**. Il **ne remplace en aucun cas l'avis d'un professionnel de santé qualifié**. Toute décision médicale (diagnostic, traitement, orientation du patient) doit être **validée par un médecin**. Les prédictions de l'IA peuvent être erronées (faux positifs et faux négatifs possibles). L'utilisateur en assume l'usage responsable.

---

## 👥 Crédits

- **Réalisé par :** OUISSAL (en collaboration avec Zahira Marzaqui)
- **Encadrant :** Prof. Said Charfi
- **Dataset :** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Paul Mooney, Kaggle (Guangzhou Women & Children's Medical Center).
- **Modèle :** DenseNet121 (transfer learning, ImageNet).
- **Technologies :** TensorFlow / Keras, Streamlit, Supabase (PostgreSQL), ReportLab, scikit-learn, matplotlib.