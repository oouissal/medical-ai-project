"""Couche d'accès aux données — backend Supabase (PostgreSQL + Storage).

Ce module remplace l'ancien stockage SQLite local (``patients.db``).
Les signatures publiques sont **identiques** à la version SQLite, donc
``app.py`` n'a pas eu besoin de changer :

- :func:`init_db`           — vérifie la connexion au backend ;
- :func:`save_patient`      — insère un patient et renvoie son ``id`` (int).
  Optionnellement, ``image_bytes`` téléverse la radiographie (PNG) dans le
  bucket Storage privé ``xrays`` et enregistre son chemin dans ``image_path`` ;
- :func:`update_patient`    — modifie téléphone / médecin / notes d'un patient ;
- :func:`get_all_patients`  — renvoie des tuples de 13 colonnes (id → image_path) ;
- :func:`get_patient_by_id` — renvoie un tuple de 13 colonnes, ou ``None`` ;
- :func:`get_patient_image` — télécharge la radiographie (octets PNG) ou ``None`` ;
- :func:`get_stats`         — renvoie ``{"total", "pneumonie", "normal"}`` ;
- :func:`delete_patient`    — supprime un patient, renvoie ``True`` si supprimé
  (et vide son dossier Storage, au mieux).

Sécurité
--------
Les identifiants Supabase sont lus exclusivement depuis les variables
d'environnement (``.env`` local, jamais commité — voir ``.env.example``) :
aucune clé n'est codée en dur. La table ``patients`` a la Row Level Security
activée et cette couche se connecte avec la clé *service_role* (utilisation
côté serveur uniquement, jamais exposée à un navigateur). Le bucket Storage
``xrays`` est **privé et sans aucune policy** : seules les clés qui
contournent la RLS (service_role) peuvent y lire ou écrire.
"""

from __future__ import annotations

import re
import sys
import uuid
from typing import Any

import config

try:
    from postgrest.types import CountMethod
    from supabase import Client, ClientOptions, create_client
except ImportError as exc:  # pragma: no cover - dépendance manquante
    raise ImportError(
        "Le paquet 'supabase' est requis pour la base de données "
        "(installez-le avec : pip install -r requirements.txt)."
    ) from exc


# Ordre des colonnes renvoyées par les lectures. ``app.py`` construit ses
# DataFrames à partir des 12 premières colonnes (l'image est exclue des
# tableaux) et lit ``image_path`` en dernier dans la fiche patient : ne le
# changez pas sans mettre à jour l'application en même temps.
PATIENT_COLUMNS: tuple[str, ...] = (
    "id", "nom", "prenom", "age", "sexe", "telephone",
    "medecin", "date_examen", "resultat", "confiance", "notes", "created_at",
    "image_path",
)

# Colonnes administratives qu'un utilisateur peut corriger après l'analyse.
# ``resultat`` et ``confiance`` en sont volontairement exclus : ils constituent
# le compte rendu du modèle et ne doivent jamais être réécrits à la main.
# Toute modification passe par :func:`update_patient`, qui ne construit sa
# requête qu'à partir de ces trois clés (garantie structurelle, et non simple
# convention documentaire).
EDITABLE_COLUMNS: tuple[str, ...] = ("telephone", "medecin", "notes")

# Bucket Storage **privé** contenant les radiographies (créé depuis le
# dashboard Supabase, sans aucune policy publique — voir le README).
XRAY_BUCKET: str = "xrays"

# Délai (en secondes) au-delà duquel un appel Supabase est abandonné.
REQUEST_TIMEOUT: float = 15.0


class DatabaseError(RuntimeError):
    """Erreur de configuration ou de communication avec le backend Supabase."""


_client: Client | None = None


def _get_client() -> Client:
    """Crée (une seule fois) et renvoie le client Supabase partagé.

    Raises
    ------
    DatabaseError
        Si ``SUPABASE_URL`` / ``SUPABASE_KEY`` sont absents (ou restés aux
        valeurs d'exemple de ``.env.example``), ou si le client ne peut pas
        être créé.
    """
    global _client
    if _client is not None:
        return _client

    if not config.supabase_configured():
        raise DatabaseError(
            "Supabase n'est pas configuré : copiez « .env.example » vers "
            "« .env » puis renseignez SUPABASE_URL et SUPABASE_KEY "
            "(Supabase → Project Settings → API)."
        )

    try:
        _client = create_client(
            config.SUPABASE_URL,
            config.SUPABASE_KEY,
            options=ClientOptions(postgrest_client_timeout=REQUEST_TIMEOUT),
        )
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise DatabaseError(f"Impossible de créer le client Supabase : {exc}") from exc

    return _client


def _execute(request: Any, action: str) -> Any:
    """Exécute une requête PostgREST et normalise les erreurs.

    Parameters
    ----------
    request:
        Générateur de requête ``supabase`` (résultat de ``table()...``).
    action:
        Description en français de l'opération, reprise dans le message
        d'erreur (ex. « l'enregistrement du patient »).

    Raises
    ------
    DatabaseError
        Pour toute erreur réseau, d'authentification ou renvoyée par l'API
        PostgREST (contrainte SQL, table absente, etc.).
    """
    try:
        return request.execute()
    except Exception as exc:
        raise DatabaseError(
            f"Échec de {action} : {type(exc).__name__}: {exc}. "
            "Vérifiez votre connexion Internet, votre projet Supabase et "
            "les identifiants de « .env »."
        ) from exc


def _row_to_tuple(row: dict[str, Any]) -> tuple[Any, ...]:
    """Convertit une ligne Supabase (dict JSON) en tuple de 13 colonnes.

    ``created_at`` est ramené au format « AAAA-MM-JJ HH:MM:SS » pour
    conserver exactement l'affichage de l'ancienne version SQLite.
    ``image_path`` ferme le tuple (``None`` pour les lignes historiques).
    """
    values: list[Any] = []
    for column in PATIENT_COLUMNS:
        value = row.get(column)
        if column == "created_at" and value is not None:
            value = str(value)[:19].replace("T", " ")
        values.append(value)
    return tuple(values)


def init_db() -> None:
    """Vérifie que le backend Supabase est joignable et que la table répond.

    La table ``patients`` est créée une seule fois depuis le SQL Editor de
    Supabase (voir le README, section « Configuration de Supabase »). Cette
    fonction ne crée donc plus rien : elle valide la configuration afin de
    détecter immédiatement un ``.env`` manquant ou erroné.

    Raises
    ------
    DatabaseError
        Si la configuration est absente ou si l'appel réseau échoue.
    """
    _execute(
        _get_client().table(config.SUPABASE_TABLE).select("id").limit(1),
        "la vérification de la connexion Supabase",
    )


def _storage_bucket() -> Any:
    """Renvoie le proxy du bucket Storage privé ``xrays`` (client partagé)."""
    return _get_client().storage.from_(XRAY_BUCKET)


def _store_xray(patient_id: int, image_bytes: bytes) -> str | None:
    """Téléverse la radiographie dans le bucket privé et renvoie son chemin.

    Le fichier est stocké sous ``{patient_id}/{uuid}.png`` puis référencé
    dans la colonne ``image_path`` de la table. L'opération est *best
    effort* : si le téléversement ou l'écriture du chemin échoue, un
    avertissement est écrit sur ``stderr`` et ``None`` est renvoyé — le
    dossier patient, lui, est déjà enregistré et reste consultable.
    """
    path = f"{int(patient_id)}/{uuid.uuid4().hex}.png"
    try:
        _storage_bucket().upload(
            path,
            image_bytes,
            {"content-type": "image/png"},
        )
    except Exception as exc:
        print(
            f"[database] Échec du téléversement de la radiographie du "
            f"patient {patient_id} : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None
    try:
        _execute(
            _get_client()
            .table(config.SUPABASE_TABLE)
            .update({"image_path": path})
            .eq("id", int(patient_id)),
            "l'enregistrement du chemin de la radiographie",
        )
    except DatabaseError as exc:
        print(
            f"[database] Radiographie téléversée mais chemin non enregistré "
            f"pour le patient {patient_id} : {exc}",
            file=sys.stderr,
        )
        return None
    return path


_XRAY_KEY_RE = re.compile(r"^[1-9]\d*/[0-9a-f]{32}\.png$")


def _is_valid_xray_key(key: str, patient_id: int | None = None) -> bool:
    """Vérifie qu'un chemin Storage respecte strictement ``{patient_id}/{uuid32}.png``.

    Rejette tout chemin contenant ``..``, commençant par ``/``, ou ne
    correspondant pas au motif attendu (et, si ``patient_id`` est fourni,
    au préfixe ``{int(patient_id)}/``).
    """
    if not key or ".." in key or key.startswith("/"):
        return False
    if patient_id is not None:
        pattern = re.compile(rf"^{int(patient_id)}/[0-9a-f]{{32}}\.png$")
        return bool(pattern.match(key))
    return bool(_XRAY_KEY_RE.match(key))


def get_patient_image(
    image_path: str,
    patient_id: int | None = None,
) -> bytes | None:
    """Télécharge la radiographie du bucket Storage privé.

    Parameters
    ----------
    image_path:
        Chemin renvoyé par :func:`save_patient` (``{id}/{uuid}.png``).
    patient_id:
        Identifiant du patient attendu (optionnel). Si fourni, le chemin doit
        appartenir au dossier ``{patient_id}/``.

    Returns
    -------
    bytes or None
        Les octets PNG de la radiographie, ou ``None`` si le chemin est
        vide, invalide ou si le téléchargement échoue (avertissement sur
        ``stderr``).
    """
    if not image_path:
        return None
    key = str(image_path).strip()
    if not _is_valid_xray_key(key, patient_id=patient_id):
        print(
            f"[database] Chemin Storage refusé (format invalide) : {key!r}",
            file=sys.stderr,
        )
        return None
    try:
        data = _storage_bucket().download(key)
        return bytes(data)
    except Exception as exc:
        print(
            f"[database] Impossible de télécharger la radiographie "
            f"« {key} » : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None


def save_patient(
    nom: str,
    prenom: str,
    age: int,
    sexe: str,
    telephone: str,
    medecin: str,
    date_examen: str,
    resultat: str,
    confiance: float,
    notes: str = "",
    image_bytes: bytes | None = None,
) -> int:
    """Insère un nouveau patient et renvoie l'``id`` généré par PostgreSQL.

    ``resultat`` doit être ``config.RESULT_PNEUMONIA`` ou
    ``config.RESULT_NORMAL`` (contrainte CHECK côté base de données).

    Parameters
    ----------
    image_bytes:
        Radiographie au format PNG (optionnelle). Si elle est fournie, elle
        est téléversée dans le bucket privé ``xrays`` sous
        ``{id}/{uuid}.png`` et son chemin est écrit dans ``image_path``.
        Le téléversement est *best effort* : s'il échoue, le patient reste
        enregistré sans image (voir :func:`_store_xray`).
    """
    payload: dict[str, Any] = {
        "nom": nom,
        "prenom": prenom,
        "age": int(age),
        "sexe": sexe,
        "telephone": telephone,
        "medecin": medecin,
        "date_examen": date_examen,
        "resultat": resultat,
        "confiance": float(confiance),
        "notes": notes,
    }

    response = _execute(
        _get_client().table(config.SUPABASE_TABLE).insert(payload).select("id"),
        "l'enregistrement du patient",
    )

    rows = response.data or []
    if not rows or rows[0].get("id") is None:
        raise DatabaseError(
            "Supabase n'a renvoyé aucun identifiant après l'insertion du patient."
        )
    patient_id = int(rows[0]["id"])

    if image_bytes is not None:
        _store_xray(patient_id, image_bytes)
    return patient_id


def update_patient(
    patient_id: int,
    telephone: str | None = None,
    medecin: str | None = None,
    notes: str | None = None,
) -> bool:
    """Met à jour les informations administratives d'un patient.

    Seules les colonnes de :data:`EDITABLE_COLUMNS` (``telephone``, ``medecin``,
    ``notes``) peuvent être modifiées. Le résultat du modèle (``resultat``) et
    sa ``confiance`` sont protégés **structurellement** : la requête n'est
    construite qu'à partir de ces trois clés, même si un appelant tente de
    passer autre chose.

    Un paramètre laissé à ``None`` n'est pas envoyé à Supabase (mise à jour
    partielle) ; une chaîne vide efface au contraire la valeur, ce qui reste
    cohérent avec :func:`save_patient`, qui enregistre déjà ``""`` pour un
    champ laissé vide au moment de l'analyse.

    Parameters
    ----------
    patient_id:
        Identifiant du patient à modifier.
    telephone, medecin, notes:
        Nouvelles valeurs ; ``None`` laisse la colonne correspondante inchangée.

    Returns
    -------
    bool
        ``True`` si une ligne a été modifiée, ``False`` si aucun patient ne
        porte cet identifiant (même contrat que :func:`delete_patient`).

    Raises
    ------
    ValueError
        Si les trois champs valent ``None`` (rien à mettre à jour).
    DatabaseError
        En cas d'échec réseau ou d'erreur renvoyée par l'API PostgREST.
    """
    provided: dict[str, Any] = {
        "telephone": telephone,
        "medecin": medecin,
        "notes": notes,
    }
    changes: dict[str, Any] = {
        column: value for column, value in provided.items() if value is not None
    }
    if not changes:
        raise ValueError(
            "Aucun champ à mettre à jour : fournissez au moins l'un de "
            f"{', '.join(EDITABLE_COLUMNS)}."
        )

    # ``.select("id")`` force ``return=representation`` : la réponse contient
    # alors les lignes réellement modifiées, ce qui permet de distinguer une
    # mise à jour réussie d'un identifiant inexistant.
    response = _execute(
        _get_client()
        .table(config.SUPABASE_TABLE)
        .update(changes)
        .eq("id", int(patient_id))
        .select("id"),
        f"la mise à jour du patient #{patient_id}",
    )
    return bool(response.data)


def get_all_patients() -> list[tuple[Any, ...]]:
    """Renvoie tous les patients, du plus récent au plus ancien.

    Chaque ligne est un tuple de 13 colonnes dans l'ordre de
    :data:`PATIENT_COLUMNS` — même contrat que l'ancienne version SQLite
    pour les 12 premières colonnes, avec ``image_path`` en dernier
    (``None`` pour les patients sans radiographie stockée).
    """
    response = _execute(
        _get_client()
        .table(config.SUPABASE_TABLE)
        .select(",".join(PATIENT_COLUMNS))
        .order("created_at", desc=True)
        .order("id", desc=True),
        "la lecture de l'historique des patients",
    )
    return [_row_to_tuple(row) for row in (response.data or [])]


def get_patient_by_id(patient_id: int) -> tuple[Any, ...] | None:
    """Renvoie le patient correspondant à ``patient_id``, ou ``None``."""
    response = _execute(
        _get_client()
        .table(config.SUPABASE_TABLE)
        .select(",".join(PATIENT_COLUMNS))
        .eq("id", int(patient_id))
        .limit(1),
        f"la lecture du patient #{patient_id}",
    )
    rows = response.data or []
    return _row_to_tuple(rows[0]) if rows else None


def _exact_count(request: Any, action: str) -> int:
    """Exécute une requête de comptage exact et renvoie l'entier obtenu."""
    response = _execute(request, action)
    return int(response.count or 0)


def get_stats() -> dict[str, int]:
    """Compte les patients par résultat (modes binaire + détaillé).

    Returns
    -------
    dict
        ``{"total", "pneumonie", "normal", "bacterienne", "virale"}``.
        ``pneumonie`` compte uniquement les lignes « Pneumonie » (mode
        binaire et lignes historiques) ; le taux de pneumonie global est
        ``(pneumonie + bacterienne + virale) / total``. Les libellés
        comparés viennent de ``config`` (source unique des libellés).
    """
    table = _get_client().table(config.SUPABASE_TABLE)

    total = _exact_count(
        table.select("id", count=CountMethod.exact),
        "le comptage total des patients",
    )
    pneumonie = _exact_count(
        table.select("id", count=CountMethod.exact).eq(
            "resultat", config.RESULT_PNEUMONIA
        ),
        "le comptage des cas de pneumonie",
    )
    normal = _exact_count(
        table.select("id", count=CountMethod.exact).eq(
            "resultat", config.RESULT_NORMAL
        ),
        "le comptage des cas normaux",
    )
    bacterienne = _exact_count(
        table.select("id", count=CountMethod.exact).eq(
            "resultat", config.RESULT_BACTERIA
        ),
        "le comptage des cas bactériens",
    )
    virale = _exact_count(
        table.select("id", count=CountMethod.exact).eq(
            "resultat", config.RESULT_VIRUS
        ),
        "le comptage des cas viraux",
    )
    return {
        "total": total,
        "pneumonie": pneumonie,
        "normal": normal,
        "bacterienne": bacterienne,
        "virale": virale,
    }


def delete_patient(patient_id: int) -> bool:
    """Supprime un patient (et, au mieux, ses radiographies Storage).

    Returns
    -------
    bool
        ``True`` si une ligne a été supprimée, ``False`` si aucun patient ne
        porte cet identifiant (même contrat que ``cursor.rowcount > 0``).

    Le dossier Storage ``{patient_id}/`` est vidé en *best effort* : un échec
    de nettoyage n'empêche jamais la suppression du dossier patient.
    """
    response = _execute(
        _get_client()
        .table(config.SUPABASE_TABLE)
        .delete()
        .eq("id", int(patient_id)),
        f"la suppression du patient #{patient_id}",
    )
    removed = bool(response.data)
    if removed:
        _purge_xray_folder(int(patient_id))
    return removed


def _purge_xray_folder(patient_id: int) -> None:
    """Supprime toutes les radiographies du patient (bucket ``xrays``).

    Best effort : toute erreur est signalée sur ``stderr`` sans être
    relancée — la donnée médicale essentielle (le dossier) est déjà
    supprimée de la base.
    """
    try:
        bucket = _storage_bucket()
        objects = bucket.list(f"{patient_id}/")
        prefix = f"{patient_id}/"
        # storage-api returns object "name" as the basename in some
        # versions and the full key in others: normalise both shapes so
        # remove() always receives the full path.
        paths = [
            (str(obj["name"])
             if str(obj["name"]).startswith(prefix)
             else prefix + str(obj["name"]))
            for obj in objects
            if isinstance(obj, dict) and obj.get("name")
        ]
        if paths:
            bucket.remove(paths)
    except Exception as exc:
        print(
            f"[database] Nettoyage Storage incomplet pour le patient "
            f"{patient_id} : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    # Contrôle manuel : « python database.py » (nécessite un .env configuré).
    try:
        init_db()
    except DatabaseError as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        raise SystemExit(1)
    print("Connexion Supabase : OK")
    print("Statistiques :", get_stats())
