"""Migration ponctuelle — base locale SQLite (``patients.db``) vers Supabase.

Script **optionnel** et **manuel** : il n'est jamais appelé par l'application
(``app.py`` utilise directement :mod:`database`, qui parle à Supabase). Il sert
uniquement à recopier les patients stockés dans l'ancienne base SQLite locale
vers la table PostgreSQL ``public.patients``.

Utilisation
-----------
::

    # 1) APERÇU hors-ligne (défaut) : aucun accès réseau, aucune écriture
    python migrate_to_supabase.py

    # 2) Aperçu avec les champs personnels masqués (sortie partageable)
    python migrate_to_supabase.py --mask

    # 3) Migration réelle (écrit dans Supabase) : demande une confirmation
    python migrate_to_supabase.py --apply            # saisie interactive « o »
    python migrate_to_supabase.py --apply --yes      # confirmation explicite

Propriétés
----------
- **Idempotent** : les ``id`` déjà présents dans Supabase sont ignorés, donc le
  script peut être relancé sans créer de doublons.
- **Fidèle** : les ``id`` et ``created_at`` d'origine sont conservés, ce qui
  préserve l'ordre de l'historique affiché par l'application.
- **Réversible en pratique** : la base locale ``patients.db`` n'est jamais
  modifiée ni supprimée — conservez-la comme sauvegarde.

Sécurité / vie privée
---------------------
Aucun identifiant n'est codé en dur : ``SUPABASE_URL`` / ``SUPABASE_KEY`` sont
lus depuis l'environnement via :mod:`config` (fichier ``.env`` local, jamais
commité). Les données migrées sont des données de santé : ne partagez jamais la
sortie de l'aperçu sans l'option ``--mask``.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import config

# Colonnes copiées — identiques à ``database.PATIENT_COLUMNS``.
COLUMNS: tuple[str, ...] = (
    "id",
    "nom",
    "prenom",
    "age",
    "sexe",
    "telephone",
    "medecin",
    "date_examen",
    "resultat",
    "confiance",
    "notes",
    "created_at",
)

# Champs personnels masqués par l'option ``--mask``.
SENSITIVE_FIELDS: tuple[str, ...] = ("nom", "prenom", "telephone", "notes")

# Délai maximum (secondes) accordé à chaque appel Supabase.
REQUEST_TIMEOUT: float = 30.0

# À exécuter dans le SQL Editor de Supabase **après** la migration : sans cela,
# la séquence d'auto-incrémentation repart de 1 et la prochaine insertion
# déclencherait une erreur de clé dupliquée.
SEQUENCE_SQL: str = """\
select setval(
         pg_get_serial_sequence('public.patients', 'id'),
         coalesce((select max(id) from public.patients), 1),
         (select count(*) > 0 from public.patients)
       );"""


def read_local_patients(db_path: Path) -> list[dict[str, Any]]:
    """Lit toutes les lignes de la base SQLite locale.

    Parameters
    ----------
    db_path:
        Chemin du fichier SQLite (``config.DB_PATH`` par défaut).

    Returns
    -------
    list of dict
        Une entrée par patient, avec les clés de :data:`COLUMNS`, triée par
        ``id`` croissant.

    Raises
    ------
    FileNotFoundError
        Si le fichier SQLite n'existe pas.
    RuntimeError
        Si la lecture échoue (fichier corrompu, table ``patients`` absente...).
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Base SQLite introuvable : {db_path}")

    try:
        connection = sqlite3.connect(str(db_path))
        connection.row_factory = sqlite3.Row
        try:
            cursor = connection.execute(
                f"select {', '.join(COLUMNS)} from patients order by id"
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Lecture de la base SQLite impossible : {exc}") from exc


def _to_iso(value: Any) -> Any:
    """Convertit un ``created_at`` SQLite en ISO-8601 UTC.

    SQLite stockait un horodatage naïf exprimé en UTC (``CURRENT_TIMESTAMP``).
    On l'explicite en ``+00:00`` pour que PostgreSQL enregistre le même instant.

    Parameters
    ----------
    value:
        Valeur brute issue de SQLite (texte, ``None``...).

    Returns
    -------
    Any
        La valeur en ISO-8601, inchangée si elle est vide ou déjà ISO.
    """
    if not value:
        return value

    text = str(value).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).isoformat() + "+00:00"
        except ValueError:
            continue
    return text  # déjà ISO-8601 (avec fuseau) : on ne touche pas.


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convertit une ligne SQLite au format attendu par ``public.patients``.

    Parameters
    ----------
    row:
        Ligne brute lue depuis SQLite.

    Returns
    -------
    dict
        Copie normalisée : ``age`` en ``int``, ``confiance`` en ``float``,
        ``created_at`` en ISO-8601 UTC.
    """
    normalized = dict(row)
    normalized["age"] = int(row["age"])
    normalized["confiance"] = float(row["confiance"])
    normalized["created_at"] = _to_iso(row["created_at"])
    return normalized


def mask_row(row: dict[str, Any]) -> dict[str, Any]:
    """Masque les champs personnels d'une ligne pour un partage d'écran."""
    masked = dict(row)
    for field in SENSITIVE_FIELDS:
        if masked.get(field):
            masked[field] = "***"
    return masked


def push_to_supabase(rows: list[dict[str, Any]]) -> int:
    """Insère (ou ignore) les lignes dans la table Supabase ``patients``.

    Les lignes dont l'``id`` existe déjà sont ignorées : le script est donc
    idempotent et peut être relancé sans créer de doublons.

    Parameters
    ----------
    rows:
        Lignes déjà normalisées par :func:`normalize_row`.

    Returns
    -------
    int
        Nombre de lignes renvoyées par l'API après l'opération.

    Raises
    ------
    RuntimeError
        Si Supabase n'est pas configuré, si le paquet ``supabase`` est absent
        ou si l'API renvoie une erreur (réseau, privilèges, contraintes SQL).
    """
    if not config.supabase_configured():
        raise RuntimeError(
            "Supabase n'est pas configuré : renseignez SUPABASE_URL et "
            "SUPABASE_KEY dans le fichier .env (voir .env.example)."
        )

    try:
        from supabase import ClientOptions, create_client
    except ImportError as exc:  # pragma: no cover - dépendance manquante
        raise RuntimeError(
            "Le paquet 'supabase' est requis (pip install -r requirements.txt)."
        ) from exc

    try:
        client = create_client(
            config.SUPABASE_URL,
            config.SUPABASE_KEY,
            options=ClientOptions(postgrest_client_timeout=REQUEST_TIMEOUT),
        )
        response = (
            client.table(config.SUPABASE_TABLE)
            .upsert(rows, on_conflict="id", ignore_duplicates=True)
            .execute()
        )
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise RuntimeError(
            f"Échec de la migration vers Supabase : {exc}\n"
            "Vérifiez votre connexion Internet, l'URL/la clé du .env et les "
            "privilèges de la table (GRANT ... TO service_role)."
        ) from exc

    return len(response.data or [])


def _print_rows(rows: list[dict[str, Any]], mask: bool) -> None:
    """Affiche les lignes à migrer, en JSON lisible (masqué si demandé)."""
    for row in rows:
        printable = mask_row(row) if mask else row
        print(json.dumps(printable, ensure_ascii=False, indent=2, default=str))
        print("-" * 60)


def _confirm(row_count: int) -> bool:
    """Demande une confirmation interactive avant d'écrire dans Supabase."""
    prompt = f"Confirmer l'écriture de {row_count} patient(s) dans Supabase ? [o/N] "
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nConfirmation impossible (entrée non interactive) : migration annulée.")
        print("Relancez avec --apply --yes pour confirmer sans saisie.")
        return False
    return answer in {"o", "oui", "y", "yes"}


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée du script de migration.

    Returns
    -------
    int
        Code de sortie (0 = succès, 1 = erreur ou annulation).
    """
    parser = argparse.ArgumentParser(
        description=(
            "migre les patients de la base SQLite locale vers Supabase "
            "(aperçu hors-ligne par défaut)"
        )
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="effectue réellement la migration (écrit dans Supabase)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="ne pas demander de confirmation interactive (à utiliser avec --apply)",
    )
    parser.add_argument(
        "--mask",
        action="store_true",
        help="masque les champs personnels de l'aperçu (nom, prénom, téléphone, notes)",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=config.DB_PATH,
        help="chemin de la base SQLite source (défaut : %(default)s)",
    )
    args = parser.parse_args(argv)

    print("=" * 60)
    print("Migration SQLite -> Supabase")
    print("=" * 60)
    print(f"Source      : {args.db}")
    print(f"Destination : {config.SUPABASE_URL or '(non configuré)'}")
    print(f"              table « {config.SUPABASE_TABLE} »")
    print()

    try:
        raw_rows = read_local_patients(args.db)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        return 1

    if not raw_rows:
        print("Aucun patient à migrer : la base SQLite locale est vide.")
        return 0

    rows = [normalize_row(row) for row in raw_rows]
    print(f"{len(rows)} patient(s) trouvé(s) dans la base locale :")
    print("-" * 60)
    _print_rows(rows, mask=args.mask)

    if not args.apply:
        print("APERÇU HORS-LIGNE — aucun accès réseau, aucune écriture effectuée.")
        print("Pour migrer réellement : python migrate_to_supabase.py --apply")
        return 0

    if not args.yes and not _confirm(len(rows)):
        print("Migration annulée — aucune donnée n'a été écrite.")
        return 1

    try:
        inserted = push_to_supabase(rows)
    except RuntimeError as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        return 1

    print(f"Migration terminée : {inserted} ligne(s) renvoyée(s) par Supabase.")
    print("(les patients déjà présents ont été ignorés — relance sans doublon possible)")
    print()
    print("Dernière étape obligatoire — à exécuter dans le SQL Editor de Supabase")
    print("pour que la séquence d'auto-incrémentation reparte après le dernier id :")
    print("-" * 60)
    print(SEQUENCE_SQL)
    print("-" * 60)
    print("Astuce : conservez « patients.db » comme sauvegarde locale (gitignoré).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
