"""Couche d'authentification — Supabase Auth (email / mot de passe).

Phase 16 : porte d'entrée de l'interface Streamlit. Les comptes sont
créés manuellement depuis le dashboard Supabase (Authentication → Users)
— l'inscription publique est désactivée, c'est un outil clinique privé.

Client dédié : ``sign_in_with_password`` est une opération **côté client**
de Supabase Auth ; elle utilise la clé **anon / publishable** (publique
par nature), JAMAIS la clé service_role. Cette clé anon ne peut de toute
façon rien lire côté données : RLS sans policy + bucket privé.

Le mot de passe n'est jamais conservé : :func:`sign_in` ne renvoie que
la session résultante (email + jeton d'accès), que ``app.py`` place en
``st.session_state``.
"""
from __future__ import annotations

from typing import Any

from supabase import AuthApiError, Client, create_client

import config


class AuthError(RuntimeError):
    """Erreur de configuration ou de communication avec Supabase Auth."""


_client: Client | None = None


def _auth_client() -> Client:
    """Crée (une seule fois) le client Supabase dédié à Auth (clé anon).

    Raises
    ------
    AuthError
        Si ``SUPABASE_URL`` / ``SUPABASE_ANON_KEY`` sont absents ou encore
        aux valeurs d'exemple de ``.env.example``.
    """
    global _client
    if _client is not None:
        return _client

    url = config.SUPABASE_URL
    anon = config.SUPABASE_ANON_KEY
    if (not url or not anon
            or not url.startswith(("http://", "https://"))
            or any(marker in f"{url}|{anon}".lower()
                   for marker in config._PLACEHOLDER_MARKERS)):
        raise AuthError(
            "Authentification non configurée : ajoutez SUPABASE_URL et "
            "SUPABASE_ANON_KEY (clé publishable, Project Settings → API) "
            "dans « .env »."
        )
    try:
        _client = create_client(url, anon)
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise AuthError(
            f"Impossible de créer le client d'authentification : {exc}"
        ) from exc
    return _client


def sign_in(email: str, password: str) -> dict[str, Any] | None:
    """Tente une connexion par email / mot de passe.

    Parameters
    ----------
    email, password:
        Identifiants saisis par l'utilisateur. Le mot de passe n'est
        utilisé que pour cet appel — il n'est ni stocké ni renvoyé.

    Returns
    -------
    dict or None
        ``{"user_email": str, "access_token": str}`` en cas de succès ;
        ``None`` si les identifiants sont invalides (message à afficher :
        « Email ou mot de passe incorrect »).

    Raises
    ------
    AuthError
        Si l'authentification n'est pas configurée ou si le service est
        injoignable (erreur à distinguer des mauvais identifiants).
    """
    try:
        response = _auth_client().auth.sign_in_with_password(
            {"email": email.strip(), "password": password}
        )
    except AuthApiError:
        # 400 de l'API Auth = identifiants invalides (ou utilisateur
        # inexistant) : ce n'est pas une panne, juste un refus.
        return None
    except Exception as exc:
        raise AuthError(
            f"Échec de la connexion au service d'authentification : {exc}. "
            "Vérifiez votre connexion Internet."
        ) from exc

    session = getattr(response, "session", None)
    if session is None:
        return None

    user_email = email.strip()
    user = getattr(session, "user", None)
    if user is not None and getattr(user, "email", None):
        user_email = str(user.email)

    return {
        "user_email": user_email,
        "access_token": getattr(session, "access_token", ""),
    }


def sign_out() -> None:
    """Déconnecte la session côté Supabase (best effort).

    L'effacement de ``st.session_state`` reste la source de vérité de
    l'interface : même si cet appel échoue (réseau), l'utilisateur est
    déconnecté localement.
    """
    try:
        _auth_client().auth.sign_out()
    except Exception:
        pass
