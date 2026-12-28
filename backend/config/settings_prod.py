"""Réglages Django de production pour AeroSense_ML.

Ce module importe les réglages communs puis applique les durcissements
attendus derrière un reverse proxy HTTPS (Caddy) :

- ``DEBUG`` toujours désactivé ;
- ``SECRET_KEY`` obligatoire, forte et non issue du modèle de développement ;
- en-têtes de sécurité, cookies sécurisés et redirection HTTPS configurables ;
- fichiers statiques servis par WhiteNoise (``collectstatic`` requis) ;
- en-têtes de proxy de confiance pour ``X-Forwarded-Proto``.

Les valeurs sensibles sont lues dans l'environnement (voir
``.env.prod.example``) et ne doivent jamais être versionnées.
"""

from __future__ import annotations

import os
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured

from . import settings as _base
from .settings import *  # noqa: F401,F403


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _env_list(name: str, default: str = "") -> list[str]:
    raw = os.environ.get(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _validate_secret_key(value: str | None) -> str:
    secret = (value or "").strip()
    if not secret or len(secret) < 32:
        raise ImproperlyConfigured(
            "SECRET_KEY de production requis (32 caractères minimum)."
        )
    if secret.startswith("django-insecure") or "CHANGE_ME" in secret:
        raise ImproperlyConfigured(
            "SECRET_KEY de production invalide (valeur de démonstration)."
        )
    return secret


DEBUG = False
SECRET_KEY = _validate_secret_key(os.environ.get("SECRET_KEY"))

ALLOWED_HOSTS = _env_list(
    "ALLOWED_HOSTS", "localhost,127.0.0.1,backend"
)
if "*" in ALLOWED_HOSTS:
    raise ImproperlyConfigured(
        "ALLOWED_HOSTS ne doit pas contenir de joker '*' en production."
    )

CSRF_TRUSTED_ORIGINS = _env_list("CSRF_TRUSTED_ORIGINS")

SECURE_SSL_REDIRECT = _env_bool("SECURE_SSL_REDIRECT", True)
SESSION_COOKIE_SECURE = _env_bool(
    "SESSION_COOKIE_SECURE", SECURE_SSL_REDIRECT
)
CSRF_COOKIE_SECURE = _env_bool("CSRF_COOKIE_SECURE", SECURE_SSL_REDIRECT)
SECURE_HSTS_SECONDS = _env_int(
    "SECURE_HSTS_SECONDS", 31536000 if SECURE_SSL_REDIRECT else 0
)
SECURE_HSTS_INCLUDE_SUBDOMAINS = True
SECURE_HSTS_PRELOAD = False
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "strict-origin-when-cross-origin"
X_FRAME_OPTIONS = "DENY"
SESSION_COOKIE_HTTPONLY = True
CSRF_COOKIE_HTTPONLY = True

DATABASES["default"]["CONN_MAX_AGE"] = _env_int("DB_CONN_MAX_AGE", 60)

MIDDLEWARE = list(_base.MIDDLEWARE)
if "whitenoise.middleware.WhiteNoiseMiddleware" not in MIDDLEWARE:
    MIDDLEWARE.insert(1, "whitenoise.middleware.WhiteNoiseMiddleware")

STATIC_URL = "/static/"
STATIC_ROOT = Path(_base.BASE_DIR) / "staticfiles"
STORAGES = {
    "default": {
        "BACKEND": "django.core.files.storage.FileSystemStorage",
    },
    "staticfiles": {
        "BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage",
    },
}

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s %(levelname)s %(name)s %(message)s",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": os.environ.get("LOG_LEVEL", "INFO").upper(),
    },
}
