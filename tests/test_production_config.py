"""Tests de la configuration de production (Phase 9)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
SECRET = "prod-test-secret-key-0123456789abcdef0123456789"


class _ComposeLoader(yaml.SafeLoader):
    """Charge les balises Compose ``!reset`` et ``!override``."""


def _construct_compose_tag(loader: _ComposeLoader, node: yaml.Node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    return None


for _tag in ("!reset", "!override"):
    _ComposeLoader.add_constructor(_tag, _construct_compose_tag)


def _load_yaml(path: Path, flexible: bool = False):
    text = path.read_text(encoding="utf-8")
    if flexible:
        return yaml.load(text, Loader=_ComposeLoader)
    return yaml.safe_load(text)


def _load_services(path: Path) -> dict:
    data = _load_yaml(path, flexible=True)
    return data["services"]


def _run_prod_settings(
    overrides: dict[str, str | None],
) -> tuple[subprocess.CompletedProcess[str], dict | None]:
    env = os.environ.copy()
    for key in (
        "DB_HOST",
        "DJANGO_SETTINGS_MODULE",
        "SECRET_KEY",
        "ALLOWED_HOSTS",
        "CSRF_TRUSTED_ORIGINS",
        "SECURE_SSL_REDIRECT",
        "SECURE_HSTS_SECONDS",
        "SESSION_COOKIE_SECURE",
        "CSRF_COOKIE_SECURE",
        "DB_CONN_MAX_AGE",
        "LOG_LEVEL",
        "DEBUG",
    ):
        env.pop(key, None)
    for key, value in overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    code = (
        "import json\n"
        "import config.settings_prod as s\n"
        "print(json.dumps({\n"
        "    'debug': s.DEBUG,\n"
        "    'secret_key': s.SECRET_KEY,\n"
        "    'allowed_hosts': s.ALLOWED_HOSTS,\n"
        "    'csrf_trusted_origins': s.CSRF_TRUSTED_ORIGINS,\n"
        "    'secure_ssl_redirect': s.SECURE_SSL_REDIRECT,\n"
        "    'session_cookie_secure': s.SESSION_COOKIE_SECURE,\n"
        "    'csrf_cookie_secure': s.CSRF_COOKIE_SECURE,\n"
        "    'hsts': s.SECURE_HSTS_SECONDS,\n"
        "    'hsts_include_subdomains': s.SECURE_HSTS_INCLUDE_SUBDOMAINS,\n"
        "    'hsts_preload': s.SECURE_HSTS_PRELOAD,\n"
        "    'proxy_ssl': list(s.SECURE_PROXY_SSL_HEADER),\n"
        "    'middleware': list(s.MIDDLEWARE),\n"
        "    'storages': s.STORAGES,\n"
        "    'static_root': str(s.STATIC_ROOT),\n"
        "    'static_url': s.STATIC_URL,\n"
        "    'conn_max_age': s.DATABASES['default'].get('CONN_MAX_AGE'),\n"
        "    'x_frame_options': s.X_FRAME_OPTIONS,\n"
        "    'nosniff': s.SECURE_CONTENT_TYPE_NOSNIFF,\n"
        "    'referrer_policy': s.SECURE_REFERRER_POLICY,\n"
        "    'session_http_only': s.SESSION_COOKIE_HTTPONLY,\n"
        "    'csrf_http_only': s.CSRF_COOKIE_HTTPONLY,\n"
        "    'logging_level': s.LOGGING['root']['level'],\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    payload = None
    if proc.returncode == 0:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    return proc, payload


class ProductionSettingsTests(unittest.TestCase):
    def test_settings_prod_hardens_django(self) -> None:
        proc, data = _run_prod_settings(
            {
                "SECRET_KEY": SECRET,
                "ALLOWED_HOSTS": "aerosense.example.com, www.aerosense.example.com",
                "CSRF_TRUSTED_ORIGINS": "https://aerosense.example.com",
                "DB_CONN_MAX_AGE": "120",
                "LOG_LEVEL": "WARNING",
                "DEBUG": "True",
            }
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        assert data is not None
        self.assertFalse(data["debug"])
        self.assertEqual(data["secret_key"], SECRET)
        self.assertEqual(
            data["allowed_hosts"],
            ["aerosense.example.com", "www.aerosense.example.com"],
        )
        self.assertEqual(
            data["csrf_trusted_origins"], ["https://aerosense.example.com"]
        )
        self.assertTrue(data["secure_ssl_redirect"])
        self.assertTrue(data["session_cookie_secure"])
        self.assertTrue(data["csrf_cookie_secure"])
        self.assertEqual(data["hsts"], 31536000)
        self.assertTrue(data["hsts_include_subdomains"])
        self.assertFalse(data["hsts_preload"])
        self.assertEqual(
            data["proxy_ssl"], ["HTTP_X_FORWARDED_PROTO", "https"]
        )
        middleware = data["middleware"]
        self.assertEqual(
            middleware.index("whitenoise.middleware.WhiteNoiseMiddleware"),
            middleware.index("django.middleware.security.SecurityMiddleware") + 1,
        )
        static_backend = data["storages"]["staticfiles"]["BACKEND"]
        self.assertIn("whitenoise", static_backend)
        self.assertIn("Manifest", static_backend)
        self.assertEqual(
            data["storages"]["default"]["BACKEND"],
            "django.core.files.storage.FileSystemStorage",
        )
        self.assertEqual(data["static_url"], "/static/")
        self.assertTrue(data["static_root"].endswith("staticfiles"))
        self.assertEqual(data["conn_max_age"], 120)
        self.assertEqual(data["x_frame_options"], "DENY")
        self.assertTrue(data["nosniff"])
        self.assertEqual(
            data["referrer_policy"], "strict-origin-when-cross-origin"
        )
        self.assertTrue(data["session_http_only"])
        self.assertTrue(data["csrf_http_only"])
        self.assertEqual(data["logging_level"], "WARNING")

    def test_settings_prod_http_local_mode(self) -> None:
        proc, data = _run_prod_settings(
            {
                "SECRET_KEY": SECRET,
                "SECURE_SSL_REDIRECT": "False",
                "SECURE_HSTS_SECONDS": "0",
            }
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        assert data is not None
        self.assertFalse(data["secure_ssl_redirect"])
        self.assertFalse(data["session_cookie_secure"])
        self.assertFalse(data["csrf_cookie_secure"])
        self.assertEqual(data["hsts"], 0)
        self.assertEqual(data["allowed_hosts"], ["localhost", "127.0.0.1", "backend"])
        self.assertEqual(data["conn_max_age"], 60)
        self.assertEqual(data["logging_level"], "INFO")

    def test_settings_prod_rejects_missing_or_weak_secret(self) -> None:
        cases = (
            ({}, "SECRET_KEY de production requis"),
            ({"SECRET_KEY": "short"}, "SECRET_KEY de production requis"),
            (
                {"SECRET_KEY": "CHANGE_ME_GENERATE_WITH_SECRETS_TOKEN_URLSAFE_64"},
                "valeur de démonstration",
            ),
            (
                {"SECRET_KEY": "django-insecure-dev-only-change-me-0123456789"},
                "valeur de démonstration",
            ),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                proc, data = _run_prod_settings(overrides)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIsNone(data)
                self.assertIn("ImproperlyConfigured", proc.stderr)
                self.assertIn(expected, proc.stderr)

    def test_settings_prod_rejects_wildcard_allowed_hosts(self) -> None:
        proc, data = _run_prod_settings(
            {"SECRET_KEY": SECRET, "ALLOWED_HOSTS": "example.com,*"}
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIsNone(data)
        self.assertIn("joker '*'", proc.stderr)


class ProductionDeploymentFilesTests(unittest.TestCase):
    def test_env_files_are_ignored_except_examples(self) -> None:
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        for expected in (".env", ".env.*", "!.env.example", "!.env.prod.example"):
            self.assertIn(expected, ignore)
        self.assertNotIn("init-prefect-db.sql", ignore)
        self.assertTrue((ROOT / "init-prefect-db.sql").is_file())

    def test_prod_env_example_uses_placeholders_only(self) -> None:
        example = (ROOT / ".env.prod.example").read_text(encoding="utf-8")
        values = {}
        for line in example.splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
        self.assertEqual(
            values["DJANGO_SETTINGS_MODULE"], "config.settings_prod"
        )
        self.assertEqual(values["DEBUG"], "False")
        self.assertEqual(values["SECURE_SSL_REDIRECT"], "False")
        self.assertEqual(values["SITE_ADDRESS"], ":80")
        self.assertIn("PROXY_PORT", values)
        for key in (
            "SECRET_KEY",
            "POSTGRES_PASSWORD",
            "GRAFANA_PASSWORD",
        ):
            self.assertTrue(
                values[key].startswith("CHANGE_ME"),
                f"{key} doit rester un placeholder",
            )
        dev_example = (ROOT / ".env.example").read_text(encoding="utf-8")
        dev_secrets = set()
        for line in dev_example.splitlines():
            if line.startswith(("SECRET_KEY=", "POSTGRES_PASSWORD=")):
                dev_secrets.add(line.split("=", 1)[1].strip())
        for key in ("SECRET_KEY", "POSTGRES_PASSWORD"):
            self.assertNotIn(values[key], dev_secrets)
        for prefix in (
            "DB_CPUS",
            "DB_MEMORY",
            "MLFLOW_CPUS",
            "PREFECT_CPUS",
            "WORKER_CPUS",
            "BACKEND_CPUS",
            "FRONTEND_CPUS",
            "PROMETHEUS_CPUS",
            "GRAFANA_CPUS",
            "PROXY_CPUS",
        ):
            self.assertIn(prefix, values)

    def test_prod_compose_separates_and_hardens_services(self) -> None:
        base = _load_services(ROOT / "docker-compose.yml")
        prod = _load_services(ROOT / "docker-compose.prod.yml")
        self.assertEqual(
            set(prod),
            {
                "db",
                "mlflow",
                "prefect-server",
                "prefect-worker",
                "backend",
                "frontend",
                "prometheus",
                "grafana",
                "proxy",
            },
        )
        self.assertTrue(set(base).issubset(prod))
        for name, service in prod.items():
            with self.subTest(service=name):
                self.assertEqual(service["restart"], "always")
                self.assertTrue(service["container_name"].startswith("aerosense_prod_"))
                limits = service["deploy"]["resources"]["limits"]
                self.assertIn("cpus", limits)
                self.assertIn("memory", limits)

        for exposed in ("mlflow", "prefect-server", "grafana"):
            ports = prod[exposed]["ports"]
            self.assertEqual(len(ports), 1)
            self.assertTrue(
                str(ports[0]).startswith("127.0.0.1:"),
                f"{exposed} doit rester lié à localhost",
            )
        for internal in (
            "db",
            "backend",
            "frontend",
            "prometheus",
        ):
            self.assertIn("ports", prod[internal])
            self.assertEqual(prod[internal]["ports"], [])
        self.assertNotIn("ports", prod["prefect-worker"])
        self.assertNotIn("ports", base["prefect-worker"])

        backend = prod["backend"]
        self.assertEqual(
            backend["environment"]["DJANGO_SETTINGS_MODULE"],
            "config.settings_prod",
        )
        self.assertEqual(backend["environment"]["DEBUG"], "False")
        self.assertIn("${SECRET_KEY:?", backend["environment"]["SECRET_KEY"])
        self.assertEqual(backend["ports"], [])
        self.assertNotIn("./backend:/app", backend["volumes"])
        self.assertFalse(
            any(str(volume).startswith("./backend") for volume in backend["volumes"])
        )
        self.assertIn("./storage:/workspace/storage", backend["volumes"])
        command = str(backend["command"])
        for fragment in (
            "collectstatic --noinput",
            "migrate --noinput",
            "gunicorn config.wsgi:application",
            "--workers",
            "--timeout",
        ):
            self.assertIn(fragment, command)
        self.assertEqual(
            backend["environment"]["SECURE_SSL_REDIRECT"],
            "${SECURE_SSL_REDIRECT:-True}",
        )
        self.assertIn(
            "${CSRF_TRUSTED_ORIGINS:-}",
            backend["environment"]["CSRF_TRUSTED_ORIGINS"],
        )
        self.assertIn(
            "${ALLOWED_HOSTS:-localhost,127.0.0.1,backend}",
            backend["environment"]["ALLOWED_HOSTS"],
        )
        self.assertNotIn("./frontend:/app", prod["frontend"]["volumes"])

        proxy = prod["proxy"]
        self.assertTrue(proxy["image"].startswith("caddy:"))
        self.assertEqual(
            set(proxy["depends_on"]), {"backend", "frontend"}
        )
        for dep, config in proxy["depends_on"].items():
            self.assertEqual(config["condition"], "service_healthy")
        self.assertIn("healthcheck", proxy)
        self.assertIn("127.0.0.1:2019", str(proxy["healthcheck"]["test"]))
        self.assertIn(
            "./deploy/caddy/Caddyfile:/etc/caddy/Caddyfile:ro",
            proxy["volumes"],
        )
        self.assertEqual(
            proxy["ports"],
            ["${PROXY_PORT:-8080}:80", "${PROXY_HTTPS_PORT:-8443}:443"],
        )
        base_volumes = _load_yaml(ROOT / "docker-compose.yml")["volumes"]
        prod_volumes = _load_yaml(
            ROOT / "docker-compose.prod.yml", flexible=True
        )["volumes"]
        for volume in (
            "postgres_data",
            "mlflow_artifacts",
            "prefect_data",
            "prometheus_data",
            "grafana_data",
        ):
            self.assertIn(volume, base_volumes)
        self.assertIn("caddy_data", prod_volumes)
        self.assertIn("caddy_config", prod_volumes)

    def test_caddyfile_routes_to_backend_and_frontend(self) -> None:
        caddyfile = (ROOT / "deploy" / "caddy" / "Caddyfile").read_text(
            encoding="utf-8"
        )
        self.assertIn("admin localhost:2019", caddyfile)
        self.assertIn("{$SITE_ADDRESS}", caddyfile)
        self.assertIn(
            "@backend path /healthz/* /api/* /admin/* /static/*", caddyfile
        )
        self.assertIn("reverse_proxy backend:8000", caddyfile)
        self.assertIn("reverse_proxy frontend:8501", caddyfile)
        self.assertIn("header_up Host {host}", caddyfile)
        self.assertIn("-Server", caddyfile)
        self.assertIn("X-Content-Type-Options \"nosniff\"", caddyfile)
        self.assertIn("Referrer-Policy", caddyfile)
        self.assertNotIn("CHANGE_ME", caddyfile)
        self.assertNotIn("password", caddyfile.lower())

    def test_backend_image_installs_wsgi_server_and_static_middleware(self) -> None:
        dockerfile = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn('"gunicorn==23.0.0"', dockerfile)
        self.assertIn('"whitenoise==6.8.2"', dockerfile)

    def test_prefect_database_init_uses_configured_postgres_user(self) -> None:
        init_sql = (ROOT / "init-prefect-db.sql").read_text(encoding="utf-8")
        self.assertIn("CREATE DATABASE prefect_db", init_sql)
        self.assertNotIn("aerosense_user_super", init_sql)
        self.assertNotIn("OWNER", init_sql)
        self.assertNotIn("CHANGE_ME", init_sql)


if __name__ == "__main__":
    unittest.main()
