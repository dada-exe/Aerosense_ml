"""Tests du registre local des versions de modèle et du retour arrière."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

import main as cli
from ml.prefect.vision.model_registry import (
    ACTION_DEPLOY,
    ACTION_ROLLBACK,
    ModelRegistryError,
    active_model,
    deploy_model,
    format_active_model,
    format_deploy_result,
    format_registry,
    format_rollback_result,
    load_registry,
    resolve_registry_dir,
    rollback_model,
)
from ml.prefect.vision.params import load_params

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
for candidate in (str(ROOT), str(BACKEND_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:  # pragma: no cover - dépend de l'environnement
    Image = None  # type: ignore[assignment]
    HAS_PIL = False

try:
    from aerosense_api import services

    HAS_BACKEND = True
except Exception:  # pragma: no cover - dépend de l'environnement
    services = None  # type: ignore[assignment]
    HAS_BACKEND = False


def _run_cli(arguments: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(arguments)
    return code, buffer.getvalue()


def _full_params_data() -> dict:
    return copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))


def _write_workspace_params(
    root: Path,
    *,
    default_model: str = "runs/default/weights/best.pt",
    data_yaml: str = "data/dataset/data.yaml",
) -> Path:
    data = _full_params_data()
    data["inference"]["model"] = default_model
    data["evaluation"]["data"] = data_yaml
    path = root / "params.yaml"
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _write_data_yaml(root: Path) -> Path:
    path = root / "data" / "dataset" / "data.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "path: .\ntrain: train/images\nval: valid/images\n"
        "test: test/images\nnames:\n  0: crack\n  1: dent\n",
        encoding="utf-8",
    )
    return path


def _write_weights(root: Path, relative: str, content: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _registry_json(root: Path) -> dict:
    return json.loads(
        (root / "storage" / "model_registry" / "registry.json").read_text(
            encoding="utf-8"
        )
    )


class ModelRegistryCoreTests(unittest.TestCase):
    def test_deploy_copies_weights_immutably_and_records_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml = _write_data_yaml(root)
            _write_workspace_params(root)
            params_before = (root / "params.yaml").read_bytes()
            weights = _write_weights(
                root, "runs/vision/model-a/weights/best.pt", b"weights-a"
            )
            source_before = weights.read_bytes()

            result = deploy_model(
                "runs/vision/model-a/weights/best.pt",
                root=root,
                name=" Baseline 2 ",
                notes=" premier candidat ",
            )
            self.assertEqual(result["action"], ACTION_DEPLOY)
            self.assertTrue(result["changed"])
            self.assertFalse(result["reused"])
            self.assertFalse(result["already_active"])
            self.assertIsNone(result["previous_version"])

            record = result["version"]
            self.assertEqual(record["version"], "v1")
            self.assertEqual(record["name"], "Baseline 2")
            self.assertEqual(record["notes"], "premier candidat")
            self.assertEqual(record["source_path"], "runs/vision/model-a/weights/best.pt")
            self.assertEqual(record["weights_file"], "versions/v1/model.pt")
            self.assertEqual(record["size_bytes"], len(source_before))
            self.assertEqual(record["sha256"], hashlib.sha256(source_before).hexdigest())
            self.assertEqual(record["classes"], ["crack", "dent"])
            self.assertEqual(record["dataset"]["data_yaml"], "data/dataset/data.yaml")
            self.assertEqual(
                record["dataset"]["sha256"],
                hashlib.sha256(data_yaml.read_bytes()).hexdigest(),
            )

            copy_path = root / "storage" / "model_registry" / "versions" / "v1" / "model.pt"
            self.assertEqual(copy_path.read_bytes(), source_before)
            self.assertEqual(weights.read_bytes(), source_before)
            self.assertEqual((root / "params.yaml").read_bytes(), params_before)

            registry = load_registry(root / "storage" / "model_registry")
            self.assertEqual(registry["active_version"], "v1")
            self.assertEqual(len(registry["versions"]), 1)
            self.assertEqual(registry["history"][-1]["action"], ACTION_DEPLOY)
            self.assertEqual(registry["history"][-1]["version"], "v1")
            self.assertIsNone(registry["history"][-1]["previous_version"])

            active = active_model(root=root)
            self.assertIsNotNone(active)
            assert active is not None
            self.assertEqual(active["version"], "v1")
            self.assertEqual(active["file_path"], copy_path.resolve())
            self.assertEqual(
                active["display_path"],
                "storage/model_registry/versions/v1/model.pt",
            )

            # La copie rend le déploiement indépendant du run source.
            weights.unlink()
            still_active = active_model(root=root)
            self.assertIsNotNone(still_active)
            assert still_active is not None
            self.assertEqual(still_active["version"], "v1")
            self.assertTrue(copy_path.is_file())

    def test_default_name_uses_run_and_weight_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_workspace_params(root)
            _write_weights(
                root, "runs/vision/yolo-a/weights/best.pt", b"weights-a"
            )
            result = deploy_model("runs/vision/yolo-a/weights/best.pt", root=root)
            self.assertEqual(result["version"]["name"], "yolo-a/best.pt")
            self.assertEqual(result["version"]["classes"], [])
            self.assertIsNone(result["version"]["dataset"])

    def test_versions_dedup_and_rollback_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_data_yaml(root)
            _write_workspace_params(root)
            _write_weights(root, "runs/a/weights/best.pt", b"weights-a")
            _write_weights(root, "runs/b/weights/best.pt", b"weights-b")

            first = deploy_model("runs/a/weights/best.pt", root=root)
            second = deploy_model("runs/b/weights/best.pt", root=root)
            self.assertEqual(first["version"]["version"], "v1")
            self.assertEqual(second["version"]["version"], "v2")
            self.assertEqual(second["previous_version"], "v1")
            self.assertEqual(
                (root / "storage" / "model_registry" / "versions" / "v1" / "model.pt").read_bytes(),
                b"weights-a",
            )
            self.assertEqual(
                (root / "storage" / "model_registry" / "versions" / "v2" / "model.pt").read_bytes(),
                b"weights-b",
            )
            self.assertEqual(active_model(root=root)["version"], "v2")

            rollback = rollback_model(root=root)
            self.assertEqual(rollback["action"], ACTION_ROLLBACK)
            self.assertTrue(rollback["changed"])
            self.assertTrue(rollback["would_change"])
            self.assertFalse(rollback["dry_run"])
            self.assertFalse(rollback["already_active"])
            self.assertEqual(rollback["version"]["version"], "v1")
            self.assertEqual(rollback["previous_version"], "v2")
            self.assertEqual(active_model(root=root)["version"], "v1")
            registry = _registry_json(root)
            self.assertEqual(registry["active_version"], "v1")
            self.assertEqual(registry["history"][-1]["action"], ACTION_ROLLBACK)
            self.assertEqual(registry["history"][-1]["previous_version"], "v2")
            self.assertEqual(len(registry["versions"]), 2)

            # Un second rollback par défaut revient à la version quittée.
            again = rollback_model(root=root)
            self.assertEqual(again["version"]["version"], "v2")
            self.assertEqual(again["previous_version"], "v1")
            self.assertEqual(active_model(root=root)["version"], "v2")

            registry_before_dry_run = (
                root / "storage" / "model_registry" / "registry.json"
            ).read_bytes()
            dry_run = rollback_model(root=root, to_version="v1", dry_run=True)
            self.assertTrue(dry_run["dry_run"])
            self.assertFalse(dry_run["changed"])
            self.assertTrue(dry_run["would_change"])
            self.assertEqual(dry_run["version"]["version"], "v1")
            self.assertEqual(active_model(root=root)["version"], "v2")
            self.assertEqual(
                (root / "storage" / "model_registry" / "registry.json").read_bytes(),
                registry_before_dry_run,
            )

            explicit = rollback_model(root=root, to_version="v1")
            self.assertEqual(explicit["version"]["version"], "v1")
            self.assertEqual(active_model(root=root)["version"], "v1")
            noop = rollback_model(root=root, to_version="v1")
            self.assertTrue(noop["already_active"])
            self.assertFalse(noop["changed"])
            self.assertFalse(noop["would_change"])
            self.assertEqual(len(_registry_json(root)["history"]), 5)

            # Redéployer les poids de v1 (déjà actifs) ne change rien.
            history_before = len(_registry_json(root)["history"])
            same_active = deploy_model("runs/a/weights/best.pt", root=root)
            self.assertTrue(same_active["reused"])
            self.assertTrue(same_active["already_active"])
            self.assertFalse(same_active["changed"])
            self.assertEqual(same_active["version"]["version"], "v1")
            self.assertEqual(len(_registry_json(root)["history"]), history_before)
            self.assertEqual(len(_registry_json(root)["versions"]), 2)

            # Déployer les poids de v2 (inactifs) réactive v2 sans copie.
            reused = deploy_model("runs/b/weights/best.pt", root=root)
            self.assertTrue(reused["reused"])
            self.assertFalse(reused["already_active"])
            self.assertTrue(reused["changed"])
            self.assertEqual(reused["version"]["version"], "v2")
            self.assertEqual(reused["previous_version"], "v1")
            self.assertEqual(active_model(root=root)["version"], "v2")
            self.assertEqual(len(_registry_json(root)["versions"]), 2)
            self.assertEqual(
                sorted(
                    path.name
                    for path in (root / "storage" / "model_registry" / "versions").iterdir()
                ),
                ["v1", "v2"],
            )

    def test_rollback_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_workspace_params(root)
            _write_weights(root, "runs/a/weights/best.pt", b"weights-a")
            _write_weights(root, "runs/b/weights/best.pt", b"weights-b")

            with self.assertRaises(ModelRegistryError) as ctx:
                rollback_model(root=root)
            self.assertIn("Aucune version active", str(ctx.exception))

            deploy_model("runs/a/weights/best.pt", root=root)
            with self.assertRaises(ModelRegistryError) as ctx:
                rollback_model(root=root)
            self.assertIn("Aucune version précédente", str(ctx.exception))

            deploy_model("runs/b/weights/best.pt", root=root)
            with self.assertRaises(ModelRegistryError) as ctx:
                rollback_model(root=root, to_version="v9")
            self.assertIn("Version inconnue", str(ctx.exception))
            with self.assertRaises(ModelRegistryError) as ctx:
                rollback_model(root=root, to_version="../v1")
            self.assertIn("Identifiant de version invalide", str(ctx.exception))

    def test_invalid_inputs_and_registry_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_workspace_params(root)
            _write_data_yaml(root)
            weights = _write_weights(
                root, "runs/a/weights/best.pt", b"weights-a"
            )

            with self.assertRaises(ModelRegistryError) as ctx:
                deploy_model("runs/absent.pt", root=root)
            self.assertIn("introuvables", str(ctx.exception))

            other = _write_weights(root, "runs/a/weights/best.bin", b"abc")
            with self.assertRaises(ModelRegistryError) as ctx:
                deploy_model(other, root=root)
            self.assertIn(".pt", str(ctx.exception))

            empty = _write_weights(root, "runs/a/weights/empty.pt", b"")
            with self.assertRaises(ModelRegistryError) as ctx:
                deploy_model(empty, root=root)
            self.assertIn("vides", str(ctx.exception))

            result = deploy_model(weights, root=root)
            self.assertEqual(result["version"]["version"], "v1")
            registry_dir = root / "storage" / "model_registry"
            registry_path = registry_dir / "registry.json"
            managed = registry_dir / "versions" / "v1" / "model.pt"

            # Poids altérés : version active refusée.
            managed.write_bytes(b"tampered")
            with self.assertRaises(ModelRegistryError) as ctx:
                active_model(root=root)
            self.assertIn("modifiés", str(ctx.exception))
            with self.assertRaises(ModelRegistryError):
                rollback_model(root=root, to_version="v1")
            managed.unlink()
            with self.assertRaises(ModelRegistryError) as ctx:
                active_model(root=root)
            self.assertIn("introuvables", str(ctx.exception))

            original = registry_path.read_bytes()
            broken_payloads = [
                b"{not-json",
                b"[]",
                json.dumps({"schema_version": "2.0"}).encode("utf-8"),
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "updated_at": None,
                        "active_version": "v9",
                        "versions": [],
                        "history": [],
                    }
                ).encode("utf-8"),
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "updated_at": None,
                        "active_version": "v1",
                        "versions": [
                            {
                                "version": "v1",
                                "name": "x",
                                "created_at": "2026-01-01T00:00:00Z",
                                "weights_file": "../outside.pt",
                                "sha256": "abc",
                                "size_bytes": 1,
                                "classes": [],
                            }
                        ],
                        "history": [],
                    }
                ).encode("utf-8"),
            ]
            for payload in broken_payloads:
                with self.subTest(payload=payload[:40]):
                    registry_path.write_bytes(payload)
                    with self.assertRaises(ModelRegistryError):
                        load_registry(registry_dir)
                    with self.assertRaises(ModelRegistryError):
                        active_model(root=root)
                    with self.assertRaises(ModelRegistryError):
                        deploy_model(weights, root=root)

            registry_path.write_bytes(original)

    def test_registry_dir_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default = resolve_registry_dir(root=root)
            self.assertEqual(default, (root / "storage" / "model_registry").resolve())
            with mock.patch.dict(
                os.environ, {"MODEL_REGISTRY_DIR": "custom/registry"}
            ):
                self.assertEqual(
                    resolve_registry_dir(root=root),
                    (root / "custom" / "registry").resolve(),
                )
                self.assertEqual(
                    resolve_registry_dir(root=root, registry_dir="explicit/dir"),
                    (root / "explicit" / "dir").resolve(),
                )
            with mock.patch.dict(os.environ, {"MODEL_REGISTRY_DIR": ""}):
                self.assertEqual(
                    resolve_registry_dir(root=root), default
                )

    def test_formatting_helpers(self) -> None:
        self.assertIn(
            "Aucune version active",
            format_active_model(None, registry_dir="storage/model_registry"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_workspace_params(root)
            _write_weights(root, "runs/a/weights/best.pt", b"weights-a")
            _write_weights(root, "runs/b/weights/best.pt", b"weights-b")
            deploy_a = deploy_model("runs/a/weights/best.pt", root=root)
            deploy_b = deploy_model("runs/b/weights/best.pt", root=root)
            registry = load_registry(root / "storage" / "model_registry")
            active = active_model(root=root)

            listing = format_registry(registry, registry_dir="storage/model_registry")
            self.assertIn("REGISTRE DES MODÈLES DÉPLOYÉS", listing)
            self.assertIn("v1", listing)
            self.assertIn("v2", listing)
            self.assertIn("active", listing)
            self.assertIn("inactive", listing)
            self.assertIn("Historique", listing)
            self.assertIn("Total : 2 version(s)", listing)

            empty_text = format_registry(
                load_registry(root / "absent"), registry_dir="absent"
            )
            self.assertIn("Aucune version déployée", empty_text)

            active_text = format_active_model(active)
            self.assertIn("MODÈLE DÉPLOYÉ", active_text)
            self.assertIn("Version        : v2", active_text)
            self.assertIn("Classes        : inconnues", active_text)

            deploy_text = format_deploy_result(deploy_b)
            self.assertIn("nouvelle version copiée et activée", deploy_text)
            self.assertIn("Version précédente : v1", deploy_text)
            reused_text = format_deploy_result(
                deploy_model("runs/a/weights/best.pt", root=root)
            )
            self.assertIn("version réactivée", reused_text)

            rollback_text = format_rollback_result(rollback_model(root=root, dry_run=True))
            self.assertIn("simulation --dry-run", rollback_text)
            rollback_text = format_rollback_result(rollback_model(root=root))
            self.assertIn("retour arrière effectué", rollback_text)
            noop_text = format_rollback_result(rollback_model(root=root, to_version="v2"))
            self.assertIn("déjà active", noop_text)
            self.assertEqual(deploy_a["action"], ACTION_DEPLOY)


class ModelRegistryCliTests(unittest.TestCase):
    def _setup_workspace(self, root: Path) -> Path:
        params = _write_workspace_params(root)
        _write_data_yaml(root)
        _write_weights(root, "runs/a/weights/best.pt", b"weights-a")
        _write_weights(root, "runs/b/weights/best.pt", b"weights-b")
        return params

    def test_cli_deploy_list_current_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = self._setup_workspace(root)
            prefix = ["--params", str(params)]

            code, output = _run_cli(prefix + ["models", "current"])
            self.assertEqual(code, 0)
            self.assertIn("Aucune version active", output)
            self.assertIn("storage", output)

            code, output = _run_cli(prefix + ["models", "list"])
            self.assertEqual(code, 0)
            self.assertIn("Aucune version déployée", output)

            code, output = _run_cli(
                prefix
                + [
                    "models",
                    "deploy",
                    "runs/a/weights/best.pt",
                    "--name",
                    "baseline-a",
                    "--notes",
                    "run de référence",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("DÉPLOIEMENT DE MODÈLE", output)
            self.assertIn("Version        : v1", output)
            self.assertIn("Nom            : baseline-a", output)
            self.assertIn("nouvelle version copiée et activée", output)
            self.assertIn("Classes        : crack, dent", output)
            self.assertIn("Notes          : run de référence", output)

            code, output = _run_cli(prefix + ["models", "list"])
            self.assertEqual(code, 0)
            self.assertIn("baseline-a", output)
            self.assertIn("Version active : v1", output)

            code, output = _run_cli(prefix + ["models", "current"])
            self.assertEqual(code, 0)
            self.assertIn("Version        : v1", output)
            self.assertIn("baseline-a", output)
            self.assertIn("storage/model_registry/versions/v1/model.pt", output)

            code, output = _run_cli(
                prefix + ["models", "deploy", "runs/b/weights/best.pt"]
            )
            self.assertEqual(code, 0)
            self.assertIn("Version        : v2", output)
            self.assertIn("Version précédente : v1", output)

            code, output = _run_cli(prefix + ["models", "rollback", "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn("simulation --dry-run", output)
            self.assertIn("Version cible  : v1", output)
            self.assertEqual(_registry_json(root)["active_version"], "v2")

            code, output = _run_cli(prefix + ["models", "rollback"])
            self.assertEqual(code, 0)
            self.assertIn("retour arrière effectué", output)
            self.assertIn("Version cible  : v1", output)
            self.assertIn("Version quittée: v2", output)
            self.assertEqual(_registry_json(root)["active_version"], "v1")

            code, output = _run_cli(
                prefix + ["models", "rollback", "--to", "v2"]
            )
            self.assertEqual(code, 0)
            self.assertIn("Version cible  : v2", output)
            self.assertEqual(_registry_json(root)["active_version"], "v2")

            code, output = _run_cli(
                prefix + ["models", "rollback", "--to", "v2"]
            )
            self.assertEqual(code, 0)
            self.assertIn("déjà active", output)

            code, output = _run_cli(
                prefix + ["models", "rollback", "--to", "v9"]
            )
            self.assertEqual(code, 2)
            self.assertIn("ERREUR", output)
            self.assertIn("Version inconnue", output)

            code, output = _run_cli(
                prefix + ["models", "deploy", "runs/absent/best.pt"]
            )
            self.assertEqual(code, 2)
            self.assertIn("ERREUR", output)

    def test_cli_registry_dir_option_overrides_default_location(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = self._setup_workspace(root)
            code, output = _run_cli(
                [
                    "--params",
                    str(params),
                    "models",
                    "deploy",
                    "runs/a/weights/best.pt",
                    "--registry-dir",
                    "custom_registry",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("custom_registry", output)
            self.assertFalse((root / "storage" / "model_registry" / "registry.json").exists())
            self.assertTrue(
                (root / "custom_registry" / "registry.json").is_file()
            )
            code, output = _run_cli(
                [
                    "--params",
                    str(params),
                    "models",
                    "current",
                    "--registry-dir",
                    "custom_registry",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("Version        : v1", output)


class _Upload:
    def __init__(self, name: str, content: bytes) -> None:
        self.name = name
        self._content = content
        self.content_type = "image/png"

    def read(self) -> bytes:
        return self._content


@unittest.skipUnless(
    HAS_BACKEND and HAS_PIL, "dépendances backend de prédiction absentes"
)
class BackendModelRegistryIntegrationTests(unittest.TestCase):
    def _setup_backend_workspace(self, root: Path) -> Path:
        _write_data_yaml(root)
        _write_workspace_params(root)
        return _write_weights(
            root, "runs/default/weights/best.pt", b"default-weights"
        )

    def _fake_predictor(self, calls: list[dict]):
        def predictor(model_path: Path, image_path: Path, **kwargs):
            calls.append({"model": Path(model_path), "kwargs": dict(kwargs)})
            return [
                {
                    "class_id": 0,
                    "class_name": "crack",
                    "confidence": 0.9,
                    "bbox_xyxy": [1.0, 2.0, 3.0, 4.0],
                }
            ]

        return predictor

    def test_backend_uses_active_registry_version_and_rolls_back(self) -> None:
        assert services is not None and Image is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._setup_backend_workspace(root)
            _write_weights(root, "runs/a/weights/best.pt", b"weights-a")
            _write_weights(root, "runs/b/weights/best.pt", b"weights-b")
            buffer = io.BytesIO()
            Image.new("RGB", (32, 24), (10, 20, 30)).save(buffer, format="PNG")
            png = buffer.getvalue()

            deploy_model("runs/a/weights/best.pt", root=root)
            with mock.patch.dict(os.environ, {"MODEL_REGISTRY_DIR": ""}):
                info = services.get_model_info(root=root)
                self.assertEqual(info["model"]["source"], "registry")
                self.assertEqual(info["model"]["version"], "v1")
                self.assertEqual(info["model"]["name"], "a/best.pt")
                self.assertEqual(info["model"]["file_name"], "model.pt")
                self.assertEqual(
                    info["model"]["path"],
                    "storage/model_registry/versions/v1/model.pt",
                )
                self.assertEqual(
                    info["model"]["sha256"],
                    hashlib.sha256(b"weights-a").hexdigest(),
                )
                self.assertEqual(info["deployment"]["version"], "v1")
                self.assertEqual(info["deployment"]["source"], "registry")
                self.assertEqual(info["classes"], ["crack", "dent"])
                self.assertEqual(info["warnings"], [])

                calls: list[dict] = []
                record = services.run_upload_prediction(
                    [_Upload("photo.png", png)],
                    root=root,
                    history_dir=root / "history",
                    predictor=self._fake_predictor(calls),
                    persist=False,
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(
                    calls[0]["model"].resolve(),
                    (
                        root
                        / "storage"
                        / "model_registry"
                        / "versions"
                        / "v1"
                        / "model.pt"
                    ).resolve(),
                )
                self.assertEqual(record["model"]["source"], "registry")
                self.assertEqual(record["model"]["version"], "v1")
                self.assertEqual(
                    record["model"]["sha256"],
                    hashlib.sha256(b"weights-a").hexdigest(),
                )

                deploy_model("runs/b/weights/best.pt", root=root)
                info = services.get_model_info(root=root)
                self.assertEqual(info["model"]["version"], "v2")
                self.assertEqual(
                    info["model"]["sha256"],
                    hashlib.sha256(b"weights-b").hexdigest(),
                )

                rollback_model(root=root)
                info = services.get_model_info(root=root)
                self.assertEqual(info["model"]["version"], "v1")
                self.assertEqual(
                    info["model"]["sha256"],
                    hashlib.sha256(b"weights-a").hexdigest(),
                )

    def test_backend_falls_back_to_params_when_registry_invalid(self) -> None:
        assert services is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_model = self._setup_backend_workspace(root)
            deploy_model("runs/default/weights/best.pt", root=root)
            registry_path = (
                root / "storage" / "model_registry" / "registry.json"
            )
            registry_path.write_text("{corrompu", encoding="utf-8")
            with mock.patch.dict(os.environ, {"MODEL_REGISTRY_DIR": ""}):
                info = services.get_model_info(root=root)
                self.assertEqual(info["model"]["source"], "params")
                self.assertIsNone(info["model"]["version"])
                self.assertIsNone(info["deployment"])
                self.assertEqual(
                    info["model"]["path"], "runs/default/weights/best.pt"
                )
                self.assertEqual(
                    info["model"]["sha256"],
                    hashlib.sha256(default_model.read_bytes()).hexdigest(),
                )
                self.assertTrue(info["warnings"])
                self.assertIn("repli sur params.yaml", info["warnings"][0])

            # Poids gérés altérés : repli également sur le modèle de params.yaml.
            registry_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "updated_at": "2026-01-01T00:00:00Z",
                        "active_version": "v1",
                        "versions": [
                            {
                                "version": "v1",
                                "name": "default/best.pt",
                                "created_at": "2026-01-01T00:00:00Z",
                                "source_path": "runs/default/weights/best.pt",
                                "weights_file": "versions/v1/model.pt",
                                "sha256": hashlib.sha256(
                                    default_model.read_bytes()
                                ).hexdigest(),
                                "size_bytes": len(default_model.read_bytes()),
                                "classes": ["crack", "dent"],
                                "dataset": None,
                                "notes": "",
                            }
                        ],
                        "history": [],
                    }
                ),
                encoding="utf-8",
            )
            (
                root
                / "storage"
                / "model_registry"
                / "versions"
                / "v1"
                / "model.pt"
            ).write_bytes(b"x" * len(default_model.read_bytes()))
            with mock.patch.dict(os.environ, {"MODEL_REGISTRY_DIR": ""}):
                info = services.get_model_info(root=root)
                self.assertEqual(info["model"]["source"], "params")
                self.assertIsNone(info["model"]["version"])
                self.assertTrue(info["warnings"])
                self.assertIn("SHA-256", info["warnings"][0])


if __name__ == "__main__":
    unittest.main()
