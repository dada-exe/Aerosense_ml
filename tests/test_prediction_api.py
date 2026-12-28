"""Tests de l'API de prédiction par téléversement d'images.

Couvre le service métier (validation, inférence injectée, historique), les
vues Django (contrats JSON, erreurs HTTP) et le client HTTP du frontend.
"""

from __future__ import annotations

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

try:
    from frontend.utils import api as frontend_api

    HAS_FRONTEND_API = True
except Exception:  # pragma: no cover - dépend de l'environnement
    frontend_api = None  # type: ignore[assignment]
    HAS_FRONTEND_API = False

try:
    import django
    from django.core.files.uploadedfile import SimpleUploadedFile
    from django.test import Client, override_settings

    HAS_DJANGO = True
except Exception:  # pragma: no cover - dépend de l'environnement
    django = None  # type: ignore[assignment]
    SimpleUploadedFile = None  # type: ignore[assignment]
    Client = None  # type: ignore[assignment]
    override_settings = None  # type: ignore[assignment]
    HAS_DJANGO = False


FAKE_DETECTIONS = [
    {
        "class_id": 0,
        "class_name": "crack",
        "confidence": 0.9123456,
        "bbox_xyxy": [10.1234, 20.0, 30.0, 40.0],
    },
    {
        "class_id": 1,
        "class_name": "dent",
        "confidence": 0.5,
        "bbox_xyxy": [5.0, 6.0, 7.0, 8.0],
    },
]


def _png_bytes(size: tuple[int, int] = (96, 64)) -> bytes:
    assert Image is not None
    buffer = io.BytesIO()
    Image.new("RGB", size, (120, 90, 60)).save(buffer, format="PNG")
    return buffer.getvalue()


class _Upload:
    def __init__(
        self,
        name: str,
        content: bytes = b"",
        content_type: str = "image/png",
    ) -> None:
        self.name = name
        self._content = content
        self.content_type = content_type

    def read(self) -> bytes:
        return self._content


class _FailingUpload(_Upload):
    def read(self) -> bytes:
        raise OSError("lecture impossible simulée")


class _SizedUpload(_Upload):
    def __init__(self, name: str, size: int) -> None:
        super().__init__(name, b"")
        self.size = size

    def read(self, *_args, **_kwargs) -> bytes:
        raise AssertionError("le fichier trop volumineux ne doit pas être lu")


def _make_workspace(root: Path) -> Path:
    dataset_dir = (
        root / "data" / "processed" / "vision" / "aircraft_damage_detection_v2"
    )
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\n"
        "test: test/images\nnames:\n  0: crack\n  1: dent\n",
        encoding="utf-8",
    )
    model = root / "runs" / "vision" / "test_model" / "weights" / "best.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"fake-weights")
    params = {
        "inference": {
            "model": "runs/vision/test_model/weights/best.pt",
            "imgsz": 640,
            "conf": 0.25,
            "iou": 0.7,
            "max_det": 300,
            "device": "cpu",
        },
        "evaluation": {
            "data": (
                "data/processed/vision/aircraft_damage_detection_v2/"
                "data.yaml"
            )
        },
    }
    (root / "params.yaml").write_text(
        yaml.safe_dump(params, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return model


def _fake_predictor(calls: list[dict] | None = None):
    def predictor(model_path: Path, kwargs: dict) -> dict:
        if calls is not None:
            calls.append({"model": Path(model_path), "kwargs": dict(kwargs)})
        return {
            "predictions": [
                {
                    "path": kwargs.get("source"),
                    "detections": [dict(item) for item in FAKE_DETECTIONS],
                }
            ]
        }

    return predictor


def _fake_single_predictor(calls: list[dict] | None = None):
    def predictor(model_path: Path, image_path: Path, **kwargs) -> list[dict]:
        if calls is not None:
            calls.append(
                {
                    "model": Path(model_path),
                    "image_path": Path(image_path),
                    "kwargs": dict(kwargs),
                }
            )
        return [dict(item) for item in FAKE_DETECTIONS]

    return predictor


@unittest.skipUnless(
    HAS_BACKEND and HAS_PIL, "dépendances backend de prédiction absentes"
)
class PredictionServiceTests(unittest.TestCase):
    def test_model_info_reads_params_classes_and_model_hash(self) -> None:
        assert services is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_workspace(root)
            info = services.get_model_info(
                root=root, max_files=3, max_file_size=1234
            )
            self.assertTrue(info["model"]["exists"])
            self.assertEqual(info["model"]["name"], "best.pt")
            self.assertEqual(
                info["model"]["path"],
                "runs/vision/test_model/weights/best.pt",
            )
            self.assertEqual(
                info["model"]["sha256"],
                hashlib.sha256(b"fake-weights").hexdigest(),
            )
            self.assertEqual(info["classes"], ["crack", "dent"])
            self.assertEqual(info["inference"]["imgsz"], 640)
            self.assertAlmostEqual(info["inference"]["conf"], 0.25)
            self.assertAlmostEqual(info["inference"]["iou"], 0.7)
            self.assertEqual(info["inference"]["max_det"], 300)
            self.assertEqual(info["limits"]["max_files"], 3)
            self.assertEqual(info["limits"]["max_file_size_bytes"], 1234)
            self.assertIn(".png", info["limits"]["allowed_extensions"])

    def test_upload_prediction_persists_report_and_history(self) -> None:
        assert services is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_workspace(root)
            history_dir = root / "history"
            png = _png_bytes()
            calls: list[dict] = []
            record = services.run_upload_prediction(
                [_Upload("a.png", png), _Upload("b.png", png)],
                conf="0.4",
                iou="0.6",
                imgsz="320",
                device="cpu",
                predictor=_fake_predictor(calls),
                root=root,
                history_dir=history_dir,
                max_files=4,
                max_file_size=1_000_000,
            )

            self.assertEqual(len(calls), 2)
            for call in calls:
                kwargs = call["kwargs"]
                self.assertEqual(kwargs["conf"], 0.4)
                self.assertEqual(kwargs["iou"], 0.6)
                self.assertEqual(kwargs["imgsz"], 320)
                self.assertEqual(kwargs["max_det"], 300)
                self.assertEqual(kwargs["device"], "cpu")
                self.assertFalse(kwargs["save"])
                self.assertFalse(kwargs["save_txt"])
                self.assertFalse(kwargs["save_conf"])

            self.assertEqual(record["schema_version"], "1.0")
            self.assertEqual(record["type"], "upload_prediction")
            self.assertRegex(record["analysis_id"], r"^[A-Za-z0-9_-]+$")
            self.assertEqual(record["images_count"], 2)
            self.assertEqual(record["detections_count"], 4)
            self.assertEqual(record["class_counts"], {"crack": 2, "dent": 2})
            self.assertEqual(record["max_confidence"], 0.912346)
            self.assertAlmostEqual(
                record["mean_confidence"], (0.9123456 + 0.5) / 2, places=5
            )
            self.assertEqual(
                record["config"],
                {
                    "imgsz": 320,
                    "conf": 0.4,
                    "iou": 0.6,
                    "max_det": 300,
                    "device": "cpu",
                },
            )
            self.assertEqual(
                record["model"]["sha256"],
                hashlib.sha256(b"fake-weights").hexdigest(),
            )
            self.assertEqual(record["warnings"], [])

            first_image = record["images"][0]
            self.assertEqual(first_image["filename"], "a.png")
            self.assertEqual(first_image["width"], 96)
            self.assertEqual(first_image["height"], 64)
            self.assertEqual(first_image["format"], "PNG")
            self.assertEqual(first_image["size_bytes"], len(png))
            self.assertEqual(first_image["detections_count"], 2)
            self.assertEqual(first_image["max_confidence"], 0.912346)
            self.assertGreaterEqual(first_image["processing_ms"], 0)
            detection = first_image["detections"][0]
            self.assertEqual(detection["class_name"], "crack")
            self.assertEqual(detection["confidence"], 0.912346)
            self.assertEqual(
                detection["bbox_xyxy"], [10.123, 20.0, 30.0, 40.0]
            )

            files = sorted(path.name for path in history_dir.iterdir())
            self.assertEqual(files, [f"{record['analysis_id']}.json"])
            self.assertFalse(list(history_dir.glob("*.png")))
            stored = json.loads(
                (history_dir / f"{record['analysis_id']}.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(stored, record)

            listing = services.list_prediction_history(
                root=root, history_dir=history_dir
            )
            self.assertEqual(len(listing), 1)
            summary = listing[0]
            self.assertEqual(summary["analysis_id"], record["analysis_id"])
            self.assertEqual(summary["model_name"], "best.pt")
            self.assertEqual(summary["images_count"], 2)
            self.assertEqual(summary["detections_count"], 4)
            self.assertEqual(summary["filenames"], ["a.png", "b.png"])
            self.assertEqual(summary["class_counts"], {"crack": 2, "dent": 2})
            self.assertNotIn("images", summary)

            detail = services.get_prediction_history(
                record["analysis_id"],
                root=root,
                history_dir=history_dir,
            )
            self.assertEqual(detail, record)

    def test_upload_prediction_validation_and_service_errors(self) -> None:
        assert services is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _make_workspace(root)
            png = _png_bytes()
            history_dir = root / "history"

            def call(uploads, **kwargs):
                options = {
                    "root": root,
                    "history_dir": history_dir,
                    "persist": False,
                    "predictor": _fake_predictor(),
                }
                options.update(kwargs)
                return services.run_upload_prediction(uploads, **options)

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([])
            self.assertEqual(ctx.exception.code, "no_files")
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_Upload("a.png", png), _Upload("b.png", png)], max_files=1)
            self.assertEqual(ctx.exception.code, "too_many_files")
            self.assertEqual(ctx.exception.status_code, 413)

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_Upload("photo.gif", png)])
            self.assertEqual(ctx.exception.code, "unsupported_file_type")

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_Upload("photo.png", png, "text/plain")])
            self.assertEqual(ctx.exception.code, "unsupported_media_type")
            self.assertEqual(ctx.exception.status_code, 415)

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_Upload("photo.png", b"")])
            self.assertEqual(ctx.exception.code, "empty_file")

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_Upload("photo.png", png)], max_file_size=10)
            self.assertEqual(ctx.exception.code, "file_too_large")
            self.assertEqual(ctx.exception.status_code, 413)

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_SizedUpload("gros.png", 11)], max_file_size=10)
            self.assertEqual(ctx.exception.code, "file_too_large")
            self.assertEqual(ctx.exception.details["size_bytes"], 11)

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_Upload("photo.png", b"not-an-image")])
            self.assertEqual(ctx.exception.code, "invalid_image")

            with self.assertRaises(services.PredictionValidationError) as ctx:
                call([_FailingUpload("photo.png", png)])
            self.assertEqual(ctx.exception.code, "upload_read_error")

            for parameters in (
                {"conf": "1.5"},
                {"conf": "abc"},
                {"iou": "0"},
                {"imgsz": "10"},
                {"max_det": "0"},
                {"device": "   "},
            ):
                with self.subTest(parameters=parameters):
                    with self.assertRaises(
                        services.PredictionValidationError
                    ) as ctx:
                        call([_Upload("a.png", png)], **parameters)
                    self.assertEqual(ctx.exception.code, "invalid_parameter")

            def unavailable(*_args, **_kwargs):
                raise services.InferenceUnavailableError("ultralytics absent")

            with self.assertRaises(services.PredictionServiceError) as ctx:
                call([_Upload("a.png", png)], predictor=unavailable)
            self.assertEqual(ctx.exception.code, "inference_unavailable")
            self.assertEqual(ctx.exception.status_code, 503)

            def broken(*_args, **_kwargs):
                raise services.InferenceError("échec simulé")

            with self.assertRaises(services.PredictionServiceError) as ctx:
                call([_Upload("a.png", png)], predictor=broken)
            self.assertEqual(ctx.exception.code, "inference_failed")
            self.assertEqual(ctx.exception.status_code, 500)

            model.unlink()
            with self.assertRaises(services.PredictionServiceError) as ctx:
                call([_Upload("a.png", png)])
            self.assertEqual(ctx.exception.code, "model_unavailable")
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertFalse(history_dir.exists())

    def test_history_validation_and_missing_directory(self) -> None:
        assert services is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history_dir = root / "absent"
            self.assertEqual(
                services.list_prediction_history(
                    root=root, history_dir=history_dir
                ),
                [],
            )
            with self.assertRaises(services.PredictionValidationError) as ctx:
                services.get_prediction_history(
                    "../secret", root=root, history_dir=history_dir
                )
            self.assertEqual(ctx.exception.code, "invalid_analysis_id")
            with self.assertRaises(services.PredictionNotFoundError) as ctx:
                services.get_prediction_history(
                    "introuvable", root=root, history_dir=history_dir
                )
            self.assertEqual(ctx.exception.code, "analysis_not_found")
            self.assertEqual(ctx.exception.status_code, 404)


@unittest.skipUnless(
    HAS_BACKEND and HAS_DJANGO and HAS_PIL,
    "Django ou dépendances backend absentes",
)
class PredictionViewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        assert django is not None
        if str(BACKEND_DIR) not in sys.path:
            sys.path.insert(0, str(BACKEND_DIR))
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
        django.setup()

    def test_models_predictions_and_history_endpoints(self) -> None:
        assert services is not None
        assert override_settings is not None
        assert Client is not None
        assert SimpleUploadedFile is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_workspace(root)
            history_dir = root / "history"
            png = _png_bytes()
            calls: list[dict] = []
            settings_override = override_settings(
                AEROSENSE_ROOT=str(root),
                PREDICTION_HISTORY_DIR=str(history_dir),
                MODEL_REGISTRY_DIR="",
                PREDICTION_MAX_FILES=4,
                PREDICTION_MAX_FILE_SIZE=1_000_000,
                PREDICTION_DEVICE="cpu",
                ALLOWED_HOSTS=["testserver", "localhost", "backend"],
            )
            with settings_override:
                client = Client(enforce_csrf_checks=True)

                response = client.get("/api/models/")
                self.assertEqual(response.status_code, 200)
                payload = response.json()
                self.assertTrue(payload["model"]["exists"])
                self.assertEqual(payload["model"]["name"], "best.pt")
                self.assertEqual(payload["model"]["source"], "params")
                self.assertIsNone(payload["model"]["version"])
                self.assertIsNone(payload["deployment"])
                self.assertEqual(payload["warnings"], [])
                self.assertEqual(payload["classes"], ["crack", "dent"])
                self.assertEqual(payload["inference"]["device"], "cpu")
                self.assertEqual(payload["limits"]["max_files"], 4)
                self.assertEqual(
                    payload["limits"]["max_file_size_bytes"], 1_000_000
                )

                with mock.patch(
                    "aerosense_api.services.predict_single_image",
                    side_effect=_fake_single_predictor(calls),
                ):
                    response = client.post(
                        "/api/predictions/",
                        {
                            "images": [
                                SimpleUploadedFile(
                                    "a.png", png, content_type="image/png"
                                ),
                                SimpleUploadedFile(
                                    "b.png", png, content_type="image/png"
                                ),
                            ],
                            "conf": "0.4",
                            "iou": "0.6",
                            "imgsz": "320",
                            "device": "cpu",
                        },
                    )
                self.assertEqual(response.status_code, 201, response.content)
                record = response.json()
                self.assertEqual(record["images_count"], 2)
                self.assertEqual(record["detections_count"], 4)
                self.assertEqual(record["config"]["conf"], 0.4)
                self.assertEqual(len(calls), 2)
                analysis_id = record["analysis_id"]
                self.assertTrue(
                    (history_dir / f"{analysis_id}.json").is_file()
                )

                response = client.get("/api/predictions/history/")
                self.assertEqual(response.status_code, 200)
                listing = response.json()
                self.assertEqual(listing["count"], 1)
                self.assertEqual(
                    listing["items"][0]["analysis_id"], analysis_id
                )

                response = client.get(
                    f"/api/predictions/history/{analysis_id}/"
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), record)

    def test_api_error_contracts(self) -> None:
        assert services is not None
        assert override_settings is not None
        assert Client is not None
        assert SimpleUploadedFile is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_workspace(root)
            history_dir = root / "history"
            settings_override = override_settings(
                AEROSENSE_ROOT=str(root),
                PREDICTION_HISTORY_DIR=str(history_dir),
                MODEL_REGISTRY_DIR="",
                PREDICTION_MAX_FILES=1,
                PREDICTION_MAX_FILE_SIZE=1_000_000,
                PREDICTION_DEVICE="cpu",
                ALLOWED_HOSTS=["testserver", "localhost", "backend"],
            )
            with settings_override:
                client = Client(enforce_csrf_checks=True)

                response = client.get("/api/predictions/")
                self.assertEqual(response.status_code, 405)
                self.assertEqual(response["Allow"], "POST")
                self.assertEqual(
                    response.json()["error"]["code"], "method_not_allowed"
                )

                response = client.post("/api/models/")
                self.assertEqual(response.status_code, 405)
                self.assertEqual(response["Allow"], "GET")

                response = client.post("/api/predictions/", {})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "no_files")

                response = client.post(
                    "/api/predictions/",
                    {
                        "images": SimpleUploadedFile(
                            "notes.txt", b"hello", content_type="text/plain"
                        )
                    },
                )
                self.assertEqual(response.status_code, 400)
                error = response.json()["error"]
                self.assertEqual(error["code"], "unsupported_file_type")
                self.assertEqual(error["details"]["filename"], "notes.txt")

                png = _png_bytes()
                response = client.post(
                    "/api/predictions/",
                    {
                        "images": [
                            SimpleUploadedFile(
                                "a.png", png, content_type="image/png"
                            ),
                            SimpleUploadedFile(
                                "b.png", png, content_type="image/png"
                            ),
                        ]
                    },
                )
                self.assertEqual(response.status_code, 413)
                self.assertEqual(response.json()["error"]["code"], "too_many_files")

                response = client.post(
                    "/api/predictions/",
                    {
                        "images": SimpleUploadedFile(
                            "a.png", png, content_type="image/png"
                        ),
                        "conf": "1.5",
                    },
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.json()["error"]["code"], "invalid_parameter"
                )

                response = client.get(
                    "/api/predictions/history/", {"limit": "abc"}
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.json()["error"]["code"], "invalid_parameter"
                )

                response = client.get("/api/predictions/history/x.y/")
                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.json()["error"]["code"], "invalid_analysis_id"
                )

                response = client.get(
                    "/api/predictions/history/introuvable/"
                )
                self.assertEqual(response.status_code, 404)
                self.assertEqual(
                    response.json()["error"]["code"], "analysis_not_found"
                )

                with mock.patch(
                    "aerosense_api.services.predict_single_image",
                    side_effect=services.InferenceError("panne simulée"),
                ):
                    response = client.post(
                        "/api/predictions/",
                        {
                            "images": SimpleUploadedFile(
                                "a.png", png, content_type="image/png"
                            )
                        },
                    )
                self.assertEqual(response.status_code, 500)
                self.assertEqual(
                    response.json()["error"]["code"], "inference_failed"
                )

                with mock.patch(
                    "aerosense_api.services.run_upload_prediction",
                    side_effect=RuntimeError("panne interne simulée"),
                ), self.assertLogs("aerosense_api.views", level="ERROR"):
                    response = client.post(
                        "/api/predictions/",
                        {
                            "images": SimpleUploadedFile(
                                "a.png", png, content_type="image/png"
                            )
                        },
                    )
                self.assertEqual(response.status_code, 500)
                self.assertEqual(
                    response.json()["error"]["code"], "internal_error"
                )

    def test_model_missing_returns_503(self) -> None:
        assert override_settings is not None
        assert Client is not None
        assert SimpleUploadedFile is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _make_workspace(root)
            model.unlink()
            settings_override = override_settings(
                AEROSENSE_ROOT=str(root),
                PREDICTION_HISTORY_DIR=str(root / "history"),
                ALLOWED_HOSTS=["testserver"],
            )
            with settings_override:
                client = Client()
                response = client.get("/api/models/")
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()["model"]["exists"])
                response = client.post(
                    "/api/predictions/",
                    {
                        "images": SimpleUploadedFile(
                            "a.png",
                            _png_bytes(),
                            content_type="image/png",
                        )
                    },
                )
                self.assertEqual(response.status_code, 503)
                self.assertEqual(
                    response.json()["error"]["code"], "model_unavailable"
                )


@unittest.skipUnless(HAS_FRONTEND_API, "client API frontend indisponible")
class FrontendApiClientTests(unittest.TestCase):
    def test_backend_base_url_strips_trailing_slash(self) -> None:
        assert frontend_api is not None
        with mock.patch.dict(
            os.environ, {"BACKEND_API_URL": "http://backend:8000/"}, clear=False
        ):
            self.assertEqual(
                frontend_api.backend_base_url(), "http://backend:8000"
            )

    def test_predict_images_builds_multipart_request(self) -> None:
        assert frontend_api is not None
        response = mock.Mock(ok=True, status_code=201)
        response.json.return_value = {"analysis_id": "a1"}
        with mock.patch(
            "frontend.utils.api.requests.request", return_value=response
        ) as request:
            result = frontend_api.predict_images(
                [("photo.png", b"abc", "image/png")],
                conf=0.25,
                iou=0.7,
                imgsz=640,
                max_det=300,
                device="cpu",
                base_url="http://api.local",
                timeout=30,
            )
        self.assertEqual(result, {"analysis_id": "a1"})
        args, kwargs = request.call_args
        self.assertEqual(args, ("POST", "http://api.local/api/predictions/"))
        self.assertEqual(kwargs["timeout"], 30)
        files = kwargs["files"]
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0][0], "images")
        filename, content, content_type = files[0][1]
        self.assertEqual(filename, "photo.png")
        self.assertEqual(content, b"abc")
        self.assertEqual(content_type, "image/png")
        self.assertEqual(
            kwargs["data"],
            {
                "conf": "0.2500",
                "iou": "0.7000",
                "imgsz": 640,
                "max_det": 300,
                "device": "cpu",
            },
        )

    def test_client_errors_are_normalized(self) -> None:
        assert frontend_api is not None
        with self.assertRaises(frontend_api.BackendAPIError) as ctx:
            frontend_api.predict_images([], base_url="http://api.local")
        self.assertEqual(ctx.exception.code, "no_files")

        error_response = mock.Mock(ok=False, status_code=413)
        error_response.json.return_value = {
            "error": {
                "code": "file_too_large",
                "message": "Fichier trop volumineux.",
                "details": {"filename": "a.png"},
            }
        }
        with mock.patch(
            "frontend.utils.api.requests.request", return_value=error_response
        ):
            with self.assertRaises(frontend_api.BackendAPIError) as ctx:
                frontend_api.predict_images(
                    [("a.png", b"abc", "image/png")],
                    base_url="http://api.local",
                )
        self.assertEqual(ctx.exception.status_code, 413)
        self.assertEqual(ctx.exception.code, "file_too_large")
        self.assertEqual(ctx.exception.message, "Fichier trop volumineux.")
        self.assertEqual(ctx.exception.details, {"filename": "a.png"})

        plain_error = mock.Mock(ok=False, status_code=502)
        plain_error.json.side_effect = ValueError("pas du json")
        with mock.patch(
            "frontend.utils.api.requests.request", return_value=plain_error
        ):
            with self.assertRaises(frontend_api.BackendAPIError) as ctx:
                frontend_api.get_model_info(base_url="http://api.local")
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("502", ctx.exception.message)

        import requests

        with mock.patch(
            "frontend.utils.api.requests.request",
            side_effect=requests.ConnectionError("refusé"),
        ):
            with self.assertRaises(frontend_api.BackendAPIError) as ctx:
                frontend_api.get_model_info(base_url="http://api.local")
        self.assertEqual(ctx.exception.code, "connection_error")

        bad_json = mock.Mock(ok=True, status_code=200)
        bad_json.json.side_effect = ValueError("json invalide")
        with mock.patch(
            "frontend.utils.api.requests.request", return_value=bad_json
        ):
            with self.assertRaises(frontend_api.BackendAPIError) as ctx:
                frontend_api.get_model_info(base_url="http://api.local")
        self.assertEqual(ctx.exception.code, "invalid_response")

    def test_history_and_model_info_requests(self) -> None:
        assert frontend_api is not None
        response = mock.Mock(ok=True, status_code=200)
        response.json.return_value = {"items": [{"analysis_id": "a1"}]}
        with mock.patch(
            "frontend.utils.api.requests.request", return_value=response
        ) as request:
            items = frontend_api.get_prediction_history(
                limit=5, base_url="http://api.local"
            )
        self.assertEqual(items, [{"analysis_id": "a1"}])
        args, kwargs = request.call_args
        self.assertEqual(
            args, ("GET", "http://api.local/api/predictions/history/")
        )
        self.assertEqual(kwargs["params"], {"limit": 5})
        self.assertEqual(kwargs["timeout"], 10)

        response.json.return_value = {"analysis_id": "a1", "images": []}
        with mock.patch(
            "frontend.utils.api.requests.request", return_value=response
        ) as request:
            detail = frontend_api.get_prediction_history_detail(
                "a1", base_url="http://api.local"
            )
        self.assertEqual(detail["analysis_id"], "a1")
        self.assertEqual(
            request.call_args.args,
            ("GET", "http://api.local/api/predictions/history/a1/"),
        )

        with self.assertRaises(frontend_api.BackendAPIError) as ctx:
            frontend_api.get_prediction_history_detail(
                "../secret", base_url="http://api.local"
            )
        self.assertEqual(ctx.exception.code, "invalid_analysis_id")

        response.json.return_value = {"model": {"exists": True}}
        with mock.patch(
            "frontend.utils.api.requests.request", return_value=response
        ) as request:
            info = frontend_api.get_model_info(base_url="http://api.local")
        self.assertTrue(info["model"]["exists"])
        self.assertEqual(
            request.call_args.args,
            ("GET", "http://api.local/api/models/"),
        )


if __name__ == "__main__":
    unittest.main()
