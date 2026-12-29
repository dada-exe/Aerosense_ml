"""Tests unitaires du pipeline capteurs (AE Features et SHM)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.io import savemat

try:  # h5py n'est requis que pour la sonde MAT v7.3
    import h5py
except ImportError:  # pragma: no cover - environnement minimal
    h5py = None

import main as cli
from ml.prefect.mlflow_utils.tracker import (
    ExperimentError,
    experiment_exit_code,
    log_sensor_experiment,
)
from ml.prefect.temporal import sensor_baseline as sb
from ml.prefect.temporal import sensor_data as sd
from ml.prefect.temporal import sensor_prepare as sp
from ml.prefect.temporal import sensor_sequence as ss
from ml.prefect.vision.params import load_params

ROOT = Path(__file__).resolve().parents[1]
FEATURE_NAMES = tuple(f"feature_{index:03d}" for index in range(201))


def _run_cli(arguments: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(arguments)
    return code, buffer.getvalue()


def _base_params_data() -> dict:
    return copy.deepcopy(dict(load_params(ROOT / "params.yaml").data))


def _write_params(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _sample_features(cycles: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    normalized = cycles / float(cycles.max())
    matrix = np.zeros((cycles.size, 201), dtype=np.float64)
    matrix[:, 0] = normalized
    matrix[:, 1] = 0.5 * normalized
    # Colonne constante (variance nulle) pour garder un signal simple.
    matrix[:, 2] = float(rng.normal())
    return matrix


def _mat_v5_tag(tag_type: int, payload: bytes) -> bytes:
    padding = b"\x00" * ((-len(payload)) % 8)
    return struct.pack("<II", tag_type, len(payload)) + payload + padding


def _write_synthetic_signal_v5(path: Path) -> None:
    """Écrit un faux fichier Signals v5: table MCOS + tag de payload géant."""
    nested = _mat_v5_tag(
        14,
        _mat_v5_tag(6, struct.pack("<II", 13, 0))
        + _mat_v5_tag(5, struct.pack("<ii", 6, 1))
        + _mat_v5_tag(1, b"")
        + _mat_v5_tag(
            6, struct.pack("<6I", 3707764736, 2, 1, 1, 1, 1)
        ),
    )
    body = b"".join(
        (
            _mat_v5_tag(6, struct.pack("<II", 17, 0)),
            _mat_v5_tag(1, b"Signals"),
            _mat_v5_tag(1, b"MCOS"),
            _mat_v5_tag(1, b"table"),
            nested,
        )
    )
    compressed = zlib.compress(_mat_v5_tag(14, body))
    header = b"MATLAB 5.0 MAT-file, Platform: Test".ljust(128, b" ")
    # Le deuxième élément déclare 4 Go sans fournir le payload : la sonde ne
    # doit lire que son en-tête de 8 octets.
    path.write_bytes(
        header
        + struct.pack("<II", 15, len(compressed))
        + compressed
        + struct.pack("<II", 15, 4_000_000_000)
    )


def _write_synthetic_signal_v73(path: Path) -> None:
    assert h5py is not None
    with h5py.File(path, "w", userblock_size=512, libver="latest") as handle:
        dataset = handle.create_dataset(
            "Signals",
            data=np.array([[3707764736, 2, 1, 1, 1, 1]], dtype=np.uint32),
        )
        dataset.attrs["MATLAB_class"] = np.bytes_("table")
        dataset.attrs["MATLAB_object_decode"] = np.int32(3)
        subsystem = handle.create_group("#subsystem#")
        subsystem.create_dataset(
            "MCOS", data=np.zeros((1, 1), dtype=np.uint8)
        )
        refs = handle.create_group("#refs#")
        refs.create_group("never_visited")
    with path.open("r+b") as raw:
        raw.write(
            b"MATLAB 7.3 MAT-file, Platform: Test".ljust(512, b" ")
        )


def _write_synthetic_cache(
    processed_dir: Path,
    *,
    conditions: tuple[str, ...] = ("LW100Int100", "LW500Int500"),
    specimens: tuple[int, ...] = (1, 2, 3, 4, 5),
    cycle_count: int = 10,
) -> Path:
    """Crée un cache AE synthétique valide (features + manifeste)."""
    cache = sd.ae_cache_dir(processed_dir)
    cache.mkdir(parents=True, exist_ok=True)
    names_path = cache / "feature_names.txt"
    names_path.write_text("\n".join(FEATURE_NAMES) + "\n", encoding="utf-8")
    conditions_payload: dict[str, dict] = {}
    for condition in conditions:
        parsed, lw, interval = sd.parse_ae_condition(condition)
        assert parsed == condition
        condition_dir = cache / condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        samples: list[dict] = []
        for specimen in specimens:
            cycles = np.arange(1, cycle_count + 1, dtype=np.float64) * 1000.0
            features = _sample_features(cycles, specimen)
            sample_path = condition_dir / f"sample_{specimen:02d}.mat"
            savemat(
                str(sample_path),
                {"features": features, "time_cycle": cycles},
            )
            samples.append(
                {
                    "specimen": int(specimen),
                    "path": f"{condition}/{sample_path.name}",
                    "windows": int(cycle_count),
                    "time_cycle_min": float(cycles[0]),
                    "time_cycle_max": float(cycles[-1]),
                    "sha256": sd.sha256_file(sample_path),
                }
            )
        conditions_payload[condition] = {
            "lw": lw,
            "interval": interval,
            "source_filename": f"Features_{condition}Cycle.mat",
            "source_sha256": "0" * 64,
            "source_bytes": 0,
            "samples": samples,
        }
    manifest = {
        "schema_version": 1,
        "generated_at": "2026-01-01T00:00:00Z",
        "converter": "ml/prefect/temporal/matlab/export_ae_features.m",
        "feature_count": 201,
        "feature_names": list(FEATURE_NAMES),
        "source_directory": "synthetic",
        "conditions": conditions_payload,
        "ignored_cache_dirs": [],
    }
    sd.atomic_write_json(cache / "manifest.json", manifest)
    return cache


def _fake_matlab_runner(
    processed_dir: Path,
    raw_dir: Path,
    calls: list[list[str]],
    *,
    specimens: tuple[int, ...] = (1, 2),
):
    cache = sd.ae_cache_dir(processed_dir)

    def runner(command, *, timeout):
        calls.append(list(command))
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "feature_names.txt").write_text(
            "\n".join(FEATURE_NAMES) + "\n", encoding="utf-8"
        )
        for raw_path in sorted(raw_dir.glob("Features_*.mat")):
            condition, _, _ = sd.parse_ae_feature_filename(raw_path.name)
            condition_dir = cache / condition
            condition_dir.mkdir(parents=True, exist_ok=True)
            for specimen in specimens:
                cycles = np.array(
                    [1000.0, 2000.0, 2000.0, 3000.0, 4000.0, 5000.0]
                )
                savemat(
                    str(condition_dir / f"sample_{specimen:02d}.mat"),
                    {
                        "features": _sample_features(cycles, specimen),
                        "time_cycle": cycles,
                    },
                )
        return subprocess.CompletedProcess(
            command, 0, stdout="export ok", stderr=""
        )

    return runner


class SensorDataTests(unittest.TestCase):
    def test_parse_conditions_and_discover_raw_files(self) -> None:
        self.assertEqual(sd.parse_ae_condition("LW5000Int100"), ("LW5000Int100", 5000, 100))
        self.assertEqual(
            sd.parse_ae_feature_filename("Features_LW100Int500Cycle.mat"),
            ("LW100Int500", 100, 500),
        )
        for invalid in ("LWInt100", "LW100-Int100", "condition"):
            with self.subTest(condition=invalid):
                with self.assertRaises(sd.SensorDataError):
                    sd.parse_ae_condition(invalid)
        with self.assertRaises(sd.SensorDataError):
            sd.parse_ae_feature_filename("Signals_LW100Int100Cycle.mat")

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            feature_path = raw / "Features_LW100Int100Cycle.mat"
            signal_path = raw / "Signals_LW100Int100Cycle.mat"
            savemat(str(feature_path), {"x": np.zeros(2)})
            savemat(str(signal_path), {"x": np.zeros(2)})

            features = sd.discover_ae_feature_files(raw)
            self.assertEqual(len(features), 1)
            self.assertEqual(features[0]["condition"], "LW100Int100")
            self.assertEqual(features[0]["lw"], 100)
            self.assertEqual(features[0]["interval"], 100)
            self.assertEqual(features[0]["format"], "matlab_v5")
            self.assertEqual(features[0]["bytes"], feature_path.stat().st_size)

            signals = sd.discover_ae_signal_files(raw)
            self.assertEqual(len(signals), 1)
            self.assertEqual(signals[0]["condition"], "LW100Int100")
            self.assertEqual(signals[0]["format"], "matlab_v5")
            self.assertTrue(signals[0]["filename"].startswith("Signals_"))

    def test_ae_run_validation_accepts_repeated_cycles_and_rejects_decreasing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample_01.mat"
            cycles = np.array([1000.0, 1000.0, 2000.0, 3000.0])
            savemat(
                str(path),
                {
                    "features": _sample_features(cycles, 1),
                    "time_cycle": cycles,
                },
            )
            run = sd.load_ae_run_file(
                path,
                condition="LW100Int100",
                specimen=1,
                feature_names=FEATURE_NAMES,
            )
            self.assertEqual(run.features.shape, (4, 201))
            validation = sd.validate_ae_runs([run])
            self.assertTrue(validation["is_valid"])
            self.assertEqual(validation["stats"]["windows"], 4)

            decreasing = Path(tmp) / "sample_02.mat"
            savemat(
                str(decreasing),
                {
                    "features": _sample_features(cycles, 2),
                    "time_cycle": np.array([1000.0, 3000.0, 2000.0, 4000.0]),
                },
            )
            with self.assertRaises(sd.SensorDataError):
                sd.load_ae_run_file(
                    decreasing,
                    condition="LW100Int100",
                    specimen=2,
                    feature_names=FEATURE_NAMES,
                )

            bad_features = Path(tmp) / "sample_03.mat"
            savemat(
                str(bad_features),
                {
                    "features": np.zeros((4, 200), dtype=np.float64),
                    "time_cycle": cycles,
                },
            )
            with self.assertRaises(sd.SensorDataError):
                sd.load_ae_run_file(
                    bad_features,
                    condition="LW100Int100",
                    specimen=3,
                    feature_names=FEATURE_NAMES,
                )

    def test_signal_probe_is_metadata_only_v5_and_v7_3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            v5_path = raw / "Signals_LW100Int100Cycle.mat"
            _write_synthetic_signal_v5(v5_path)
            if h5py is not None:
                _write_synthetic_signal_v73(
                    raw / "Signals_LW500Int500Cycle.mat"
                )
            entries = sd.discover_ae_signal_files(raw)
            by_name = {entry["filename"]: entry for entry in entries}
            v5 = by_name["Signals_LW100Int100Cycle.mat"]
            self.assertEqual(v5["format"], "matlab_v5")
            probe = v5["probe"]
            self.assertEqual(probe["mode"], "metadata_only")
            self.assertFalse(probe["payload_loaded"])
            self.assertTrue(probe["table_detected"])
            self.assertIsNone(probe["error"])
            self.assertEqual(probe["mcos_payload_compressed_bytes"], 4_000_000_000)
            self.assertEqual(
                probe["variables"],
                [
                    {
                        "name": "Signals",
                        "matlab_class": "table",
                        "container": "mcos_opaque",
                        "class_system": "MCOS",
                        "class_id": 17,
                    }
                ],
            )

            if h5py is not None:
                v73 = by_name["Signals_LW500Int500Cycle.mat"]
                self.assertEqual(v73["format"], "matlab_v7_3_hdf5")
                probe73 = v73["probe"]
                self.assertFalse(probe73["payload_loaded"])
                self.assertTrue(probe73["table_detected"])
                self.assertIsNone(probe73["error"])
                self.assertEqual(probe73["subsystem_keys"], ["MCOS"])
                self.assertEqual(probe73["variables"][0]["name"], "Signals")
                self.assertEqual(
                    probe73["variables"][0]["matlab_class"], "table"
                )

    def test_shm_loader_preserves_complex_frf_and_window_signal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shm.mat"
            n_samples = 100
            n_freq = 51
            fs = 10.0
            t = np.arange(n_samples, dtype=np.float64) / fs
            freq = np.linspace(0.0, 5.0, n_freq)
            signal = np.ones((n_samples, 2, 2), dtype=np.float64)
            frf = (
                np.ones((n_freq, 2, 2), dtype=np.float64)
                + 1j * np.full((n_freq, 2, 2), 0.25)
            )
            frf_noise = (
                np.ones((n_freq, 2, 2), dtype=np.float64)
                - 1j * np.full((n_freq, 2, 2), 0.5)
            )
            modal = np.ones((10, 3, 2, 2), dtype=np.float64)
            savemat(
                str(path),
                {
                    "fs": np.array([[fs]]),
                    "freq": freq.reshape(-1, 1),
                    "t": t.reshape(-1, 1),
                    "signal": signal,
                    "FRF": frf,
                    "FRF_noise": frf_noise,
                    "modal": modal,
                },
            )
            data = sd.load_shm_file(path)
            self.assertEqual(data.fs, fs)
            self.assertEqual(data.frf.dtype, np.complex128)
            self.assertEqual(data.frf_noise.dtype, np.complex128)
            self.assertTrue(np.allclose(np.imag(data.frf), 0.25))
            self.assertTrue(np.allclose(np.imag(data.frf_noise), -0.5))
            summary = data.summary()
            self.assertTrue(summary["frf_has_nonzero_imag"])
            self.assertTrue(summary["all_finite"])
            self.assertEqual(summary["signal_shape"], [100, 2, 2])

            missing = Path(tmp) / "missing.mat"
            savemat(str(missing), {"fs": np.array([[fs]])})
            with self.assertRaises(sd.SensorDataError):
                sd.load_shm_file(missing)

            bad_time = Path(tmp) / "bad_time.mat"
            bad_t = t.copy()
            bad_t[5] = bad_t[4]
            savemat(
                str(bad_time),
                {
                    "fs": np.array([[fs]]),
                    "freq": freq.reshape(-1, 1),
                    "t": bad_t.reshape(-1, 1),
                    "signal": signal,
                    "FRF": frf,
                    "FRF_noise": frf_noise,
                    "modal": modal,
                },
            )
            with self.assertRaises(sd.SensorDataError):
                sd.load_shm_file(bad_time)

        one_dimensional = np.arange(10, dtype=np.float64)
        windows_1d = sd.window_signal(one_dimensional, 4, 0.5)
        self.assertEqual(windows_1d.shape, (4, 4))
        self.assertTrue(np.array_equal(windows_1d[0], [0, 1, 2, 3]))
        self.assertTrue(np.array_equal(windows_1d[1], [2, 3, 4, 5]))

        two_dimensional = np.arange(20, dtype=np.float64).reshape(10, 2)
        windows_2d = sd.window_signal(two_dimensional, 4, 0.5)
        self.assertEqual(windows_2d.shape, (4, 4, 2))
        self.assertTrue(np.array_equal(windows_2d[0], two_dimensional[:4]))

        for window_size, overlap in ((0, 0.0), (4, 1.0), (4, -0.1), (11, 0.0)):
            with self.subTest(window_size=window_size, overlap=overlap):
                with self.assertRaises(ValueError):
                    sd.window_signal(one_dimensional, window_size, overlap)


class SensorPrepareTests(unittest.TestCase):
    def test_prepare_ae_features_with_fake_matlab_and_up_to_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw = tmp_path / "raw"
            processed = tmp_path / "processed"
            raw.mkdir()
            raw_hashes: dict[str, str] = {}
            for condition in ("LW100Int100", "LW500Int500"):
                feature_path = raw / f"Features_{condition}Cycle.mat"
                savemat(str(feature_path), {"dummy": np.zeros(2)})
                raw_hashes[feature_path.name] = sd.sha256_file(feature_path)
            (raw / "Signals_LW100Int100Cycle.mat").write_bytes(b"dummy")

            calls: list[list[str]] = []
            runner = _fake_matlab_runner(processed, raw, calls, specimens=(1, 2, 3))
            result = sp.prepare_ae_features(
                raw,
                processed,
                matlab="matlab-factice",
                runner=runner,
                matlab_timeout=12,
            )
            self.assertEqual(result["status"], "converted")
            self.assertTrue(result["converted"])
            self.assertEqual(len(calls), 1)
            self.assertIn("export_ae_features", calls[0][-1])
            self.assertEqual(result["validation"]["stats"]["runs"], 6)
            self.assertEqual(result["validation"]["stats"]["conditions"], 2)
            self.assertEqual(result["validation"]["stats"]["windows"], 36)
            self.assertEqual(result["manifest"]["feature_count"], 201)
            self.assertEqual(result["manifest"]["conditions"]["LW100Int100"]["lw"], 100)
            self.assertEqual(
                result["manifest"]["conditions"]["LW100Int100"]["samples"][0]["windows"],
                6,
            )
            for name, before in raw_hashes.items():
                self.assertEqual(sd.sha256_file(raw / name), before)
            self.assertEqual(len(sd.load_ae_runs(processed)), 6)

            second = sp.prepare_ae_features(raw, processed)
            self.assertEqual(second["status"], "up_to_date")
            self.assertFalse(second["converted"])

            forced_calls: list[list[str]] = []
            forced = sp.prepare_ae_features(
                raw,
                processed,
                matlab="matlab-factice",
                force=True,
                runner=_fake_matlab_runner(
                    processed, raw, forced_calls, specimens=(1, 2, 3)
                ),
            )
            self.assertEqual(forced["status"], "converted")
            self.assertEqual(len(forced_calls), 1)

            dry_processed = tmp_path / "dry_processed"
            dry_calls: list[list[str]] = []
            dry = sp.prepare_ae_features(
                raw,
                dry_processed,
                dry_run=True,
                runner=_fake_matlab_runner(raw, raw, dry_calls),
            )
            self.assertEqual(dry["status"], "dry_run")
            self.assertEqual(dry_calls, [])
            self.assertFalse(dry_processed.exists())

            failing_calls: list[list[str]] = []

            def failing_runner(command, *, timeout):
                failing_calls.append(list(command))
                return subprocess.CompletedProcess(
                    command, 1, stdout="", stderr="matlab boom"
                )

            with self.assertRaises(sp.SensorPrepareError):
                sp.prepare_ae_features(
                    raw,
                    tmp_path / "failed",
                    matlab="matlab-factice",
                    runner=failing_runner,
                )
            self.assertEqual(len(failing_calls), 1)

    def test_exploration_report_and_manifest_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw = tmp_path / "raw"
            raw.mkdir()
            for condition in ("LW100Int100", "LW500Int500"):
                savemat(
                    str(raw / f"Features_{condition}Cycle.mat"),
                    {"dummy": np.zeros(2)},
                )
            processed = tmp_path / "processed"
            _write_synthetic_cache(processed)
            shm_path = tmp_path / "shm.mat"
            n = 20
            fs = 10.0
            savemat(
                str(shm_path),
                {
                    "fs": np.array([[fs]]),
                    "freq": np.linspace(0.0, 5.0, 11).reshape(-1, 1),
                    "t": (np.arange(n) / fs).reshape(-1, 1),
                    "signal": np.ones((n, 2, 2)),
                    "FRF": np.ones((11, 2, 2), dtype=np.complex128) * 1j,
                    "FRF_noise": np.ones((11, 2, 2), dtype=np.complex128),
                    "modal": np.ones((10, 3, 2, 2)),
                },
            )
            signals = tmp_path / "signals"
            signals.mkdir()
            _write_synthetic_signal_v5(
                signals / "Signals_LW100Int100Cycle.mat"
            )
            report = sd.build_exploration_report(
                ae_features_dir=raw,
                ae_signals_dir=signals,
                shm_file=shm_path,
                processed_dir=processed,
                shm_window_seconds=1.0,
                shm_overlap=0.5,
                params_sha256="abc",
            )
            self.assertEqual(report["schema_version"], 1)
            self.assertEqual(len(report["raw"]["ae_features"]["files"]), 2)
            self.assertTrue(report["raw"]["shm"]["available"])
            self.assertEqual(report["shm_windowing"]["n_windows"], 3)
            self.assertTrue(report["processed_ae"]["available"])
            self.assertTrue(report["processed_ae"]["validation"]["is_valid"])
            self.assertEqual(report["raw"]["ae_signals"]["tables_detected"], 1)
            self.assertFalse(report["raw"]["ae_signals"]["payload_loaded"])
            formatted = sd.format_exploration_report(report)
            self.assertIn("EXPLORATION CAPTEURS", formatted)
            self.assertIn("sonde métadonnées : 1/1", formatted)

            cache = sd.ae_cache_dir(processed)
            manifest_path = cache / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["feature_names"] = manifest["feature_names"][:-1]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(sd.SensorDataError):
                sd.load_ae_manifest(processed)


class SensorBaselineTests(unittest.TestCase):
    def test_split_specimens_by_specimen_without_leakage(self) -> None:
        ratios = {"train": 0.67, "valid": 0.16, "test": 0.17}
        first = sb.split_specimens(list(range(1, 13)), ratios, 42)
        second = sb.split_specimens(list(range(1, 13)), ratios, 42)
        self.assertEqual(first, second)
        self.assertEqual({key: len(value) for key, value in first.items()}, {
            "train": 8,
            "valid": 2,
            "test": 2,
        })
        assigned = first["train"] + first["valid"] + first["test"]
        self.assertEqual(sorted(assigned), list(range(1, 13)))
        self.assertEqual(len(set(assigned)), 12)
        with self.assertRaises(sb.BaselineError):
            sb.split_specimens([1, 2], ratios, 42)
        with self.assertRaises(sb.BaselineError):
            sb.split_specimens(
                list(range(1, 13)),
                {"train": 1.0, "valid": 0.0, "test": 0.0},
                42,
            )
        with self.assertRaises(sb.BaselineError):
            sb.split_specimens(
                list(range(1, 13)),
                {"train": 0.5, "valid": 0.3, "test": 0.1},
                42,
            )

    def test_build_phase_dataset_uses_normalized_cycles(self) -> None:
        cycles = np.arange(1, 11, dtype=np.float64) * 1000.0
        run = sd.AERun(
            condition="LW100Int100",
            lw=100,
            interval=100,
            specimen=1,
            time_cycle=cycles,
            features=_sample_features(cycles, 1),
            feature_names=FEATURE_NAMES,
        )
        dataset = sb.build_phase_dataset(
            [run], early_fraction=0.2, late_fraction=0.2
        )
        self.assertEqual(dataset.X.shape, (5, 201))
        self.assertEqual(dataset.y.tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(dataset.condition.tolist(), ["LW100Int100"] * 5)
        self.assertEqual(dataset.specimen.tolist(), [1] * 5)
        self.assertEqual(dataset.runs_used, 1)
        with self.assertRaises(sb.BaselineError):
            sb.build_phase_dataset([run], early_fraction=0.6, late_fraction=0.4)
        with self.assertRaises(sb.BaselineError):
            sb.build_phase_dataset([], early_fraction=0.2, late_fraction=0.2)

    def test_baseline_scaler_fit_on_train_only_and_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            processed = tmp_path / "processed"
            _write_synthetic_cache(processed)
            params_data = _base_params_data()
            sensors = params_data["sensors"]
            sensors["processed_dir"] = str(processed)
            sensors["reports_dir"] = str(tmp_path / "reports")
            sensors["tracking_dir"] = str(tmp_path / "tracking")
            sensors["baseline"]["name"] = "synthetic_baseline"
            sensors["mlflow_tracking_uri"] = None
            params_path = _write_params(tmp_path / "params.yaml", params_data)
            params = load_params(params_path)

            runs = sd.load_ae_runs(processed)
            dataset = sb.build_phase_dataset(
                runs, early_fraction=0.2, late_fraction=0.2
            )
            self.assertEqual(dataset.runs_used, 10)
            self.assertEqual(len(dataset.y), 50)
            specimens = sorted(set(int(value) for value in np.unique(dataset.specimen)))
            specimen_split = sb.split_specimens(
                specimens, {"train": 0.67, "valid": 0.16, "test": 0.17}, 42
            )
            train_mask = np.isin(dataset.specimen, specimen_split["train"])
            body, artifacts = sb.compute_phase_baseline(
                dataset, specimen_split, max_iter=1000, seed=42
            )
            expected_mean = dataset.X[train_mask].mean(axis=0)
            self.assertTrue(
                np.allclose(np.asarray(artifacts["scaler_mean"]), expected_mean)
            )
            self.assertFalse(
                np.allclose(
                    np.asarray(artifacts["scaler_mean"]),
                    dataset.X.mean(axis=0),
                )
            )
            self.assertEqual(body["split"]["by"], "specimen")
            for split_name, values in body["split"]["specimens"].items():
                self.assertTrue(values, split_name)
            all_test_specimens = set(body["split"]["specimens"]["test"])
            self.assertTrue(
                all_test_specimens.isdisjoint(body["split"]["specimens"]["train"])
            )

            plan_result = sb.run_sensor_baseline(params, execute=False)
            self.assertEqual(plan_result["status"], "plan")
            output_path = Path(plan_result["plan"]["output_path"])
            self.assertFalse(output_path.exists())

            result = sb.run_sensor_baseline(
                params, execute=True, disable_mlflow=True
            )
            self.assertEqual(result["status"], "executed")
            self.assertEqual(result["exit_code"], 0)
            self.assertTrue(output_path.is_file())
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["name"], "synthetic_baseline")
            self.assertEqual(report["dataset"]["windows_selected"], 50)
            self.assertEqual(report["dataset"]["windows_early"], 20)
            self.assertEqual(report["dataset"]["windows_late"], 30)
            self.assertEqual(len(report["per_condition_test"]), 2)
            self.assertGreater(report["metrics"]["test"]["roc_auc"], 0.9)
            self.assertIn("BASELINE CAPTEURS AE — RESULTAT", sb.format_baseline_result(result))

            tracking_path = tmp_path / "tracking" / "synthetic_baseline.json"
            self.assertTrue(tracking_path.is_file())
            tracking = json.loads(tracking_path.read_text(encoding="utf-8"))
            self.assertEqual(tracking["run"]["type"], "sensor_baseline")
            self.assertEqual(tracking["run"]["name"], "synthetic_baseline")
            self.assertEqual(tracking["mlflow"]["status"], "disabled")
            self.assertEqual(
                tracking["run"]["report_sha256"], sd.sha256_file(output_path)
            )
            self.assertEqual(
                tracking["run"]["metrics"]["test_roc_auc"],
                report["metrics"]["test"]["roc_auc"],
            )

            with self.assertRaises(sb.BaselineError):
                sb.run_sensor_baseline(params, execute=True, disable_mlflow=True)
            again = sb.run_sensor_baseline(
                params,
                execute=True,
                overwrite=True,
                disable_mlflow=True,
            )
            self.assertEqual(again["status"], "executed")
            self.assertEqual(again["tracking"]["run"]["name"], "synthetic_baseline")

    def test_sensor_tracking_mlflow_optional_and_relog_resumes(self) -> None:
        class FakeActive:
            def __init__(self, run_id: str) -> None:
                self.info = SimpleNamespace(run_id=run_id)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class FakeMlflow:
            def __init__(self, *, fail: bool = False) -> None:
                self.fail = fail
                self.calls: list[tuple] = []
                self.start_kwargs: list[dict] = []

            def set_tracking_uri(self, uri: str) -> None:
                self.calls.append(("uri", uri))

            def set_experiment(self, name: str) -> None:
                self.calls.append(("experiment", name))

            def start_run(self, **kwargs):
                self.start_kwargs.append(kwargs)
                if self.fail:
                    raise RuntimeError("mlflow boom")
                return FakeActive(kwargs.get("run_id") or "run-1")

            def log_params(self, params: dict) -> None:
                if self.fail:
                    raise RuntimeError("mlflow boom")
                self.calls.append(("params", params))

            def log_metrics(self, metrics: dict) -> None:
                self.calls.append(("metrics", metrics))

            def set_tags(self, tags: dict) -> None:
                self.calls.append(("tags", tags))

            def log_artifact(self, path: str, artifact_path: str | None = None) -> None:
                self.calls.append(("artifact", path, artifact_path))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report_path = tmp_path / "reports" / "demo.json"
            report = {
                "schema_version": 1,
                "name": "demo_baseline",
                "task": "phase_classification",
                "provenance": {"ae_cache_manifest_sha256": "a" * 64},
                "config": {
                    "early_fraction": 0.2,
                    "late_fraction": 0.2,
                    "seed": 42,
                    "max_iter": 1000,
                    "ratios": {"train": 0.67, "valid": 0.16, "test": 0.17},
                },
                "dataset": {
                    "runs_total": 10,
                    "runs_used": 10,
                    "windows_selected": 50,
                    "windows_early": 20,
                    "windows_late": 30,
                    "features": 201,
                },
                "metrics": {
                    "train": {"accuracy": 0.9, "roc_auc": 0.95},
                    "valid": {"accuracy": 0.8, "roc_auc": None},
                    "test": {"accuracy": 0.7, "roc_auc": 0.75},
                },
            }
            sd.atomic_write_json(report_path, report)
            params_path = _write_params(
                tmp_path / "params.yaml", _base_params_data()
            )
            tracking_dir = tmp_path / "tracking"

            fake = FakeMlflow()
            record = log_sensor_experiment(
                report_path,
                params_path=params_path,
                tracking_dir=tracking_dir,
                mlflow_tracking_uri="http://mlflow.invalid",
                mlflow_experiment="aerosense-sensors-test",
                mlflow_module=fake,
                now="2026-01-01T00:00:00Z",
            )
            self.assertEqual(record["mlflow"]["status"], "logged")
            self.assertEqual(record["mlflow"]["run_id"], "run-1")
            self.assertEqual(experiment_exit_code(record), 0)
            self.assertEqual(fake.start_kwargs[-1]["run_name"], "demo_baseline")
            self.assertIn(("uri", "http://mlflow.invalid"), fake.calls)
            self.assertIn(("experiment", "aerosense-sensors-test"), fake.calls)
            metrics_call = next(call for call in fake.calls if call[0] == "metrics")
            self.assertEqual(metrics_call[1]["test_accuracy"], 0.7)
            self.assertNotIn("valid_roc_auc", metrics_call[1])
            params_call = next(call for call in fake.calls if call[0] == "params")
            self.assertEqual(params_call[1]["dataset_windows_selected"], 50)
            self.assertEqual(params_call[1]["baseline_name"], "demo_baseline")
            tags_call = next(call for call in fake.calls if call[0] == "tags")
            self.assertEqual(tags_call[1]["pipeline"], "sensors")
            artifact_call = next(call for call in fake.calls if call[0] == "artifact")
            self.assertEqual(artifact_call[1], str(report_path.resolve()))
            self.assertEqual(artifact_call[2], "sensor_report")
            record_file = tracking_dir / "demo_baseline.json"
            self.assertTrue(record_file.is_file())
            self.assertEqual(Path(record["record_file"]), record_file.resolve())

            resumed_fake = FakeMlflow()
            resumed = log_sensor_experiment(
                report_path,
                params_path=params_path,
                tracking_dir=tracking_dir,
                mlflow_tracking_uri="http://mlflow.invalid",
                mlflow_experiment="aerosense-sensors-test",
                mlflow_module=resumed_fake,
                now="2026-01-01T00:05:00Z",
            )
            self.assertEqual(resumed["mlflow"]["status"], "logged")
            self.assertEqual(resumed["mlflow"]["run_id"], "run-1")
            self.assertEqual(resumed_fake.start_kwargs[-1]["run_id"], "run-1")
            self.assertNotIn(
                "experiment", [call[0] for call in resumed_fake.calls]
            )
            self.assertEqual(
                len(list(tracking_dir.glob("demo_baseline*.json"))), 1
            )
            self.assertEqual(resumed["logged_at"], "2026-01-01T00:05:00Z")
            self.assertEqual(
                json.loads(record_file.read_text(encoding="utf-8"))["run"]["metrics"],
                resumed["run"]["metrics"],
            )

            failing_fake = FakeMlflow(fail=True)
            failed = log_sensor_experiment(
                report_path,
                params_path=params_path,
                tracking_dir=tracking_dir,
                mlflow_tracking_uri="http://mlflow.invalid",
                mlflow_module=failing_fake,
            )
            self.assertEqual(failed["mlflow"]["status"], "failed")
            self.assertIn("RuntimeError: mlflow boom", failed["mlflow"]["error"])
            self.assertEqual(experiment_exit_code(failed), 1)
            self.assertTrue(record_file.is_file())

            missing_report = tmp_path / "absent.json"
            with self.assertRaises(ExperimentError):
                log_sensor_experiment(
                    missing_report,
                    params_path=params_path,
                    tracking_dir=tracking_dir,
                    disable_mlflow=True,
                )

    def test_sensors_cli_commands_and_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            processed = tmp_path / "processed"
            _write_synthetic_cache(processed)
            raw = tmp_path / "raw"
            raw.mkdir()
            for condition in ("LW100Int100", "LW500Int500"):
                savemat(
                    str(raw / f"Features_{condition}Cycle.mat"),
                    {"dummy": np.zeros(2)},
                )
            params_data = _base_params_data()
            sensors = params_data["sensors"]
            sensors["ae_features_dir"] = str(raw)
            sensors["ae_signals_dir"] = str(tmp_path / "signals")
            sensors["shm_file"] = str(tmp_path / "absent_shm.mat")
            sensors["processed_dir"] = str(processed)
            sensors["reports_dir"] = str(tmp_path / "reports")
            sensors["tracking_dir"] = str(tmp_path / "tracking")
            sensors["baseline"]["name"] = "cli_baseline"
            params_path = _write_params(tmp_path / "params.yaml", params_data)

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "prepare",
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("Mode --dry-run", output)
            self.assertIn("Conditions (2)", output)

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "explore",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("EXPLORATION CAPTEURS", output)
            self.assertIn("Cache AE : 10 runs", output)
            self.assertTrue(
                (tmp_path / "reports" / "exploration" / "sensor_exploration.json").is_file()
            )

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "baseline",
                    "plan",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("PLAN BASELINE CAPTEURS AE", output)

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "baseline",
                    "run",
                    "--execute",
                    "--no-mlflow",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("BASELINE CAPTEURS AE — RESULTAT", output)
            self.assertIn("MLflow           : disabled", output)
            report_path = tmp_path / "reports" / "baseline" / "cli_baseline.json"
            self.assertTrue(report_path.is_file())
            self.assertTrue(
                (tmp_path / "tracking" / "cli_baseline.json").is_file()
            )

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "baseline",
                    "run",
                    "--execute",
                    "--no-mlflow",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("ERREUR", output)

            code, output = _run_cli(["labels", "--label", "capteurs"])
            self.assertEqual(code, 0)
            for command in (
                "sensors prepare",
                "sensors explore",
                "sensors baseline plan",
                "sensors baseline run",
            ):
                self.assertIn(command, output)


class SensorSequenceTests(unittest.TestCase):
    def test_build_phase_sequences_and_split_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            processed = Path(tmp) / "processed"
            _write_synthetic_cache(processed, cycle_count=20)
            runs = sd.load_ae_runs(processed)
            short_cycles = np.arange(1, 6, dtype=np.float64) * 1000.0
            short_run = sd.AERun(
                condition="LW900Int900",
                lw=900,
                interval=900,
                specimen=6,
                time_cycle=short_cycles,
                features=_sample_features(short_cycles, 6),
                feature_names=FEATURE_NAMES,
            )
            dataset = ss.build_phase_sequences(
                runs + [short_run],
                early_fraction=0.2,
                late_fraction=0.2,
                sequence_length=4,
                stride=4,
            )
            self.assertEqual(dataset.X.shape, (20, 4, 201))
            self.assertEqual(dataset.runs_total, 11)
            self.assertEqual(dataset.runs_used, 10)
            self.assertEqual(dataset.runs_skipped, 1)
            self.assertEqual(dataset.sequences_early, 10)
            self.assertEqual(dataset.sequences_late, 10)
            self.assertEqual(dataset.y.tolist().count(0), 10)
            self.assertEqual(dataset.y.tolist().count(1), 10)
            for row, label in enumerate(dataset.y):
                values = dataset.X[row, :, 0]
                if label == 0:
                    self.assertTrue(np.all(values <= 0.2 + 1e-12))
                else:
                    self.assertTrue(np.all(values >= 0.8 - 1e-12))
                self.assertTrue(np.all(np.diff(values) > 0))

            specimens = sorted(int(value) for value in np.unique(dataset.specimen))
            split = ss.split_specimens(
                specimens,
                {"train": 0.67, "valid": 0.16, "test": 0.17},
                42,
            )
            assigned = split["train"] + split["valid"] + split["test"]
            self.assertEqual(sorted(assigned), specimens)
            self.assertEqual(len(set(assigned)), len(specimens))
            self.assertEqual(len(split["train"]), 3)
            self.assertEqual(len(split["valid"]), 1)
            self.assertEqual(len(split["test"]), 1)

            with self.assertRaises(ss.SequenceError):
                ss.build_phase_sequences(
                    [short_run],
                    early_fraction=0.2,
                    late_fraction=0.2,
                    sequence_length=4,
                    stride=4,
                )
            with self.assertRaises(ss.SequenceError):
                ss.build_phase_sequences(
                    runs,
                    early_fraction=0.6,
                    late_fraction=0.4,
                    sequence_length=4,
                    stride=4,
                )
            with self.assertRaises(ss.SequenceError):
                ss.build_phase_sequences(
                    runs,
                    early_fraction=0.2,
                    late_fraction=0.2,
                    sequence_length=1,
                    stride=4,
                )
            with self.assertRaises(ss.SequenceError):
                ss.build_phase_sequences(
                    runs,
                    early_fraction=0.2,
                    late_fraction=0.2,
                    sequence_length=4,
                    stride=0,
                )

    def test_sequence_scaler_fit_on_train_only_and_cnn_end_to_end(self) -> None:
        from sklearn.preprocessing import RobustScaler

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            processed = tmp_path / "processed"
            _write_synthetic_cache(processed, cycle_count=20)
            runs = sd.load_ae_runs(processed)
            dataset = ss.build_phase_sequences(
                runs,
                early_fraction=0.2,
                late_fraction=0.2,
                sequence_length=4,
                stride=4,
            )
            self.assertEqual(dataset.X.shape, (20, 4, 201))
            specimens = sorted(int(value) for value in np.unique(dataset.specimen))
            specimen_split = ss.split_specimens(
                specimens,
                {"train": 0.67, "valid": 0.16, "test": 0.17},
                42,
            )
            config = ss.SequenceConfig(
                architecture="cnn1d",
                sequence_length=4,
                stride=4,
                hidden_size=4,
                epochs=2,
                batch_size=4,
                learning_rate=0.01,
                weight_decay=0.0,
                feature_clip=5.0,
                grad_clip=1.0,
                early_stopping_patience=2,
                seed=7,
                device="cpu",
            )
            body, artifacts = ss.compute_phase_sequence(
                dataset, specimen_split, config
            )
            train_mask = np.isin(
                dataset.specimen, specimen_split["train"]
            )
            expected_scaler = RobustScaler().fit(
                dataset.X[train_mask].reshape(-1, dataset.X.shape[2])
            )
            all_scaler = RobustScaler().fit(
                dataset.X.reshape(-1, dataset.X.shape[2])
            )
            self.assertTrue(
                np.allclose(artifacts["scaler_center"], expected_scaler.center_)
            )
            self.assertTrue(
                np.allclose(artifacts["scaler_scale"], expected_scaler.scale_)
            )
            self.assertFalse(
                np.allclose(artifacts["scaler_center"], all_scaler.center_)
            )
            self.assertEqual(artifacts["fit_sequences"], 12)
            self.assertEqual(artifacts["fit_windows"], 48)
            self.assertEqual(body["task"], "phase_sequence_classification")
            self.assertEqual(body["preprocessing"]["fit_split"], "train")
            self.assertEqual(body["preprocessing"]["feature_clip"], 5.0)
            self.assertEqual(body["model"]["architecture"], "cnn1d")
            self.assertTrue(1 <= body["model"]["best_epoch"] <= 2)
            self.assertLessEqual(body["model"]["epochs_ran"], 2)
            self.assertEqual(len(body["history"]), body["model"]["epochs_ran"])
            self.assertEqual(body["dataset"]["sequences_selected"], 20)
            self.assertEqual(body["dataset"]["sequences_early"], 10)
            self.assertEqual(body["dataset"]["sequences_late"], 10)
            self.assertEqual(body["dataset"]["windows_in_sequences"], 80)
            self.assertEqual(body["dataset"]["by_split"]["train"]["sequences"], 12)
            for split_name in sb.SPLIT_NAMES:
                split_metrics = body["metrics"][split_name]
                self.assertIn("accuracy", split_metrics)
                self.assertIn("f1_late", split_metrics)
                self.assertIn("roc_auc", split_metrics)
                self.assertIn(
                    "majority_baseline_accuracy", split_metrics
                )
            self.assertEqual(len(body["per_condition_test"]), 2)
            train_specimens = set(body["split"]["specimens"]["train"])
            test_specimens = set(body["split"]["specimens"]["test"])
            self.assertTrue(train_specimens.isdisjoint(test_specimens))

            params_data = _base_params_data()
            sensors = params_data["sensors"]
            sensors["processed_dir"] = str(processed)
            sensors["reports_dir"] = str(tmp_path / "reports")
            sensors["tracking_dir"] = str(tmp_path / "tracking")
            sensors["mlflow_tracking_uri"] = None
            sensors["sequence"].update(
                {
                    "name": "synthetic_cnn",
                    "architecture": "cnn1d",
                    "sequence_length": 4,
                    "stride": 4,
                    "hidden_size": 4,
                    "epochs": 2,
                    "batch_size": 4,
                    "learning_rate": 0.01,
                    "weight_decay": 0.0,
                    "feature_clip": 5.0,
                    "grad_clip": 1.0,
                    "early_stopping_patience": 2,
                    "seed": 7,
                    "device": "cpu",
                }
            )
            params_path = _write_params(tmp_path / "params.yaml", params_data)
            params = load_params(params_path)

            plan_result = ss.run_sensor_sequence(params, execute=False)
            self.assertEqual(plan_result["status"], "plan")
            output_path = Path(plan_result["plan"]["output_path"])
            self.assertFalse(output_path.exists())
            self.assertEqual(plan_result["plan"]["architecture"], "cnn1d")

            result = ss.run_sensor_sequence(
                params, execute=True, disable_mlflow=True
            )
            self.assertEqual(result["status"], "executed")
            self.assertEqual(result["exit_code"], 0)
            self.assertTrue(output_path.is_file())
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["name"], "synthetic_cnn")
            self.assertEqual(report["task"], "phase_sequence_classification")
            self.assertEqual(report["dataset"]["sequences_selected"], 20)
            self.assertEqual(report["model"]["architecture"], "cnn1d")
            self.assertEqual(report["config"]["sequence_length"], 4)
            self.assertEqual(report["config"]["split_seed"], 42)
            self.assertEqual(report["config"]["seed"], 7)
            self.assertIn("TEMPORELLE AE", ss.format_sequence_result(result))

            tracking_path = tmp_path / "tracking" / "synthetic_cnn.json"
            self.assertTrue(tracking_path.is_file())
            tracking = json.loads(tracking_path.read_text(encoding="utf-8"))
            self.assertEqual(tracking["run"]["type"], "sensor_sequence")
            self.assertEqual(tracking["run"]["name"], "synthetic_cnn")
            self.assertEqual(tracking["mlflow"]["status"], "disabled")
            self.assertEqual(
                tracking["run"]["metrics"]["test_accuracy"],
                report["metrics"]["test"]["accuracy"],
            )
            self.assertEqual(tracking["dataset"]["sequences_selected"], 20)

            with self.assertRaises(ss.SequenceError):
                ss.run_sensor_sequence(params, execute=True, disable_mlflow=True)
            again = ss.run_sensor_sequence(
                params,
                execute=True,
                overwrite=True,
                disable_mlflow=True,
            )
            self.assertEqual(again["status"], "executed")
            self.assertEqual(
                again["tracking"]["run"]["type"], "sensor_sequence"
            )

    def test_sequence_tracking_mlflow_params_and_run_type(self) -> None:
        class FakeActive:
            def __init__(self, run_id: str) -> None:
                self.info = SimpleNamespace(run_id=run_id)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class FakeMlflow:
            def __init__(self) -> None:
                self.calls: list[tuple] = []

            def set_tracking_uri(self, uri: str) -> None:
                self.calls.append(("uri", uri))

            def set_experiment(self, name: str) -> None:
                self.calls.append(("experiment", name))

            def start_run(self, **kwargs):
                self.calls.append(("start", kwargs))
                return FakeActive("seq-run-1")

            def log_params(self, params: dict) -> None:
                self.calls.append(("params", params))

            def log_metrics(self, metrics: dict) -> None:
                self.calls.append(("metrics", metrics))

            def set_tags(self, tags: dict) -> None:
                self.calls.append(("tags", tags))

            def log_artifact(self, path: str, artifact_path: str | None = None) -> None:
                self.calls.append(("artifact", path, artifact_path))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report_path = tmp_path / "reports" / "seq_demo.json"
            report = {
                "schema_version": 1,
                "name": "seq_demo",
                "task": "phase_sequence_classification",
                "provenance": {"ae_cache_manifest_sha256": "b" * 64},
                "config": {
                    "early_fraction": 0.2,
                    "late_fraction": 0.2,
                    "split_seed": 42,
                    "seed": 7,
                    "architecture": "gru",
                    "sequence_length": 8,
                    "stride": 8,
                    "hidden_size": 32,
                    "epochs": 30,
                    "batch_size": 32,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0001,
                    "feature_clip": 10.0,
                    "grad_clip": 1.0,
                    "early_stopping_patience": 5,
                    "device": "cpu",
                    "ratios": {"train": 0.67, "valid": 0.16, "test": 0.17},
                },
                "dataset": {
                    "runs_total": 120,
                    "runs_used": 113,
                    "runs_skipped": 7,
                    "sequences_selected": 6098,
                    "sequences_early": 2714,
                    "sequences_late": 3384,
                    "windows_in_sequences": 48784,
                    "features": 201,
                },
                "metrics": {
                    "train": {"accuracy": 0.95, "roc_auc": 0.99},
                    "valid": {"accuracy": 0.64, "roc_auc": 0.75},
                    "test": {"accuracy": 0.59, "roc_auc": 0.79},
                },
            }
            sd.atomic_write_json(report_path, report)
            params_path = _write_params(
                tmp_path / "params.yaml", _base_params_data()
            )
            fake = FakeMlflow()
            record = log_sensor_experiment(
                report_path,
                params_path=params_path,
                tracking_dir=tmp_path / "tracking",
                mlflow_tracking_uri="http://mlflow.invalid",
                mlflow_experiment="aerosense-sensors-test",
                mlflow_module=fake,
                now="2026-01-02T00:00:00Z",
            )
            self.assertEqual(record["run"]["type"], "sensor_sequence")
            self.assertEqual(record["mlflow"]["status"], "logged")
            metrics_call = next(call for call in fake.calls if call[0] == "metrics")
            self.assertEqual(metrics_call[1]["test_accuracy"], 0.59)
            params_call = next(call for call in fake.calls if call[0] == "params")
            self.assertEqual(params_call[1]["sequence_name"], "seq_demo")
            self.assertNotIn("baseline_name", params_call[1])
            self.assertEqual(params_call[1]["architecture"], "gru")
            self.assertEqual(params_call[1]["sequence_length"], 8)
            self.assertEqual(params_call[1]["feature_clip"], 10.0)
            self.assertEqual(params_call[1]["dataset_sequences_selected"], 6098)
            self.assertEqual(params_call[1]["split_seed"], 42)
            tags_call = next(call for call in fake.calls if call[0] == "tags")
            self.assertEqual(tags_call[1]["sensor_task"], "phase_sequence_classification")
            artifact_call = next(call for call in fake.calls if call[0] == "artifact")
            self.assertEqual(artifact_call[2], "sensor_report")

    def test_sequence_gru_cli_and_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            processed = tmp_path / "processed"
            _write_synthetic_cache(processed, cycle_count=20)
            params_data = _base_params_data()
            sensors = params_data["sensors"]
            sensors["processed_dir"] = str(processed)
            sensors["reports_dir"] = str(tmp_path / "reports")
            sensors["tracking_dir"] = str(tmp_path / "tracking")
            sensors["mlflow_tracking_uri"] = None
            sensors["sequence"].update(
                {
                    "name": "synthetic_gru",
                    "architecture": "gru",
                    "sequence_length": 4,
                    "stride": 4,
                    "hidden_size": 4,
                    "epochs": 1,
                    "batch_size": 4,
                    "learning_rate": 0.01,
                    "weight_decay": 0.0,
                    "feature_clip": 5.0,
                    "grad_clip": 1.0,
                    "early_stopping_patience": 2,
                    "seed": 11,
                    "device": "cpu",
                }
            )
            params_path = _write_params(tmp_path / "params.yaml", params_data)

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "sequence",
                    "plan",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("PLAN SEQUENCE TEMPORELLE AE", output)
            self.assertIn("Architecture     : gru", output)

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "sequence",
                    "run",
                    "--execute",
                    "--no-mlflow",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("SEQUENCE TEMPORELLE AE", output)
            self.assertIn("MLflow           : disabled", output)
            report_path = tmp_path / "reports" / "sequence" / "synthetic_gru.json"
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["model"]["architecture"], "gru")
            self.assertEqual(report["model"]["epochs_ran"], 1)
            self.assertEqual(report["dataset"]["sequences_selected"], 20)
            self.assertTrue(
                (tmp_path / "tracking" / "synthetic_gru.json").is_file()
            )

            code, output = _run_cli(
                [
                    "--params",
                    str(params_path),
                    "sensors",
                    "sequence",
                    "run",
                    "--execute",
                    "--no-mlflow",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("ERREUR", output)

            code, output = _run_cli(["labels", "--label", "capteurs"])
            self.assertEqual(code, 0)
            for command in ("sensors sequence plan", "sensors sequence run"):
                self.assertIn(command, output)


if __name__ == "__main__":
    unittest.main()
