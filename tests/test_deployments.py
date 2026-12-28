"""Tests des déploiements Prefect des flux vision."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import main as cli
from ml.prefect import deployments


def _run_cli(arguments: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(arguments)
    return code, buffer.getvalue()


class FakeFlow:
    def __init__(self, entry: str, calls: list[dict]) -> None:
        self.entry = entry
        self.calls = calls

    def deploy(self, **kwargs: object) -> str:
        self.calls.append({"entry": self.entry, **kwargs})
        return f"id-{kwargs['name']}"


class FakeLoader:
    def __init__(self) -> None:
        self.loaded: list[dict] = []
        self.calls: list[dict] = []

    def __call__(self, *, source: str, entrypoint: str) -> FakeFlow:
        self.loaded.append({"source": source, "entrypoint": entrypoint})
        return FakeFlow(entrypoint, self.calls)


class DeploymentSpecTests(unittest.TestCase):
    def test_specs_are_valid_for_repo_root(self) -> None:
        specs = deployments.deployment_specs(deployments.DEFAULT_REPO_ROOT)
        names = [item["name"] for item in specs]
        self.assertEqual(
            names, ["vision-training-plan", "vision-preprocessing-audit"]
        )
        training = specs[0]
        self.assertEqual(training["parameters"], {"execute": False})
        self.assertEqual(
            training["entrypoint"],
            "ml/prefect/flows/vision_training_flow.py:vision_training_flow",
        )
        preprocessing = specs[1]
        self.assertEqual(
            preprocessing["parameters"],
            {"skip_build": True, "build_dry_run": False},
        )
        self.assertIn(
            "vision_preprocessing_flow",
            preprocessing["entrypoint"],
        )
        self.assertEqual(
            preprocessing["repo_root"],
            str(deployments.DEFAULT_REPO_ROOT.resolve()),
        )

    def test_specs_fail_when_flow_file_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(deployments.DeploymentError) as ctx:
                deployments.deployment_specs(Path(tmp))
            self.assertIn("introuvable", str(ctx.exception))

    def test_resolve_root_prefers_argument_then_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            explicit = Path(tmp)
            with self.assertRaises(deployments.DeploymentError):
                deployments.deployment_specs(explicit)
            (explicit / "ml" / "prefect" / "flows").mkdir(parents=True)
            for spec in deployments.DEPLOYMENT_SPECS:
                flow_file = str(spec["entrypoint"]).split(":")[0]
                (explicit / flow_file).write_text("", encoding="utf-8")
            specs = deployments.deployment_specs(explicit)
            self.assertEqual(specs[0]["repo_root"], str(explicit.resolve()))
            with mock.patch.dict(
                deployments.os.environ, {"AEROSENSE_ROOT": str(explicit)}
            ):
                from_env = deployments.deployment_specs()
                self.assertEqual(
                    from_env[0]["repo_root"], str(explicit.resolve())
                )
                explicit_wins = deployments.deployment_specs(
                    deployments.DEFAULT_REPO_ROOT
                )
                self.assertEqual(
                    explicit_wins[0]["repo_root"],
                    str(deployments.DEFAULT_REPO_ROOT.resolve()),
                )


class DeploymentRegistrationTests(unittest.TestCase):
    def test_register_deployments_uses_loader_and_parameters(self) -> None:
        loader = FakeLoader()
        root = deployments.DEFAULT_REPO_ROOT
        results = deployments.register_deployments(
            repo_root=root,
            work_pool_name="custom-pool",
            flow_loader=loader,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(len(loader.loaded), 2)
        self.assertEqual(
            loader.loaded[0],
            {
                "source": str(root.resolve()),
                "entrypoint": (
                    "ml/prefect/flows/vision_training_flow.py:"
                    "vision_training_flow"
                ),
            },
        )
        first = loader.calls[0]
        self.assertEqual(first["name"], "vision-training-plan")
        self.assertEqual(first["work_pool_name"], "custom-pool")
        self.assertEqual(first["parameters"], {"execute": False})
        self.assertFalse(first["build"])
        self.assertFalse(first["push"])
        self.assertIsNone(first["image"])
        self.assertFalse(first["print_next_steps"])
        self.assertTrue(first["ignore_warnings"])
        self.assertIn("aerosense", first["tags"])
        second = loader.calls[1]
        self.assertEqual(second["name"], "vision-preprocessing-audit")
        self.assertEqual(
            second["parameters"], {"skip_build": True, "build_dry_run": False}
        )
        self.assertEqual(results[0]["deployment_id"], "id-vision-training-plan")
        self.assertEqual(results[1]["flow_name"], "aerosense-vision-preprocessing")
        self.assertEqual(results[0]["repo_root"], str(root.resolve()))

    def test_register_deployments_validation_and_errors(self) -> None:
        with self.assertRaisesRegex(deployments.DeploymentError, "work pool"):
            deployments.register_deployments(work_pool_name="  ")

        def failing_loader(**_: object) -> object:
            raise RuntimeError("serveur injoignable")

        with self.assertRaises(deployments.DeploymentError) as ctx:
            deployments.register_deployments(flow_loader=failing_loader)
        self.assertIn("serveur injoignable", str(ctx.exception))

        class NoDeploy:
            pass

        with self.assertRaisesRegex(deployments.DeploymentError, "deploy"):
            deployments.register_deployments(
                flow_loader=lambda **_: NoDeploy()
            )

        class FailingDeploy:
            def deploy(self, **_: object) -> None:
                raise RuntimeError("409 conflit")

        with self.assertRaises(deployments.DeploymentError) as ctx:
            deployments.register_deployments(
                flow_loader=lambda **_: FailingDeploy()
            )
        self.assertIn("409 conflit", str(ctx.exception))

        with self.assertRaisesRegex(
            deployments.DeploymentError, "incomplète"
        ):
            deployments.register_deployments(
                flow_loader=FakeLoader(),
                specs=[{"name": "x"}],
            )

    def test_format_helpers(self) -> None:
        specs = deployments.deployment_specs(deployments.DEFAULT_REPO_ROOT)
        text = deployments.format_deployment_specs(
            specs, work_pool_name="pool-test", dry_run=True
        )
        self.assertIn("DÉPLOIEMENTS PREFECT", text)
        self.assertIn("simulation (--dry-run)", text)
        self.assertIn("vision-training-plan", text)
        self.assertIn("execute=False", text)
        self.assertIn("skip_build=True", text)
        self.assertIn("pool-test", text)
        self.assertIn("Aucun déploiement configuré", deployments.format_deployment_specs([]))
        results = deployments.register_deployments(
            flow_loader=FakeLoader(), work_pool_name="pool-test"
        )
        rendered = deployments.format_deployment_results(results)
        self.assertIn("aerosense-vision-training/vision-training-plan", rendered)
        self.assertIn("id-vision-training-plan", rendered)
        self.assertIn("pool-test", rendered)


class DeploymentCliTests(unittest.TestCase):
    def test_cli_dry_run_and_missing_root(self) -> None:
        code, output = _run_cli(["deployments", "register", "--dry-run"])
        self.assertEqual(code, 0, output)
        self.assertIn("Mode      : simulation (--dry-run)", output)
        self.assertIn("vision-training-plan", output)
        self.assertIn("vision-preprocessing-audit", output)
        self.assertIn("default-agent-pool", output)

        with tempfile.TemporaryDirectory() as tmp:
            code, output = _run_cli(
                [
                    "deployments",
                    "register",
                    "--dry-run",
                    "--repo-root",
                    tmp,
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("ERREUR", output)
            self.assertIn("introuvable", output)

    def test_cli_register_calls_prefect_module(self) -> None:
        fake_result = [
            {
                "name": "vision-training-plan",
                "flow_name": "aerosense-vision-training",
                "entrypoint": (
                    "ml/prefect/flows/vision_training_flow.py:"
                    "vision_training_flow"
                ),
                "work_pool_name": "pool-cli",
                "repo_root": "C:/repo",
                "parameters": {"execute": False},
                "tags": ["aerosense"],
                "deployment_id": "id-1",
            }
        ]
        with mock.patch.object(
            deployments, "register_deployments", return_value=fake_result
        ) as register:
            code, output = _run_cli(
                ["deployments", "register", "--work-pool", "pool-cli"]
            )
        self.assertEqual(code, 0, output)
        register.assert_called_once()
        self.assertEqual(register.call_args.kwargs["work_pool_name"], "pool-cli")
        self.assertIn("DÉPLOIEMENTS PREFECT ENREGISTRÉS", output)
        self.assertIn("id-1", output)

    def test_cli_register_reports_deployment_error(self) -> None:
        with mock.patch.object(
            deployments,
            "register_deployments",
            side_effect=deployments.DeploymentError("serveur injoignable"),
        ):
            code, output = _run_cli(["deployments", "register"])
        self.assertEqual(code, 2)
        self.assertIn("ERREUR : serveur injoignable", output)


if __name__ == "__main__":
    unittest.main()
