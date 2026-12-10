
import tempfile
import unittest

from pathlib import Path

from src.monitoring.model_registry import (
    register_model,
    load_model_registry,
    calculate_model_hash
)


class FakeModel:
    pass


class TestModelRegistry(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.model_path = self.root / "model.joblib"
        self.registry_path = self.root / "model_registry.json"

        self.model_path.write_bytes(b"fake model artifact")

        self.bundle = {
            "model": FakeModel(),
            "scaler": object(),
            "features": ["V1", "V2", "Amount"],
            "threshold": 0.65
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_register_model(self):
        result = register_model(
            self.model_path,
            self.bundle,
            self.registry_path
        )

        self.assertEqual(result["algorithm"], "FakeModel")
        self.assertEqual(result["threshold"], 0.65)
        self.assertEqual(result["feature_count"], 3)
        self.assertTrue(result["version"].startswith("model-"))

    def test_duplicate_model_is_not_registered(self):
        first = register_model(
            self.model_path,
            self.bundle,
            self.registry_path
        )

        second = register_model(
            self.model_path,
            self.bundle,
            self.registry_path
        )

        registry = load_model_registry(self.registry_path)

        self.assertEqual(first["version"], second["version"])
        self.assertEqual(len(registry), 1)

    def test_different_artifact_gets_new_version(self):
        register_model(
            self.model_path,
            self.bundle,
            self.registry_path
        )

        self.model_path.write_bytes(b"updated model artifact")

        register_model(
            self.model_path,
            self.bundle,
            self.registry_path
        )

        registry = load_model_registry(self.registry_path)

        self.assertEqual(len(registry), 2)
        self.assertNotEqual(
            registry[0]["version"],
            registry[1]["version"]
        )

    def test_missing_model_raises_error(self):
        with self.assertRaises(FileNotFoundError):
            calculate_model_hash(self.root / "missing.joblib")

    def test_invalid_bundle_raises_error(self):
        with self.assertRaises(ValueError):
            register_model(
                self.model_path,
                {"model": FakeModel()},
                self.registry_path
            )

    def test_empty_registry(self):
        registry = load_model_registry(self.registry_path)

        self.assertEqual(registry, [])


if __name__ == "__main__":
    unittest.main()
