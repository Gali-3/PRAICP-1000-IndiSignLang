"""Automated tests for the ISL recognition pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import MODEL_DIR
from src.preprocessing.prepare_dataset import load_and_resize_image
from src.features.hog_extractor import extract_hog_features


class TestISLPipeline(unittest.TestCase):

    def test_image_preprocessing(self):
        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder) / "sample.png"

            pixels = np.zeros((120, 100, 3), dtype=np.uint8)
            pixels[20:100, 20:80] = 255
            Image.fromarray(pixels).save(image_path)

            processed = load_and_resize_image(image_path)

            self.assertEqual(processed.shape, (64, 64))
            self.assertEqual(processed.dtype, np.uint8)
            self.assertTrue(np.isfinite(processed).all())

    def test_hog_feature_shape(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        image[16:48, 16:48] = 255

        features = extract_hog_features(image)

        self.assertEqual(features.shape, (1, 1764))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())

    def test_hog_rejects_invalid_dimensions(self):
        invalid_image = np.zeros((32, 32, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            extract_hog_features(invalid_image)

    def test_class_mapping(self):
        mapping_file = Path("artifacts/class_names.json")

        self.assertTrue(mapping_file.is_file())

        with mapping_file.open("r", encoding="utf-8") as file:
            mapping = json.load(file)

        self.assertEqual(len(mapping), 24)
        self.assertEqual(sorted(mapping.values()), list(range(24)))

    def test_saved_model_dimensions(self):
        model_file = MODEL_DIR / "isl_logistic_regression.npz"

        self.assertTrue(model_file.is_file())

        with np.load(model_file) as model:
            weights = model["weights"]
            bias = model["bias"]
            feature_mean = model["feature_mean"]
            feature_std = model["feature_std"]

        self.assertEqual(weights.shape[0], 1764)
        self.assertEqual(weights.shape[1], 24)
        self.assertEqual(bias.shape, (24,))
        self.assertEqual(feature_mean.shape, (1764,))
        self.assertEqual(feature_std.shape, (1764,))
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.isfinite(bias).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
