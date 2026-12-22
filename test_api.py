"""Local contract checks. No network calls, private videos or model weights."""
import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import api


class ApiTests(unittest.TestCase):
    def test_route(self):
        spec = api.app.openapi()
        self.assertIn("post", spec["paths"]["/analyze"])
        self.assertEqual(set(spec["components"]["schemas"]["AnalyzeRequest"]["required"]),
                         {"analysis_id", "video_path"})

    def test_local_files_only(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(api, "CLIP_ROOT", Path(folder)):
            clip = Path(folder, "clip.mp4")
            clip.touch()
            self.assertEqual(api.local_clip(clip.name), clip.resolve())
            for bad in ("../clip.mp4", str(clip), "https://example.org/clip.mp4", "config.py", "missing.mp4"):
                with self.assertRaises(api.HTTPException):
                    api.local_clip(bad)

    def test_spectrum_png(self):
        image = cv2.imread(str(Path(__file__).parent / "docs" / "analysis-report.png"))
        self.assertIsNotNone(image)
        spectrum = api.get_frequency_spectrum(image)
        binary = base64.b64decode(api.image_to_base64(spectrum))
        recovered = cv2.imdecode(np.frombuffer(binary, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, recovered.shape)
        np.testing.assert_array_equal(recovered, spectrum)

    def test_visualization_removes_hooks(self):
        # Test only shape and lifecycle, never use these scores as predictions.
        class Fixture(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Module()
                self.net._conv_head = torch.nn.Conv2d(3, 2, 1)

            def forward(self, x):
                return self.net._conv_head(x).mean((2, 3))

        model = Fixture().to(api.DEVICE)
        tensor = torch.ones(3, 8, 8)
        canvas = np.zeros((8, 8, 3), dtype=np.uint8)
        for _ in range(2):
            view = api.get_layercam(model, tensor, canvas)
            self.assertEqual(view.shape, canvas.shape)
            self.assertFalse(model.net._conv_head._forward_hooks)
            self.assertFalse(model.net._conv_head._backward_hooks)


if __name__ == "__main__":
    unittest.main()
