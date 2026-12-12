from pathlib import Path

import cv2
import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from morphmamba.inference.predict import predict_video


def test_dashboard_and_navigation():
    app = AppTest.from_file(Path(__file__).resolve().parents[2] / "app/streamlit_app.py", default_timeout=30).run()
    assert not app.exception
    assert any("Pavement cracks" in title.value for title in app.title)
    for page in ("Datasets", "Experiments", "Results", "Release"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception


def test_bounded_video_pipeline(tmp_path):
    class Fixture(torch.nn.Module):
        def forward(self, image, eta=1.0):
            return {"logits": torch.zeros_like(image[:, :1]), "morphology": image.new_zeros((1, 7, 8, 8))}

    source, destination = tmp_path / "source.mp4", tmp_path / "prediction.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter.fourcc(*"mp4v"), 10, (48, 32))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((32, 48, 3), i * 50, np.uint8))
    writer.release()
    result = predict_video(Fixture(), source, destination, sample_every=2, tile=32)
    assert result["processed_frames"] == 2
    capture = cv2.VideoCapture(str(destination))
    assert capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    capture.release()
    assert len(destination.with_suffix(".csv").read_text().splitlines()) == 3
