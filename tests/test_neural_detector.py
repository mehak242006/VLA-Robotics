"""Offline adapter tests and opt-in real pretrained inference tests."""

import os
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.neural_evaluation import Reference, score, summarize
from perception.detector import HSVBlockDetector, ObjectDetector
from perception.neural_detector import (
    NeuralConfig, NeuralDetector, NeuralDetectorError, NeuralRegionAdapter,
    predictions_to_detections, select_device,
)

from test_localizer import fixture


@pytest.fixture
def config() -> NeuralConfig:
    return NeuralConfig.load()


@pytest.mark.parametrize(("settings", "message"), [
    ({"device": "metal"}, "Device"), ({"image_size": 305}, "multiple"),
    ({"prompts": ("cube", " CUBE ")}, "unique"), ({"confidence": float("nan")}, "confidence"),
    ({"nms_iou": 0}, "nms_iou"),
])
def test_config_validation(config: NeuralConfig, settings: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(config, **settings)


def test_device_selection() -> None:
    assert select_device("cpu", True) == select_device("auto", False) == "cpu"
    assert select_device("auto", True) == select_device("cuda", True) == "cuda:0"
    with pytest.raises(NeuralDetectorError, match="unavailable"):
        select_device("cuda", False)


def test_missing_weights_fail_without_fallback(config: NeuralConfig, tmp_path: Path) -> None:
    with pytest.raises(NeuralDetectorError, match="weights missing"):
        NeuralDetector(replace(config, weights=str(tmp_path / "absent.pt")))


def test_prediction_conversion_confidence_and_multiple_objects(config: NeuralConfig) -> None:
    config = replace(config, prompts=("cube", "sphere"), confidence=0.3)
    predictions = predictions_to_detections(
        np.array([[-1.2, 2.3, 10.1, 18.6], [15, 15, 20, 20], [4, 4, 8, 8],
                  [3, 3, 3, 9], [np.nan, 2, 6, 9], [4, 4, 8, 8]]),
        np.array([0.9, 0.8, 0.29, 0.9, 0.9, 0.9]),
        np.array([0, 0, 0, 0, 0, 2]), config, (18, 20), 7,
    )
    assert [p.object_class for p in predictions] == ["cube", "cube"]
    assert predictions[0].bbox == (0, 2, 11, 18) and predictions[0].centroid == (5, 9.5)
    assert predictions[0].frame_id == 7 and predictions[0].mask is None
    assert predictions[0].color == "unknown" and predictions[0].confidence == 0.9


def test_rgb_preprocessing_and_common_interface_with_mock_backend(config: NeuralConfig) -> None:
    detector = NeuralDetector.__new__(NeuralDetector)
    detector.config, detector.device = config, "cpu"
    detector._torch = SimpleNamespace(inference_mode=nullcontext)

    def predict(image, **kwargs):
        assert image[0, 0].tolist() == [25, 90, 216]
        assert image.flags.c_contiguous
        assert kwargs["agnostic_nms"] and kwargs["iou"] == config.nms_iou
        return [SimpleNamespace(boxes=None)]

    detector.model = SimpleNamespace(predict=predict)
    common: ObjectDetector = detector
    assert common.detect(np.array([[[216, 90, 25]]], dtype=np.uint8)) == ()
    common = HSVBlockDetector()
    assert common.detect(np.zeros((40, 40, 3), dtype=np.uint8)) == ()


def test_hybrid_refinement_color_and_geometry(config: NeuralConfig) -> None:
    frame, _ = fixture()
    cube, sphere = predictions_to_detections(
        np.array([[23, 23, 57, 57], [23, 23, 57, 57]]), np.array([0.8, 0.7]),
        np.array([0, 4]), config, frame.rgb.shape[:2], frame.frame_id,
    )
    cube_result, sphere_result = NeuralRegionAdapter(config).refine(frame, (cube, sphere))
    assert cube_result.detection.mask_source == "heuristic_depth_foreground"
    assert cube_result.detection.bbox == (28, 28, 52, 52)
    assert cube_result.detection.mask.shape == (24, 24)
    assert cube_result.detection.area == 576
    assert cube_result.detection.color == "red" and cube_result.detection.color_fraction == 1
    assert cube_result.detection.confidence == cube.confidence
    assert cube_result.localization.success
    assert sphere_result.failure == "unsupported_geometry" and sphere_result.localization is None
    assert sphere_result.surface_centroid_m[2] == pytest.approx(0.65)
    frame.rgb[:] = 128
    unknown, = NeuralRegionAdapter(config).refine(frame, (cube,))
    assert unknown.detection.color == "unknown"
    frame.depth_m[:] = np.nan
    missing, = NeuralRegionAdapter(config).refine(frame, (cube,))
    assert missing.failure == "insufficient_foreground" and missing.detection.mask is None
    wrong, = NeuralRegionAdapter(config).refine(frame, (replace(cube, frame_id=90),))
    assert wrong.failure == "frame_mismatch"


def test_class_agnostic_matching_scores_semantics_separately(config: NeuralConfig) -> None:
    predictions = predictions_to_detections(
        np.array([[0, 0, 10, 10], [20, 20, 30, 30]]), np.array([0.9, 0.9]),
        np.array([0, 0]), config, (40, 40),
    )
    refs = [Reference("sphere", "red", (0, 0, 10, 10), (0, 0, 0)),
            Reference("cube", "blue", (10, 10, 20, 20), (0, 0, 0))]
    result = score(predictions, refs, "neural", ())
    summary = summarize([{**result, "inference_ms": 4, "end_to_end_ms": 5}])
    assert (summary["tp"], summary["fp"], summary["fn"], summary["f1"]) == (1, 1, 1, 0.5)
    assert summary["semantic_accuracy_on_matches"] == 0 and summary["color_accuracy_on_matches"] is None


def test_neural_module_has_no_simulator_dependency() -> None:
    subprocess.run([sys.executable, "-c", """
import sys
class NoSimulator:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'pybullet', 'simulation'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoSimulator())
from perception.neural_detector import NeuralConfig, NeuralDetector
assert NeuralConfig.load().prompts
"""], check=True)


@pytest.mark.skipif(os.environ.get("VLA_REAL_NEURAL_TEST") != "1", reason="Optional local model weights")
def test_real_pretrained_cpu_inference(config: NeuralConfig) -> None:
    from examples.neural_scenes import build_scene
    from perception import RGBDCamera
    from simulation import SimulationEnvironment

    with SimulationEnvironment(seed=42) as scene:
        build_scene(scene, "novel_colors", 42)
        scene.step(180)
        with RGBDCamera(scene) as camera:
            frame = camera.capture()
    detector = NeuralDetector(replace(config, device="cpu"))
    predictions = detector.detect(frame.rgb, frame_id=frame.frame_id)
    assert predictions and all(result.confidence is not None and result.mask is None for result in predictions)
    assert all(result.frame_id == frame.frame_id for result in predictions)
    assert isinstance(NeuralRegionAdapter(config).refine(frame, predictions), tuple)
