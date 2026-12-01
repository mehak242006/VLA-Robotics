"""Unit and camera integration tests for RGB-only block detection."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from examples.detection_demo import export_detection
from examples.detection_evaluation import Reference, box_iou, detection_metrics, match_detections, reference_render
from perception import CameraConfig, RGBDCamera
from perception.detector import Detection, DetectorConfig, HSVBlockDetector
from perception.visualization import annotate, detection_masks, save_png
from simulation import SimulationEnvironment


@pytest.fixture
def detector() -> HSVBlockDetector:
    return HSVBlockDetector()


@pytest.mark.parametrize(("rgb", "expected"), [
    ((255, 0, 0), "red"), ((0, 0, 255), "blue"),
    ((0, 255, 0), "green"), ((255, 255, 0), "yellow"),
])
def test_rgb_conversion_and_component_geometry(detector: HSVBlockDetector, rgb: tuple, expected: str) -> None:
    image = np.full((120, 160, 3), 128, dtype=np.uint8)
    image[21:35, 17:29] = rgb
    detection, = detector.detect(image, frame_id=9)
    assert detection.object_class == "block"
    assert detection.color == expected
    assert detection.bbox == (17, 21, 29, 35)
    assert detection.centroid == (22.5, 27.5)
    assert detection.area == 168 and detection.mask.shape == (14, 12)
    assert detection.mask.dtype == np.bool_ and detection.mask.all()
    assert not detection.mask.flags.writeable
    assert detection.frame_id == 9


def test_red_hue_wrap_and_multiple_same_color(detector: HSVBlockDetector) -> None:
    hsv = np.zeros((100, 200, 3), dtype=np.uint8)
    hsv[12:25, 20:35] = (2, 205, 165)
    hsv[51:64, 110:125] = (178, 215, 185)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    detections = detector.detect(image)
    assert [(item.color, item.bbox) for item in detections] == [
        ("red", (20, 12, 35, 25)), ("red", (110, 51, 125, 64)),
    ]


def test_noise_shape_filtering_and_partial_visibility(detector: HSVBlockDetector) -> None:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[8, 8] = (255, 0, 0)
    image[20:23, 45:47] = (255, 0, 0)
    image[15:50, 70:73] = (255, 0, 0)
    image[60:76, :7] = (0, 0, 210)
    detection, = detector.detect(image)
    assert detection.color == "blue"
    assert detection.bbox == (0, 60, 7, 76)
    assert detection.centroid == (3, 67.5)


def test_empty_and_uncolored_frames_return_no_detections(detector: HSVBlockDetector) -> None:
    assert detector.detect(np.empty((0, 100, 3), dtype=np.uint8)) == ()
    assert detector.detect(np.full((80, 100, 3), 200, dtype=np.uint8)) == ()


@pytest.mark.parametrize("image", [
    np.zeros((12, 12), dtype=np.uint8), np.zeros((12, 12, 4), dtype=np.uint8),
    np.zeros((12, 12, 3), dtype=np.float32), [[[255, 0, 0]]],
])
def test_invalid_images_are_rejected(detector: HSVBlockDetector, image: object) -> None:
    with pytest.raises(ValueError, match="RGB"):
        detector.detect(image)


@pytest.mark.parametrize(("width", "height", "scale"), [(320, 240, 1), (640, 480, 2)])
def test_area_filter_scales_with_resolution(
    detector: HSVBlockDetector, width: int, height: int, scale: int,
) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[20:20+8*scale, 20:20+8*scale] = (0, 135, 0)
    image[45:45+3*scale, 45:45+3*scale] = (0, 0, 140)
    assert {result.color for result in detector.detect(image)} == {"green", "blue"}
    image[45:45+3*scale, 45:45+3*scale] = 0
    image[45:45+3*scale, 45:45+2*scale] = (0, 0, 140)
    assert {result.color for result in detector.detect(image)} == {"green"}


def test_annotations_masks_and_rgb_png(detector: HSVBlockDetector, tmp_path: Path) -> None:
    image = np.full((95, 160, 3), 15, dtype=np.uint8)
    image[22:42, 40:55] = (230, 0, 0)
    original = image.copy()
    detection, = detector.detect(image)
    annotated = annotate(image, (detection,))
    assert not np.array_equal(annotated, image)
    np.testing.assert_array_equal(image, original)
    masks = detection_masks(image.shape[:2], (detection,))
    assert np.count_nonzero(masks["red"]) == detection.area
    assert not masks["blue"].any()
    assert export_detection(detection)["mask"]["runs"] == [[0, detection.area]]
    output = tmp_path / "rgb.png"
    save_png(output, image)
    with Image.open(output) as saved:
        np.testing.assert_array_equal(np.asarray(saved), original)


def test_invalid_detector_configuration() -> None:
    config = DetectorConfig.from_toml()
    with pytest.raises(ValueError, match="odd"):
        replace(config, kernel_size=2)
    with pytest.raises(ValueError, match="ordered"):
        replace(config, hsv={**config.hsv, "red": (((180, 0, 0), (180, 255, 255)),)})


def test_image_only_import_and_execution_without_simulator() -> None:
    script = '''
import sys
class BlockSimulator:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"pybullet", "simulation"}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockSimulator())
import numpy as np
from perception.detector import HSVBlockDetector
rgb = np.zeros((100, 100, 3), dtype=np.uint8)
rgb[20:30, 25:35] = (255, 0, 0)
assert [d.color for d in HSVBlockDetector().detect(rgb)] == ["red"]
'''
    subprocess.run([sys.executable, "-c", script], check=True)


def test_detection_on_real_camera_rgb(detector: HSVBlockDetector) -> None:
    with SimulationEnvironment(seed=42) as scene:
        scene.step(180)
        settings = replace(CameraConfig(**scene.config["rgbd_camera"]), width=320, height=240)
        with RGBDCamera(scene, settings) as camera:
            frame = camera.capture()
            references, excluded = reference_render(scene, camera)
    detections = detector.detect(frame.rgb, frame_id=frame.frame_id)
    assert {d.color for d in detections} == {"red", "blue", "green", "yellow"}
    assert all(result.frame_id == frame.frame_id for result in detections)
    assert not excluded
    matches = match_detections(detections, references)
    assert len(matches) == 4 and min(match.iou for match in matches) >= 0.85


def test_iou_matching_and_metric_correctness() -> None:
    mask = np.ones((10, 10), dtype=np.bool_)
    detections = (
        Detection("block", "red", (0, 0, 10, 10), (4, 3), mask, 100),
        Detection("block", "red", (1, 0, 11, 10), (5, 4), mask, 100),
        Detection("block", "blue", (20, 0, 30, 10), (25, 5), mask, 100),
    )
    references = (
        Reference("red", (0, 0, 10, 10), (4, 4), 100),
        Reference("green", (20, 0, 30, 10), (25, 5), 100),
    )
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert box_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0
    matches = match_detections(detections, references)
    pair, = matches
    assert (pair.detection, pair.reference, pair.iou, pair.centroid_error_px) == (0, 0, 1, 1)
    assert not match_detections(detections[1:2], references, minimum_iou=0.9)
    metrics = detection_metrics(3, 2, matches)
    assert (metrics.tp, metrics.fp, metrics.fn) == (1, 2, 1)
    assert (metrics.precision, metrics.recall, metrics.f1) == pytest.approx((1 / 3, 0.5, 0.4))
    assert metrics.mean_iou == metrics.mean_centroid_error_px == 1
    assert detection_metrics(0, 0, ()).mean_iou is None
