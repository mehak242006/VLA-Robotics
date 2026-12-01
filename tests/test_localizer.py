"""Synthetic geometry and rendered RGB-D localization regressions."""

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from examples.detection_evaluation import Reference, reference_render
from examples.localization_evaluation import score_objects, summarize_scores
from perception import CameraConfig, RGBDCamera
from perception.detector import Detection, HSVBlockDetector
from perception.geometry import CameraCalibration, CameraExtrinsics, CameraIntrinsics, RGBDFrame
from perception.localizer import LocalizerConfig, LocalizationResult, RGBDLocalizer
from perception.point_cloud import reconstruct_world, scene_point_cloud
from perception.visualization import annotate_localizations, save_point_cloud
from simulation import SimulationEnvironment


def fixture() -> tuple[RGBDFrame, Detection]:
    """Provide centered, overhead optical depth for a 50 mm supported top face."""
    intrinsics = CameraIntrinsics(80, 80, 400, 400, 39.5, 39.5)
    transform = np.diag((1.0, -1.0, -1.0, 1.0))
    transform[2, 3] = 1.5
    calibration = CameraCalibration(intrinsics, CameraExtrinsics(transform, transform), 0.1, 2.5)
    depth = np.full((80, 80), 0.90, dtype=np.float32)
    depth[28:52, 28:52] = 0.85
    rgb = np.zeros((80, 80, 3), dtype=np.uint8)
    rgb[28:52, 28:52] = (255, 0, 0)
    frame = RGBDFrame(rgb, np.zeros_like(depth), depth, calibration, 3, 0.2)
    detection = Detection("block", "red", (28, 28, 52, 52), (39.5, 39.5), np.ones((24, 24), dtype=bool), 576, 3)
    return frame, detection


def test_vectorized_back_projection_and_world_transform() -> None:
    frame, _ = fixture()
    pixels = np.array([[39.5, 39.5], [59.5, 29.5]])
    optical = np.array([0.85, 0.80])
    expected = np.array([[0, 0, 0.65], [0.04, 0.02, 0.70]])
    np.testing.assert_allclose(reconstruct_world(frame.calibration, pixels, optical), expected, atol=1e-12)
    for pixel, distance, point in zip(pixels, optical, expected):
        camera = frame.calibration.back_project(pixel, distance)
        np.testing.assert_allclose(frame.calibration.camera_to_world(camera), point)
    with pytest.raises(ValueError, match="Depth"):
        reconstruct_world(frame.calibration, pixels, np.array([np.inf, 0.85]))
    with pytest.raises(ValueError, match="Pixel"):
        reconstruct_world(frame.calibration, np.array([[80, 5]]), np.array([0.85]))


def test_scene_cloud_stride_and_invalid_depth() -> None:
    frame, _ = fixture()
    frame.depth_m[0, 0] = np.nan
    points = scene_point_cloud(frame, stride=20)
    assert points.shape == (15, 3)
    assert not np.any(~np.isfinite(points))
    assert np.max(points[:, 2]) == pytest.approx(0.65)
    with pytest.raises(ValueError, match="stride"):
        scene_point_cloud(frame, stride=0)


def test_geometry_only_center_and_dimensions_differ_from_surface_centroid() -> None:
    frame, detection = fixture()
    result, = RGBDLocalizer().localize(frame, (detection,))
    assert result.success and result.method == "top_surface_and_support"
    assert result.center_world_m == pytest.approx((0, 0, 0.625), abs=1e-6)
    assert result.surface_centroid_world_m == pytest.approx((0, 0, 0.65), abs=1e-6)
    assert result.dimensions_m == pytest.approx((0.05, 0.05, 0.05), abs=0.002)
    assert result.observed_extents_m[2] == 0
    assert result.bbox_world_m[0][2] == 0.60
    assert result.bbox_world_m[1][2] == pytest.approx(0.65)
    assert result.yaw_rad is None
    assert result.points_world_m.shape == (576, 3)


def test_mask_pixels_depth_invalidity_and_robust_outlier_rejection() -> None:
    frame, detection = fixture()
    mask = detection.mask.copy()
    mask[5, 5] = False
    detection = replace(detection, mask=mask, area=575)
    frame.depth_m[33, 33] = 0.25  # Inside the rectangle and outside the mask.
    frame.depth_m[38, 38] = np.nan
    frame.depth_m[39, 39] = np.inf
    frame.depth_m[40, 39] = 2.5
    frame.depth_m[41, 39] = -0.1
    frame.depth_m[40, 40] = 0.25
    frame.depth_m[41, 41] = 1.7
    result, = RGBDLocalizer().localize(frame, (detection,))
    assert result.success
    assert result.depth.mask_samples == 575 and result.depth.valid_samples == 571
    assert result.depth.used_samples == 569
    assert result.depth.valid_fraction == pytest.approx(571 / 575)
    np.testing.assert_allclose(result.points_world_m[:, 2], 0.65, atol=1e-6)


def test_frame_and_mask_validation_and_missing_depth() -> None:
    frame, detection = fixture()
    frame.depth_m[28:52, 28:52] = np.nan
    cases = (replace(detection, frame_id=4), replace(detection, bbox=(28, 28, 52)), detection)
    mismatch, invalid, missing = RGBDLocalizer().localize(frame, cases)
    assert mismatch.failure_reason == "frame_mismatch"
    assert invalid.failure_reason == "invalid_detection"
    assert missing.failure_reason == "insufficient_depth"
    assert missing.depth.valid_samples == 0
    assert all(result.center_world_m is None and not result.success for result in (mismatch, invalid, missing))


def test_partial_top_and_truncated_image_are_reported() -> None:
    frame, detection = fixture()
    partial = replace(detection, bbox=(28, 28, 40, 52), mask=detection.mask[:, :12], area=288)
    border = replace(detection, bbox=(0, 28, 24, 52))
    truncated, clipped = RGBDLocalizer().localize(frame, (partial, border))
    assert not truncated.success and truncated.failure_reason == "incomplete_top_footprint"
    assert not clipped.success and clipped.failure_reason == "truncated_detection"


def test_opt_in_size_prior_and_point_sampling() -> None:
    frame, detection = fixture()
    config = replace(LocalizerConfig.from_toml(), size_prior_m=0.05, point_stride=3)
    result, = RGBDLocalizer(config).localize(frame, (detection,))
    assert result.success and result.method == "top_surface_with_size_prior"
    assert result.dimensions_m == (0.05, 0.05, 0.05)
    assert result.points_world_m.shape == (192, 3)
    wrong, = RGBDLocalizer(replace(config, size_prior_m=0.09)).localize(frame, (detection,))
    assert wrong.failure_reason == "size_prior_mismatch"


def test_multiple_same_color_detections_keep_separate_clouds() -> None:
    frame, detection = fixture()
    frame.depth_m[28:52, 55:79] = 0.85
    other = replace(detection, bbox=(55, 28, 79, 52), centroid=(66.5, 39.5), frame_id=None)
    first, second = RGBDLocalizer().localize(frame, (detection, other))
    assert first.success and second.success
    assert second.center_world_m[0] - first.center_world_m[0] == pytest.approx(27 * 0.85 / 400)


def test_visualization_does_not_modify_frame_and_exports_ply(tmp_path: Path) -> None:
    frame, detection = fixture()
    saved = frame.rgb.copy()
    result, = RGBDLocalizer().localize(frame, (detection,))
    overlay = annotate_localizations(frame, (result,))
    assert not np.array_equal(overlay, saved)
    np.testing.assert_array_equal(frame.rgb, saved)
    path = tmp_path / "cloud.ply"
    save_point_cloud(path, result.points_world_m)
    head, points = path.read_text().split("end_header\n")
    assert "element vertex 576" in head and len(points.splitlines()) == 576


def test_localizer_import_is_simulator_independent() -> None:
    script = '''
import sys
class NoSimulator:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"pybullet", "simulation"}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoSimulator())
from perception import RGBDFrame
from perception.localizer import RGBDLocalizer
assert RGBDFrame is not None and RGBDLocalizer().config.size_prior_m is None
'''
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(("width", "height"), [(320, 240), (640, 480)])
def test_real_rgbd_frame_localizes_after_simulation_closes(width: int, height: int) -> None:
    with SimulationEnvironment(seed=42) as scene:
        scene.step(180)
        config = replace(CameraConfig(**scene.config["rgbd_camera"]), width=width, height=height)
        with RGBDCamera(scene, config) as camera:
            frame = camera.capture()
            refs, omitted = reference_render(scene, camera)
    detections = HSVBlockDetector().detect(frame.rgb, frame_id=frame.frame_id)
    results = RGBDLocalizer().localize(frame, detections)
    assert not omitted and len(results) == len(refs) == 4
    assert all(result.success and result.depth.valid_fraction == 1 for result in results)
    for result in results:
        # A rendered top span can miss one center sample at each boundary.
        span_tolerance = 2 * result.depth.median_m / frame.calibration.intrinsics.fx
        assert result.dimensions_m[:2] == pytest.approx((0.05, 0.05), abs=span_tolerance)
        assert result.dimensions_m[2] == pytest.approx(0.05, abs=0.0001)


def test_localization_metrics_include_failed_and_missed_objects() -> None:
    _, first = fixture()
    second = replace(first, color="blue")
    references = tuple(Reference(color, first.bbox, first.centroid, first.area) for color in ("red", "blue", "green"))
    results = (
        LocalizationResult(
            first, 3, "test", success=True,
            center_world_m=(0.003, 0.004, 0), dimensions_m=(0.049, 0.048, 0.05),
        ),
        LocalizationResult(second, 3, "test", failure_reason="insufficient_depth"),
    )
    scores, unmatched = score_objects(
        (first, second), results, references, {"red": ((0, 0, 0), (0.05, 0.05, 0.05))},
    )
    assert not unmatched
    metrics = summarize_scores(scores)
    assert metrics["localized"] == metrics["missed_detections"] == metrics["localization_failures"] == 1
    assert metrics["success_rate"] == pytest.approx(1 / 3)
    assert metrics["coverage_within_mm"]["5"] == pytest.approx(1 / 3)
    assert metrics["matched_errors"]["center_rmse_m"] == pytest.approx(math.hypot(0.003, 0.004))
    assert metrics["matched_errors"]["dimension_mae_xyz_m"] == pytest.approx((0.001, 0.002, 0))
    assert metrics["failure_reasons"] == {"insufficient_depth": 1}
