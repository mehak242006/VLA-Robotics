"""Verify synchronized RGB-D frames and geometry on the CPU renderer."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pybullet as bullet
import pytest

from examples.camera_demo import verify_calibration
from perception import CameraConfig, RGBDCamera
from perception.camera import depth_buffer_to_meters
from simulation import SimulationEnvironment
from simulation.environment import DEFAULT_CONFIG


def test_capture_shape_types_and_same_render(monkeypatch: pytest.MonkeyPatch) -> None:
    render = bullet.getCameraImage
    returned = []

    def recording_render(*args, **kwargs):
        result = render(*args, **kwargs)
        returned.append(result)
        return result

    monkeypatch.setattr(bullet, "getCameraImage", recording_render)
    with SimulationEnvironment(seed=42) as scene:
        scene.step(180)
        settings = CameraConfig(**(scene.config["rgbd_camera"] | {"width": 321, "height": 241}))
        with RGBDCamera(scene, settings) as camera:
            frame = camera.capture()
            assert len(returned) == 1
            width, height, rgba, raw, _ = returned[0]
            assert (frame.width, frame.height) == (width, height) == (321, 241)
            assert frame.rgb.shape == (height, width, 3)
            assert frame.rgb.dtype == np.uint8 and frame.rgb.flags.c_contiguous
            assert frame.depth_buffer.shape == frame.depth_m.shape == (height, width)
            assert frame.depth_buffer.dtype == frame.depth_m.dtype == np.float32
            np.testing.assert_array_equal(frame.rgb, np.asarray(rgba).reshape(height, width, 4)[..., :3])
            np.testing.assert_array_equal(frame.depth_buffer, np.asarray(raw, dtype=np.float32).reshape(height, width))
            valid = frame.depth_m[np.isfinite(frame.depth_m)]
            assert valid.size > 0
            assert valid.min() >= settings.near and valid.max() < settings.far
            assert scene.simulation_time == frame.simulation_time == pytest.approx(0.75)


def test_metric_depth_conversion_and_clipping() -> None:
    near, far = 0.1, 2.5
    far_pixel = np.nextafter(np.float32(1), np.float32(0))
    raw = [0, 0.5, far_pixel, 1, -0.01, 1.01, np.nan, np.inf, -np.inf]
    metric = depth_buffer_to_meters(raw, near, far)
    assert metric.dtype == np.float32
    assert metric[0] == pytest.approx(near)
    assert metric[1] == pytest.approx(near * far / (far - (far - near) * 0.5))
    assert metric[2] == pytest.approx(far, abs=5e-6)
    assert metric[2] < far
    assert np.isnan(metric[3:]).all()
    with pytest.raises(ValueError, match="Clipping"):
        depth_buffer_to_meters([0], 1.0, 0.1)


def test_renderer_background_is_invalid_depth() -> None:
    with SimulationEnvironment() as scene:
        config = CameraConfig(**(scene.config["rgbd_camera"] | {"width": 120, "height": 90, "far": 0.25}))
        with RGBDCamera(scene, config) as camera:
            frame = camera.capture()
            assert np.all(frame.depth_buffer == 1)
            assert np.isnan(frame.depth_m).all()


def test_intrinsics_and_extrinsics() -> None:
    with SimulationEnvironment() as scene, RGBDCamera(scene) as camera:
        calibration = camera.calibration
        config = camera.config
        intrinsics = calibration.intrinsics
        f = config.height / (2 * math.tan(math.radians(config.vertical_fov) / 2))
        np.testing.assert_allclose(
            intrinsics.matrix, [[f, 0, config.width / 2], [0, f, config.height / 2 - 1], [0, 0, 1]],
            atol=3e-5, rtol=0,
        )
        extrinsics = calibration.extrinsics
        np.testing.assert_allclose(extrinsics.camera_to_world @ extrinsics.world_to_camera, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(extrinsics.rotation @ extrinsics.rotation.T, np.eye(3), atol=2e-7)
        assert np.linalg.det(extrinsics.rotation) == pytest.approx(1)
        np.testing.assert_allclose(calibration.world_to_camera(config.position), 0, atol=1e-7)
        np.testing.assert_allclose(calibration.camera_to_world((0, 0, 0)), config.position, atol=1e-7)
        np.testing.assert_allclose(calibration.project_world(config.target), (intrinsics.cx, intrinsics.cy), atol=2e-5)


def test_world_pixel_round_trip_and_validation() -> None:
    with SimulationEnvironment() as scene, RGBDCamera(scene) as camera:
        calibration = camera.calibration
        for point in ((0.15, 0.0, 0.6), (0.42, -0.30, 0.6), (0.42, 0.30, 0.6)):
            pixel = calibration.project_world(point)
            depth = calibration.world_to_camera(point)[2]
            reconstructed = calibration.camera_to_world(calibration.back_project(pixel, depth))
            np.testing.assert_allclose(reconstructed, point, atol=1e-12, rtol=0)
        for point in ((0, 0, np.inf), (0, 0)):
            with pytest.raises(ValueError, match="World point"):
                calibration.project_world(point)
        with pytest.raises(ValueError, match="clipping range"):
            calibration.project_world(calibration.camera_to_world((0, 0, -1)))
        for pixel in ((-1, 10), (640, 20), (2, 480), (np.nan, 10)):
            with pytest.raises(ValueError, match="Pixel"):
                calibration.back_project(pixel, 1.0)
        for depth in (np.nan, 0, 3):
            with pytest.raises(ValueError, match="Depth"):
                calibration.back_project((0, 0), depth)
        near_sample = depth_buffer_to_meters([0], 0.7, 2.0)[0]
        rounded_near = replace(calibration, near=0.7, far=2.0)
        assert rounded_near.back_project((0, 0), near_sample)[2] == pytest.approx(0.7)


def test_surface_depth_and_rgb_alignment() -> None:
    with SimulationEnvironment(seed=42) as scene, RGBDCamera(scene) as camera:
        scene.step(180)
        metrics = verify_calibration(scene, camera.capture(), camera.config)
        assert metrics["surface_samples"] == 7
        assert metrics["rgb_depth_alignment_samples"] == 4
        assert metrics["max_projection_error_px"] <= 1e-4
        assert metrics["max_round_trip_error_m"] <= 2e-7
        assert metrics["max_transform_inverse_residual"] <= 1e-12
        assert metrics["max_optical_depth_error_m"] <= 2e-5
        assert metrics["max_reconstructed_surface_error_m"] <= 2e-5
        assert metrics["max_normalized_rgb_channel_error"] <= 0.04


@pytest.mark.parametrize(("overrides", "message"), [
    ({"width": True}, "Width"),
    ({"height": 0}, "Height"),
    ({"vertical_fov": 180}, "Vertical FOV"),
    ({"vertical_fov": float("nan")}, "Vertical FOV"),
    ({"near": 0}, "Clipping"),
    ({"far": 0.05}, "Clipping"),
    ({"position": [0.04, 0, 0.6]}, "must differ"),
    ({"position": [0, 0]}, "position"),
    ({"up": [0, 0, 0]}, "nonzero"),
    ({"up": [-0.32, 0.12, -1.34]}, "parallel"),
    ({"renderer": "opengl"}, "renderer"),
])
def test_camera_configuration_validation(overrides: dict, message: str) -> None:
    with SimulationEnvironment() as scene:
        with pytest.raises(ValueError, match=message):
            RGBDCamera(scene, CameraConfig(**(scene.config["rgbd_camera"] | overrides)))


def test_reset_reuses_camera_and_cleanup_preserves_scene() -> None:
    with SimulationEnvironment(seed=42) as scene:
        config = CameraConfig(**(scene.config["rgbd_camera"] | {"width": 160, "height": 120}))
        with RGBDCamera(scene, config) as camera:
            first = camera.capture()
            scene.step(180)
            second = camera.capture()
            scene.reset(seed=42)
            reset = camera.capture()
            assert (first.frame_id, second.frame_id, reset.frame_id) == (0, 1, 2)
            assert (first.simulation_time, second.simulation_time, reset.simulation_time) == (0, 0.75, 0)
            np.testing.assert_array_equal(first.rgb, reset.rgb)
            np.testing.assert_array_equal(first.depth_m, reset.depth_m)
            assert np.any(second.rgb != first.rgb)
        camera.close()
        assert scene.is_connected
        scene.step()
        with pytest.raises(RuntimeError, match="closed"):
            camera.capture()
        observer = RGBDCamera(scene, config)
    with pytest.raises(RuntimeError, match="closed"):
        observer.capture()


def test_legacy_scene_config_inherits_camera_defaults(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy.toml"
    legacy_path.write_text(DEFAULT_CONFIG.read_text(encoding="utf-8").split("[rgbd_camera]")[0], encoding="utf-8")
    with SimulationEnvironment(config_path=legacy_path) as scene, RGBDCamera(scene) as camera:
        assert (camera.config.width, camera.config.height) == (640, 480)
