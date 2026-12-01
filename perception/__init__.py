"""Simulated RGB-D observations and camera geometry."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .camera import CameraConfig, RGBDCamera
    from .geometry import RGBDFrame

__all__ = ["CameraConfig", "RGBDCamera", "RGBDFrame"]


def __getattr__(name: str) -> object:
    """Keep the camera's PyBullet dependency lazy for image-only consumers."""
    if name == "RGBDFrame":
        return getattr(import_module(".geometry", __name__), name)
    if name in __all__:
        return getattr(import_module(".camera", __name__), name)
    raise AttributeError(name)
