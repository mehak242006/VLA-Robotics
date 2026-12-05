"""Pretrained YOLO-World detection and optional RGB-D attributes."""

import math
import os
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .detector import Detection, DetectorConfig, validate_rgb
from .geometry import RGBDFrame
from .localizer import LocalizationResult, RGBDLocalizer
from .point_cloud import reconstruct_world


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "neural_detection.toml"
ALIASES = {"toy block": "block", "wooden cube": "cube", "colored cube": "cube",
           "rectangular cuboid": "cuboid", "ball": "sphere"}


class NeuralDetectorError(RuntimeError):
    """Neural dependencies, model initialization, or inference failed."""


@dataclass(frozen=True)
class NeuralConfig:
    """YOLO-World inference and independently configurable region refinement."""

    weights: str
    device: str
    confidence: float
    nms_iou: float
    image_size: int
    prompts: tuple[str, ...]
    min_foreground_pixels: int
    foreground_above_table_m: float
    min_color_fraction: float
    min_color_margin: float
    text_weights: str = "weights/clip/ViT-B-32.pt"
    extra_hsv: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("Device must be cpu, cuda or auto")
        if not self.weights or Path(self.weights).suffix.lower() != ".pt":
            raise ValueError("Provide a local pretrained .pt checkpoint")
        if type(self.image_size) is not int or self.image_size < 32 or self.image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32")
        if isinstance(self.prompts, str) or not self.prompts or any(
            not isinstance(p, str) or not p.strip() for p in self.prompts
        ):
            raise ValueError("Provide one or more nonempty text prompts")
        prompts = tuple(p.strip().lower() for p in self.prompts)
        if len(set(prompts)) != len(prompts):
            raise ValueError("Text prompts must be unique")
        object.__setattr__(self, "prompts", prompts)
        for name in ("confidence", "nms_iou", "min_color_fraction", "min_color_margin"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if type(self.min_foreground_pixels) is not int or self.min_foreground_pixels < 1:
            raise ValueError("min_foreground_pixels must be positive")
        if not math.isfinite(self.foreground_above_table_m) or self.foreground_above_table_m <= 0:
            raise ValueError("foreground_above_table_m must be positive and finite")

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> "NeuralConfig":
        """Read the default vocabulary and inference settings."""
        with path.open("rb") as file:
            return cls(**tomllib.load(file))


def select_device(requested: str, cuda_available: bool) -> str:
    """Resolve CPU/CUDA selection without silently overriding an explicit request."""
    if requested == "auto":
        return "cuda:0" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise NeuralDetectorError("CUDA requested but unavailable in the installed PyTorch")
    if requested not in ("cpu", "cuda"):
        raise ValueError("Unknown inference device")
    return "cuda:0" if requested == "cuda" else "cpu"


class NeuralDetector:
    """Load one local pretrained checkpoint and reuse it across RGB images."""

    def __init__(self, config: NeuralConfig | None = None) -> None:
        self.config = config if config is not None else NeuralConfig.load()
        self.weights = ROOT / self.config.weights
        if not self.weights.is_file():
            raise NeuralDetectorError(f"Model weights missing: {self.weights}. See the README download command.")
        text_weights = ROOT / self.config.text_weights
        if not text_weights.is_file():
            raise NeuralDetectorError(f"CLIP weights missing: {text_weights}. See the README download command.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "outputs" / "yolo-settings"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        try:
            (Path(os.environ["YOLO_CONFIG_DIR"]) / "Ultralytics").mkdir(parents=True, exist_ok=True)
            import torch
            import clip
            from ultralytics import YOLOWorld
            from ultralytics.nn.tasks import WorldModel

            self.device = select_device(self.config.device, torch.cuda.is_available())
            self._torch = torch
            self.model = YOLOWorld(str(self.weights), verbose=False)
            self.model.to(self.device)
            world = self.model.model
            if not isinstance(world, WorldModel):
                raise ValueError("Checkpoint is not a YOLO-World model")
            # Ultralytics 8.3.232 WorldModel.set_classes stores normalized CLIP text features.
            # Load CLIP from an explicit workspace cache and retain embeddings only.
            encoder, _ = clip.load(str(text_weights), device=self.device)
            with torch.no_grad():
                tokens = clip.tokenize(list(self.config.prompts)).to(self.device)
                features = encoder.encode_text(tokens)
                world.txt_feats = torch.nn.functional.normalize(features, dim=-1).unsqueeze(0)
            world.model[-1].nc = len(self.config.prompts)
            world.names = dict(enumerate(self.config.prompts))
        except Exception as error:
            raise NeuralDetectorError(f"Could not initialize YOLO-World: {error}") from error

    def detect(self, rgb: NDArray[np.uint8], *, frame_id: int | None = None) -> tuple[Detection, ...]:
        """Run pretrained inference on RGB. Native output consists of boxes only."""
        validate_rgb(rgb)
        if rgb.size == 0:
            return ()
        try:
            with self._torch.inference_mode():
                outputs = self.model.predict(
                    np.ascontiguousarray(rgb[..., ::-1]), device=self.device,
                    imgsz=self.config.image_size, conf=self.config.confidence,
                    iou=self.config.nms_iou, agnostic_nms=True, verbose=False,
                )
            boxes = outputs[0].boxes
            if boxes is None:
                return ()
            return predictions_to_detections(
                boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy(),
                self.config, rgb.shape[:2], frame_id,
            )
        except Exception as error:
            raise NeuralDetectorError(f"YOLO-World inference failed: {error}") from error


def predictions_to_detections(
    boxes: NDArray, scores: NDArray, labels: NDArray, config: NeuralConfig,
    shape: tuple[int, int], frame_id: int | None = None,
) -> tuple[Detection, ...]:
    """Clip native float boxes and convert to integer half-open image coordinates."""
    height, width = shape
    detections = []
    for bounds, confidence, class_id in zip(boxes, scores, labels, strict=True):
        if not np.isfinite(bounds).all() or not config.confidence <= confidence <= 1:
            continue
        if not np.isfinite(class_id) or int(class_id) != class_id or not 0 <= class_id < len(config.prompts):
            continue
        x0, y0, x1, y1 = np.clip(bounds, (0, 0, 0, 0), (width, height, width, height))
        if x1 <= x0 or y1 <= y0:
            continue
        box = (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1))
        prompt = config.prompts[int(class_id)]
        detections.append(Detection(
            ALIASES.get(prompt, prompt), "unknown", box,
            ((box[0] + box[2] - 1) / 2, (box[1] + box[3] - 1) / 2),
            None, None, frame_id, float(confidence), text_prompt=prompt,
        ))
    return tuple(detections)


@dataclass(frozen=True)
class SpatialDetection:
    """One original prediction with optional heuristic mask and spatial results."""

    detection: Detection
    localization: LocalizationResult | None
    surface_centroid_m: tuple[float, float, float] | None
    failure: str | None

    def record(self) -> dict:
        """Export semantic, attribute, and explicitly limited geometry fields."""
        return {
            **self.detection.record(), "surface_centroid_m": self.surface_centroid_m,
            "localization_failure": self.failure,
            "localization": self.localization.record() if self.localization is not None else None,
        }


def separate_depth_edges(binary, depth, jump_m=.018):
    """Separate foreground layers at measured discontinuities.

    Cut the farther boundary pixel, retaining nearer returns and the untouched
    raw depth for occupancy and collision checks.
    """
    result = binary.copy()
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        adjacent = (binary[first] != 0) & (binary[second] != 0)
        delta = depth[first] - depth[second]
        result[first][adjacent & (delta > jump_m)] = 0
        result[second][adjacent & (delta < -jump_m)] = 0
    return result


def measured_boundary(mask, depth, heights, rgb, minimum=.007, maximum=.008):
    """Recover neighboring returns in the gap between two tabletop cutoffs."""
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV).astype(np.int16)
    recovered=np.zeros_like(mask)
    eligible=np.isfinite(depth)&(heights>minimum)&(heights<=maximum)&(hsv[:,:,1]>=70)
    for dst,src in ((np.s_[:,1:],np.s_[:,:-1]),(np.s_[:,:-1],np.s_[:,1:]),
                    (np.s_[1:,:],np.s_[:-1,:]),(np.s_[:-1,:],np.s_[1:,:])):
        delta=np.abs(hsv[dst][:,:,0]-hsv[src][:,:,0])
        same_hue=np.minimum(delta,180-delta)<=8
        recovered[dst] |= (eligible[dst]&mask[src]&same_hue&(hsv[src][:,:,1]>=70)
                           &(np.abs(depth[dst]-depth[src])<.015))
    return mask | recovered


class NeuralRegionAdapter:
    """Refine existing boxes using observed depth; never create new predictions."""

    def __init__(self, config: NeuralConfig, localizer: RGBDLocalizer | None = None) -> None:
        self.config = config
        self.localizer = localizer if localizer is not None else RGBDLocalizer()
        self.colors = {**DetectorConfig.from_toml().hsv, **config.extra_hsv}

    def refine(
        self, frame: RGBDFrame, detections: Sequence[Detection], *, colors: bool = True, depth_edges=False,
        recover_boundary=False,
    ) -> tuple[SpatialDetection, ...]:
        """Refine each neural prediction and gate physical-center fitting by geometry."""
        return tuple(self._refine(frame, item, colors, depth_edges, recover_boundary) for item in detections)

    def _refine(self, frame: RGBDFrame, item: Detection, colors: bool, depth_edges=False,
                recover_boundary=False) -> SpatialDetection:
        if item.frame_id is not None and item.frame_id != frame.frame_id:
            return SpatialDetection(item, None, None, "frame_mismatch")
        x0, y0, x1, y1 = item.bbox
        if not (0 <= x0 < x1 <= frame.width and 0 <= y0 < y1 <= frame.height):
            return SpatialDetection(item, None, None, "invalid_box")
        depth = frame.depth_m[y0:y1, x0:x1]
        rows, cols = np.nonzero(frame.calibration.valid_depth(depth))
        points = reconstruct_world(frame.calibration, np.column_stack((cols+x0, rows+y0)), depth[rows, cols])
        elevated = points[:, 2] > self.localizer.config.tabletop_z_m + self.config.foreground_above_table_m
        # Drop isolated depth regions and select the component with strongest central support.
        binary = np.zeros(depth.shape, dtype=np.uint8)
        binary[rows[elevated], cols[elevated]] = 1
        if depth_edges:
            binary = separate_depth_edges(binary, depth)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=4 if depth_edges else 8)
        candidates = [i for i in range(1, count) if stats[i, 4] >= self.config.min_foreground_pixels]
        if not candidates:
            return SpatialDetection(item, None, None, "insufficient_foreground")
        center = np.array(((depth.shape[1]-1)/2, (depth.shape[0]-1)/2))
        ranked = sorted(candidates, key=lambda i: stats[i, 4] / (1 + np.linalg.norm(centroids[i]-center)), reverse=True)
        best = ranked[0]
        if depth_edges and len(ranked)>1:
            second = ranked[1]
            strength = stats[second,4] / (1 + np.linalg.norm(centroids[second]-center))
            primary = stats[best,4] / (1 + np.linalg.norm(centroids[best]-center))
            if strength >= .8*primary:
                return SpatialDetection(item,None,None,"ambiguous_depth_foreground")
        mask = labels == best
        if recover_boundary and item.object_class=="cube" and self.config.foreground_above_table_m>.007:
            heights=np.full(depth.shape,np.nan)
            heights[rows,cols]=points[:,2]-self.localizer.config.tabletop_z_m
            mask=measured_boundary(mask,depth,heights,frame.rgb[y0:y1,x0:x1],
                                   maximum=self.config.foreground_above_table_m)
        selected_points = points[mask[rows, cols]]
        surface = tuple(map(float, np.median(selected_points, axis=0)))
        color, fraction = "unknown", None
        if colors:
            hsv = cv2.cvtColor(frame.rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)[mask]
            fractions = []
            for label, bands in self.colors.items():
                selected = np.zeros(len(hsv), dtype=bool)
                for low, high in bands:
                    selected |= ((hsv >= low) & (hsv <= high)).all(axis=1)
                fractions.append((float(selected.mean()), label))
            (fraction, best_color), (runner_up, _) = sorted(fractions, reverse=True)[:2]
            if fraction >= self.config.min_color_fraction and fraction-runner_up >= self.config.min_color_margin:
                color = best_color
        if recover_boundary:
            my,mx=np.nonzero(mask)
            sx,sy,area=int(mx.min()),int(my.min()),len(mx)
            w,h=int(mx.max())-sx+1,int(my.max())-sy+1
            u,v=float(mx.mean()),float(my.mean())
        else:
            sx, sy, w, h, area = map(int, stats[best])
            u, v = centroids[best]
        mask = mask[sy:sy+h, sx:sx+w].copy()
        mask.setflags(write=False)
        refined = replace(
            item, color=color, bbox=(x0+sx, y0+sy, x0+sx+w, y0+sy+h),
            centroid=(float(u+x0), float(v+y0)), mask=mask, area=area,
            frame_id=frame.frame_id, mask_source="depth_layer_foreground" if depth_edges else "heuristic_depth_foreground",
            color_fraction=fraction,
        )
        # A generic block label is not sufficient evidence for the cube model.
        if item.object_class != "cube":
            return SpatialDetection(refined, None, surface, "unsupported_geometry")
        localized, = self.localizer.localize(frame, (replace(refined, object_class="block"),))
        localized = replace(localized, detection=refined)
        return SpatialDetection(refined, localized, surface, localized.failure_reason)
