"""Optional offline pretrained CLIP image/text scorer."""
from pathlib import Path
import numpy as np
from PIL import Image

def normalize(values):
    values = np.asarray(values, dtype=float)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norms <= 0):
        raise ValueError("Invalid embedding")
    return values / norms

class ClipMatcher:
    """Cache image embeddings for the current observation tuple and text embeddings across calls."""
    def __init__(self, device="cpu", weights=Path(__file__).resolve().parents[1]/"weights/clip/ViT-B-32.pt",
                 *, padding=0.10, mask_background=True):
        import clip
        import torch
        if device not in {"cpu","cuda","auto"}:
            raise ValueError("Invalid device")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        self.device = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load(str(weights), device=self.device)
        self.clip, self.torch = clip, torch
        self.padding, self.mask_background = padding, mask_background
        self.objects = None
        self.text = {}

    def scores(self, phrase, objects):
        """Return uncalibrated cosine scores for every observation."""
        if not objects:
            return {}
        with self.torch.inference_mode():
            if self.objects is not objects:
                images = []
                for obj in objects:
                    crop = obj.crop.copy()
                    if self.mask_background and obj.detection.mask is not None:
                        crop[~obj.detection.mask] = 127
                    pad = round(max(crop.shape[:2]) * self.padding)
                    images.append(self.preprocess(Image.fromarray(np.pad(crop, ((pad,pad),(pad,pad),(0,0)), constant_values=127))))
                self.images = normalize(self.model.encode_image(self.torch.stack(images).to(self.device)).float().cpu().numpy())
                self.objects = objects
            if phrase not in self.text:
                tokens = self.clip.tokenize(["a tabletop image of " + phrase], truncate=True).to(self.device)
                self.text[phrase] = normalize(self.model.encode_text(tokens).float().cpu().numpy())[0]
            return dict(zip((obj.observation_id for obj in objects), map(float, self.images @ self.text[phrase])))
