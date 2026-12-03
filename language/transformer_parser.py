"""Offline, pretrained FLAN-T5 command extraction with recorded raw predictions."""

import time
import tomllib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .schema import Command, Interpretation
from .validation import ACTIONS, DIRECTIONS, RELATIONSHIPS, UNITS, clean, validate


ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = ROOT / "configs" / "language.toml"
# Each question is answered from the command independently, with no baseline input.
QUESTIONS = {
    "action": "Extract the infinitive action verb from this sentence:",
    "target": "Identify the direct object in this command:",
    "verbs": "List the action verbs in this sentence:",
    "cue": "Identify the spatial preposition in this command:",
    "relationship": "Choose the explicit relation (left of, right of, behind, in front of, next to, near, between, above, on top of, or none). Command:",
    "references": "What object or objects serve as a spatial reference for the destination?",
    "magnitude": "What number is explicitly written in this sentence? If there is none, answer none.",
    "unit": "What unit of distance is explicitly written in this sentence? If absent, answer none.",
    "destination": "Where should the object be placed? Copy the destination noun phrase or write none.",
    "constraints": "Extract a without or while clause from this sentence. Write none if there is no such clause.",
}


def _references(value: str, relationship: str) -> str:
    """Normalize conjunction syntax in generated between-reference phrases."""
    if relationship != "between" or ";" in value:
        return value
    pieces = clean(value).split(" and ", 1)
    if len(pieces) == 2 and all(pieces):
        first, second = pieces
        if re.fullmatch(r"(?:the )?\w+", first) and second.endswith(" blocks"):
            return f"{first} block;{second[:-1]}"
        return ";".join(pieces)
    return value


@dataclass(frozen=True)
class TransformerConfig:
    """Local model path, device and deterministic decoding settings."""

    model_dir: str
    device: str
    max_input_tokens: int
    max_new_tokens: int
    batch_size: int

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be cpu, cuda, or auto")
        if not isinstance(self.model_dir, str) or not self.model_dir:
            raise ValueError("model_dir must be a nonempty path")
        for name in ("max_input_tokens", "max_new_tokens", "batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")

    @classmethod
    def load(cls) -> "TransformerConfig":
        """Load workspace defaults."""
        with MODEL_CONFIG.open("rb") as stream:
            return cls(**tomllib.load(stream))


class ModelLoadError(RuntimeError):
    """The local pretrained model or tokenizer could not be initialized."""


class TransformerInterpreter:
    """Interpret instructions using only generated FLAN-T5 extraction fields."""

    def __init__(self, config: TransformerConfig | None = None) -> None:
        self.config = config if config is not None else TransformerConfig.load()
        path = ROOT / self.config.model_dir
        if not (path / "model.safetensors").is_file():
            raise ModelLoadError(f"Missing local model.safetensors in {path}. See the README.")
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            if self.config.device == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA unavailable")
            self.device = "cuda" if self.config.device != "cpu" and torch.cuda.is_available() else "cpu"
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                path, local_files_only=True, use_safetensors=True,
            ).to(self.device).eval()
        except Exception as error:
            raise ModelLoadError(f"Cannot initialize pretrained FLAN-T5: {error}") from error

    @staticmethod
    def prompt(instruction: str, field: str) -> str:
        """Build a task prompt from one command and one extraction question."""
        return f"{QUESTIONS[field]} {instruction}"

    def _generate(self, prompts: Sequence[str], *, max_new_tokens: int | None = None) -> list[str]:
        answers = []
        for index in range(0, len(prompts), self.config.batch_size):
            batch = self._tokenizer(
                list(prompts[index:index + self.config.batch_size]), return_tensors="pt",
                padding=True, truncation=True, max_length=self.config.max_input_tokens,
            ).to(self.device)
            with self._torch.inference_mode():
                sequences = self._model.generate(
                    **batch, do_sample=False, num_beams=1,
                    max_new_tokens=self.config.max_new_tokens if max_new_tokens is None else max_new_tokens,
                )
            answers.extend(self._tokenizer.batch_decode(sequences, skip_special_tokens=True))
        return answers

    def interpret(self, instruction: str) -> Interpretation:
        """Run extraction and keep every raw output, including failed extractions."""
        start = time.perf_counter_ns()
        raw = {}
        try:
            keys = ("action", "target", "verbs")
            raw.update(zip(keys, self._generate([self.prompt(instruction, key) for key in keys]), strict=True))
            verb_list = {ACTIONS[verb] for piece in re.split(r",|;|\band\b", raw["verbs"])
                         if (verb := clean(piece)) in ACTIONS}
            fields = {"action": raw["action"], "target": raw["target"]}
            if len(verb_list) > 1:
                fields["kind"] = "multi-step"
            elif ACTIONS.get(clean(raw["action"])) in {"move", "place"}:
                keys = ("cue", "relationship", "constraints")
                raw.update(zip(keys, self._generate([self.prompt(instruction, key) for key in keys]), strict=True))
                cue, relation = clean(raw["cue"]), clean(raw["relationship"])
                if cue in RELATIONSHIPS or relation in RELATIONSHIPS and cue in {"left", "right", "front", "top"}:
                    chosen = cue if cue in RELATIONSHIPS else relation
                    keys = ("references",)
                    raw.update(zip(keys, self._generate([self.prompt(instruction, key) for key in keys]), strict=True))
                    fields.update(relationship=chosen, references=_references(raw["references"], chosen))
                elif cue in DIRECTIONS:
                    fields["direction"] = cue
                    keys = ("magnitude", "unit")
                    raw.update(zip(keys, self._generate([self.prompt(instruction, key) for key in keys]), strict=True))
                    magnitude, unit = clean(raw["magnitude"]), clean(raw["unit"])
                    if magnitude and unit in UNITS:
                        fields["distance"] = f"{magnitude} {unit}"
                else:
                    destination, = self._generate([self.prompt(instruction, "destination")])
                    raw["destination"] = destination
                    fields["destination"] = destination
                if clean(raw["constraints"]).startswith(("without ", "while ")):
                    fields["constraints"] = raw["constraints"]
            command = validate(instruction, fields, require_grounding=True)
        except Exception as error:
            command = Command(instruction, status="inference_failure", validation_errors=(str(error),))
        return Interpretation(command, "transformer", raw, (time.perf_counter_ns() - start) / 1e6)
