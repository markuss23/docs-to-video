"""What each project cost: every paid call is appended to costs.jsonl in the project folder.

A file, not the graph state, because calls of failed and repeated steps are paid for too.
"""

import logging
import threading
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel, ValidationError

# USD per token or character, list prices as of 2026-12-24.
PRICES = {
    "claude-opus-5-6": {"input": 4 / 1e6, "output": 20 / 1e6},
    "gpt-realtime-2.1-mini": {"input": 0.60 / 1e6, "output": 2.40 / 1e6, "audio_output": 20 / 1e6},
    "eleven_multilingual_v2": {"characters": 0.08 / 1000},
}

log = logging.getLogger(__name__)
_lock = threading.Lock()


class ModelCosts(BaseModel):
    """One call, or the sum of all calls of one model."""

    model: str
    input: int = 0
    output: int = 0
    characters: int = 0
    usd: float = 0


class Costs(BaseModel):
    usd: float
    models: list[ModelCosts]


def check_prices(*models: str) -> None:
    """Raise an error when a model has no price, so that changing a model cannot make the costs wrong."""
    if missing := [model for model in models if model not in PRICES]:
        raise RuntimeError(f"Add the price of {', '.join(missing)} to PRICES in costs.py")


def record(folder: Path, model: str, **units: int) -> None:
    """Save one call. `units` are the keys of the model's price."""
    call = ModelCosts(
        model=model,
        input=units.get("input", 0),
        output=units.get("output", 0) + units.get("audio_output", 0),
        characters=units.get("characters", 0),
        usd=sum(PRICES[model][unit] * n for unit, n in units.items()),
    )
    with _lock, (folder / "costs.jsonl").open("a") as out:
        out.write(call.model_dump_json() + "\n")


def summary(folder: Path) -> Costs:
    """Return the total in USD and the sums for each model."""
    path = folder / "costs.jsonl"
    models: dict[str, ModelCosts] = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            call = ModelCosts.model_validate_json(line)
        except ValidationError:
            # Cut off by a full disk or a crash. One lost call must not hide all projects.
            log.warning("Skipping a damaged line in %s", path)
            continue
        total = models.setdefault(call.model, ModelCosts(model=call.model))
        total.input += call.input
        total.output += call.output
        total.characters += call.characters
        total.usd += call.usd
    return Costs(usd=sum(model.usd for model in models.values()), models=list(models.values()))


class ClaudeCosts(BaseCallbackHandler):
    """Records every finished Claude call, even when its reply is later rejected."""

    def __init__(self, folder: Path, model: str):
        self.folder, self.model = folder, model

    def on_llm_end(self, response, **_) -> None:
        usage = response.generations[0][0].message.usage_metadata
        if usage:
            record(self.folder, self.model, input=usage["input_tokens"], output=usage["output_tokens"])
