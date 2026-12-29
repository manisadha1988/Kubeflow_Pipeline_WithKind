"""Hyperparameter trials.

A trial is one model plus one parameter combination. Every combination in
`tuning.grids` (configs/config.yaml) becomes a trial. A model without a grid
runs once with its default parameters.

Trials are serialised to JSON so the Kubeflow pipeline can pass them between
steps as plain strings.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Any

from health_habits.config import ModelConfig, TuningConfig


@dataclass(frozen=True)
class Trial:
    model: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({"model": self.model, "params": self.params}, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Trial:
        data = json.loads(text)
        return cls(model=data["model"], params=dict(data.get("params") or {}))


def build_trials(model_cfg: ModelConfig, tuning_cfg: TuningConfig) -> list[Trial]:
    """Expand the grids of every candidate model into a flat list of trials."""
    unknown = sorted(set(tuning_cfg.grids) - set(model_cfg.candidates))
    if unknown:
        raise ValueError(f"tuning.grids lists models that are not in model.candidates: {unknown}")

    trials: list[Trial] = []
    for model in model_cfg.candidates:
        grid = tuning_cfg.grids.get(model)
        if not grid:
            trials.append(Trial(model=model))
            continue
        names = sorted(grid)
        for values in itertools.product(*(grid[name] for name in names)):
            trials.append(Trial(model=model, params=dict(zip(names, values))))
    return trials
