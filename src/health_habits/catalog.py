"""Food and exercise catalog loaded from configs/catalog.yaml.

Scores: +1 healthy, 0 neutral, -1 unhealthy. The catalog drives both the
synthetic data generator and feature engineering, so they always agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from health_habits.schema import MEAL_SLOTS


@dataclass(frozen=True)
class Catalog:
    meals: dict[str, dict[str, float]]  # slot -> food -> score
    exercise: dict[str, float]  # habit -> score

    @classmethod
    def from_yaml(cls, path: Path) -> Catalog:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        missing = set(MEAL_SLOTS) - set(raw.get("meals", {}))
        if missing:
            raise ValueError(f"Catalog is missing meal slots: {sorted(missing)}")
        meals = {
            slot: {food: float(score) for food, score in foods.items()}
            for slot, foods in raw["meals"].items()
        }
        exercise = {habit: float(score) for habit, score in raw["exercise"].items()}
        return cls(meals=meals, exercise=exercise)

    def foods(self, slot: str) -> list[str]:
        return list(self.meals[slot])

    def exercise_habits(self) -> list[str]:
        return list(self.exercise)

    def meal_score(self, slot: str, food: object) -> float:
        return self.meals.get(slot, {}).get(food, 0.0)  # unknown food scores 0

    def exercise_score(self, habit: object) -> float:
        return self.exercise.get(habit, 0.0)  # unknown habit scores 0
