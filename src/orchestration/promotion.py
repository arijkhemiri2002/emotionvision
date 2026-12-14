"""Promotion gate: decides whether a candidate MLflow run may replace the champion.

Pure logic (no MLflow / Prefect), so the rules are unit-tested on their own.
Metrics come from src/training/train.py:
    best_val_macro_f1   selection metric (validation set)
    test_macro_f1       held-out test macro-F1 (best checkpoint)
    test_accuracy       held-out test accuracy
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

REQUIRED_METRICS = ("best_val_macro_f1", "test_macro_f1", "test_accuracy")


@dataclass(frozen=True)
class PromotionCriteria:
    min_test_macro_f1: float = 0.70
    min_test_accuracy: float = 0.80
    min_val_macro_f1_gain: float = 0.005
    max_test_macro_f1_drop: float = 0.01

    @classmethod
    def from_dict(cls, d: dict | None) -> PromotionCriteria:
        d = d or {}
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown promotion criteria: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in d.items()})


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class Decision:
    promote: bool
    checks: list[Check] = field(default_factory=list)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> str:
        if self.promote:
            return "PROMOTE: all criteria passed"
        return "KEEP CHAMPION: " + "; ".join(f"{c.name} ({c.detail})" for c in self.failed)

    def as_dict(self) -> dict:
        return {"promote": self.promote, "summary": self.summary(), "checks": [asdict(c) for c in self.checks]}


def decide(candidate: dict[str, float], champion: dict[str, float] | None, criteria: PromotionCriteria,
           candidate_run_id: str | None = None, champion_run_id: str | None = None) -> Decision:
    """All checks must pass. Without a champion, only the absolute thresholds apply."""
    missing = [m for m in REQUIRED_METRICS if candidate.get(m) is None]
    if missing:
        return Decision(False, [Check("required_metrics", False, f"missing {missing}")])

    checks: list[Check] = []
    if champion_run_id and candidate_run_id == champion_run_id:
        checks.append(Check("not_already_champion", False, "candidate run is the current champion"))

    f1, acc = candidate["test_macro_f1"], candidate["test_accuracy"]
    checks.append(Check("min_test_macro_f1", f1 >= criteria.min_test_macro_f1,
                        f"{f1:.4f} >= {criteria.min_test_macro_f1:.4f}"))
    checks.append(Check("min_test_accuracy", acc >= criteria.min_test_accuracy,
                        f"{acc:.4f} >= {criteria.min_test_accuracy:.4f}"))

    if champion:
        c_val, c_test = champion.get("best_val_macro_f1"), champion.get("test_macro_f1")
        if c_val is None or c_test is None:
            checks.append(Check("champion_metrics", False, "champion run has no comparable metrics"))
        else:
            gain = candidate["best_val_macro_f1"] - c_val
            checks.append(Check("val_macro_f1_gain", gain >= criteria.min_val_macro_f1_gain,
                                f"{gain:+.4f} >= {criteria.min_val_macro_f1_gain:+.4f} vs champion"))
            drop = c_test - f1
            checks.append(Check("test_macro_f1_no_regression", drop <= criteria.max_test_macro_f1_drop,
                                f"drop {drop:+.4f} <= {criteria.max_test_macro_f1_drop:.4f} vs champion"))
    return Decision(all(c.passed for c in checks), checks)
