"""Promotion gate (src/orchestration/promotion.py) and registry helpers (src/models/promote.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.orchestration.promotion import PromotionCriteria, decide

CRIT = PromotionCriteria(min_test_macro_f1=0.70, min_test_accuracy=0.80,
                         min_val_macro_f1_gain=0.005, max_test_macro_f1_drop=0.01)
CHAMPION = {"best_val_macro_f1": 0.770, "test_macro_f1": 0.767, "test_accuracy": 0.865}


def cand(val=0.780, f1=0.770, acc=0.870):
    return {"best_val_macro_f1": val, "test_macro_f1": f1, "test_accuracy": acc}


def test_better_candidate_is_promoted():
    d = decide(cand(), CHAMPION, CRIT, "new", "old")
    assert d.promote and not d.failed and d.summary().startswith("PROMOTE")


def test_no_champion_uses_absolute_thresholds_only():
    assert decide(cand(), None, CRIT).promote
    assert not decide(cand(f1=0.60), None, CRIT).promote


@pytest.mark.parametrize("candidate, failed_check", [
    (cand(f1=0.69), "min_test_macro_f1"),
    (cand(acc=0.79), "min_test_accuracy"),
    (cand(val=0.772), "val_macro_f1_gain"),                 # +0.002 < +0.005
    (cand(val=0.80, f1=0.75), "test_macro_f1_no_regression"),  # better on val, -0.017 on test
])
def test_each_criterion_can_block_promotion(candidate, failed_check):
    d = decide(candidate, CHAMPION, CRIT, "new", "old")
    assert not d.promote
    assert failed_check in [c.name for c in d.failed]
    assert failed_check in d.summary()


def test_missing_metrics_block_promotion():
    d = decide({"test_macro_f1": 0.9}, CHAMPION, CRIT)
    assert not d.promote and d.failed[0].name == "required_metrics"


def test_current_champion_is_not_promoted_again():
    d = decide(cand(), CHAMPION, CRIT, candidate_run_id="same", champion_run_id="same")
    assert not d.promote and "not_already_champion" in [c.name for c in d.failed]


def test_champion_without_metrics_blocks():
    d = decide(cand(), {"test_accuracy": 0.9}, CRIT)
    assert not d.promote and d.failed[0].name == "champion_metrics"


def test_criteria_from_config():
    c = PromotionCriteria.from_dict({"min_test_macro_f1": "0.75"})
    assert c.min_test_macro_f1 == 0.75 and c.min_test_accuracy == 0.80
    with pytest.raises(ValueError, match="Unknown promotion criteria"):
        PromotionCriteria.from_dict({"min_f1": 0.7})


def test_decision_as_dict_is_serializable():
    import json

    out = json.loads(json.dumps(decide(cand(), CHAMPION, CRIT).as_dict()))
    assert out["promote"] is True and {c["name"] for c in out["checks"]} >= {"min_test_macro_f1"}


# ----------------------------------------------------- src/models/promote.py
class FakeClient:
    def __init__(self, alias=True, versions=()):
        self.alias, self.versions, self.calls = alias, list(versions), []

    def get_model_version_by_alias(self, name, alias):
        if not self.alias:
            raise RuntimeError("no alias")
        return SimpleNamespace(version="3", run_id="champ", tags={})

    def search_model_versions(self, flt):
        return self.versions

    def set_registered_model_alias(self, name, alias, version):
        self.calls.append(("alias", name, alias, version))

    def get_run(self, run_id):
        return SimpleNamespace(info=SimpleNamespace(run_id=run_id))


def test_get_champion_by_alias_then_tag_then_none():
    from src.models.promote import get_champion

    assert get_champion(FakeClient()).run_id == "champ"
    tagged = SimpleNamespace(version="2", run_id="tagged", tags={"role": "champion"})
    other = SimpleNamespace(version="1", run_id="x", tags={})
    assert get_champion(FakeClient(alias=False, versions=[other, tagged])).run_id == "tagged"
    assert get_champion(FakeClient(alias=False, versions=[other])) is None


def test_promote_run_sets_champion_alias(monkeypatch):
    import src.models.promote as promote

    monkeypatch.setattr(promote.mlflow, "register_model", lambda uri, name: SimpleNamespace(version="5"))
    client = FakeClient()
    assert promote.promote_run(client, "run123") == "5"
    assert client.calls == [("alias", "emotionvision", "champion", "5")]


def test_find_run_by_id():
    from src.models.promote import find_run

    assert find_run(FakeClient(), run_id="abc").info.run_id == "abc"
