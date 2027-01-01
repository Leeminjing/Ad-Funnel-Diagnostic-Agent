import pytest

from ad_funnel.benchmark.injection import FaultInjector, Intervention
from ad_funnel.datasets import DatasetSnapshot


@pytest.mark.parametrize(
    ("code", "metric", "value"),
    [
        ("click_loss", "clicks", 0),
        ("bidding", "win_rate", 0.6),
        ("customer_policy", "impressions", 3),
        ("automation", "impressions", 3),
        ("traffic_mix", "impressions", 3),
    ],
)
def test_auction_fault_recomputes_outcomes_on_a_reproducible_copy(
    ipinyou_snapshot,
    tmp_path,
    code,
    metric,
    value,
):
    original, current, baseline = ipinyou_snapshot
    operation = FaultInjector()
    inputs = (
        original,
        current,
        baseline,
        "3358",
        (Intervention(code, 4),),
        tmp_path / "snapshots",
    )
    first, second = operation.inject(*inputs), operation.inject(*inputs)
    assert first.version == second.version != original.version
    result = first.query(current, baseline, scope="3358", metrics=(metric,))
    assert (
        next(
            item["value"]
            for item in result["slices"]
            if item["dimensions"]["window"] == "current"
        )
        == value
    )
    DatasetSnapshot(original.path)


@pytest.mark.parametrize(
    ("code", "metric", "old", "new"),
    [
        ("candidate_coverage", "candidate_samples", 5, 4),
        ("coarse_ranking", "coarse_neg", 3, 2),
        ("fine_ranking", "rank_pos", 2, 1),
        ("reranking", "realshow", 2, 1),
    ],
)
def test_recommendation_faults_keep_exposure_and_feedback_aligned(
    recflow_snapshot,
    tmp_path,
    code,
    metric,
    old,
    new,
):
    original, current, baseline = recflow_snapshot
    derived = FaultInjector().inject(
        original,
        current,
        baseline,
        None,
        (Intervention(code, 5),),
        tmp_path / "derived",
    )
    for snapshot, expected in ((original, old), (derived, new)):
        result = snapshot.query(current, baseline, scope=None, metrics=(metric,))
        assert result["slices"][1]["value"] == expected


def test_conversion_delay_and_evidence_mask(ipinyou_snapshot, tmp_path):
    snapshot, current, baseline = ipinyou_snapshot
    for rule, expected in (("conversion_delay", 0), ("evidence_missing", None)):
        derived = FaultInjector().inject(
            snapshot,
            current,
            baseline,
            "3358",
            (Intervention(rule, 9),),
            tmp_path / "derived",
        )
        result = derived.query(
            current, baseline, scope="3358", metrics=("conversions",)
        )
        assert result["slices"][1]["value"] == expected


def test_policy_counterfactuals_are_observationally_indistinguishable(ipinyou_snapshot, tmp_path):
    snapshot, current, baseline = ipinyou_snapshot
    injector = FaultInjector()
    variants = {
        code: injector.inject(snapshot, current, baseline, "3358", (Intervention(code, 9),), tmp_path)
        for code in ("customer_policy", "automation", "indistinguishable_policy")
    }
    assert variants["customer_policy"].version == variants["automation"].version
    query = {"scope": "3358", "metrics": ("impressions", "win_rate"), "trace_limit": 12}
    opaque = variants["indistinguishable_policy"].query(current, baseline, **query)
    customer = variants["customer_policy"].query(current, baseline, **query)
    assert opaque["slices"] == customer["slices"]
    assert all("policy_adjustment_observed" not in trace for trace in opaque["traces"])
