from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from ..datasets import DatasetSnapshot, ObservationWindow
from ..datasets.recflow import FEEDBACK


@dataclass(frozen=True)
class Intervention:
    code: str
    seed: int
    fraction: float = 0.45


class FaultInjector:
    def inject(
        self,
        snapshot: DatasetSnapshot,
        current: ObservationWindow,
        baseline: ObservationWindow,
        scope: str | None,
        rules: tuple[Intervention, ...],
        destination,
    ) -> DatasetSnapshot:
        parts = list(snapshot._frames(current, scope, max_rows=600_000))
        if not parts:
            raise ValueError("No observations in the intervention window")
        frame = pd.concat(parts, ignore_index=True)
        masked = []
        for rule in rules:
            if rule.code == "evidence_missing":
                masked.extend((*snapshot.reader.METRICS, "link_traces"))
                continue
            frame = self._apply(frame, rule, current.end)
        if frame.empty:
            raise ValueError("Intervention removed the entire observation window")
        return snapshot._derive(
            destination,
            (frame, *snapshot._frames(baseline, scope, max_rows=600_000)),
            masked=tuple(masked),
        )

    def _apply(
        self, frame: pd.DataFrame, rule: Intervention, end: datetime
    ) -> pd.DataFrame:
        code = rule.code
        if not (0 < rule.fraction < 1):
            raise ValueError(
                "Intervention fraction must be strictly between zero and one"
            )
        if code == "candidate_coverage":
            eligible = self._dominant(frame, "category") & frame["observed_candidate"]
        elif code == "coarse_ranking":
            eligible = frame["coarse_neg"] & ~frame["realshow"]
        elif code == "fine_ranking":
            eligible = frame["rank_pos"]
        elif code == "reranking":
            eligible = frame["rerank_pos"] & frame["realshow"]
        elif code == "traffic_mix":
            eligible = self._dominant(frame, "region")
        elif code == "bidding":
            eligible = frame["bid"] & frame["impression"] & (frame["paying_price"] > 0)
        elif code in {"customer_policy", "automation", "indistinguishable_policy"}:
            eligible = frame["impression"]
        elif code == "click_loss":
            eligible = frame["impression"] & frame["click"]
        elif code == "conversion_delay":
            eligible = frame["conversion"] & (frame["conversion_visible_at"] < end)
        else:
            raise ValueError(f"Unknown intervention {code}")
        candidates = frame.index[eligible].to_numpy()
        if not len(candidates):
            raise ValueError(f"No applicable observations for {code}")
        rng = np.random.default_rng(rule.seed)
        picked = rng.choice(
            candidates, max(1, int(len(candidates) * rule.fraction)), replace=False
        )
        result = frame.copy()
        if code in {"candidate_coverage", "coarse_ranking", "traffic_mix"}:
            result = result.drop(picked)
        elif code in {"fine_ranking", "reranking"}:
            columns = (
                ("rank_pos", "rerank_pos", "realshow")
                if code == "fine_ranking"
                else (
                    "rerank_pos",
                    "realshow",
                )
            )
            result.loc[picked, [*columns, "exposure_source"]] = False
            result.loc[
                picked, "rank_neg" if code == "fine_ranking" else "rerank_neg"
            ] = True
            if code == "fine_ranking":
                result.loc[picked, "rerank_neg"] = False
            result.loc[picked, list(FEEDBACK)] = pd.NA
        elif code in {
            "bidding",
            "customer_policy",
            "automation",
            "indistinguishable_policy",
        }:
            result.loc[picked, ["impression", "click", "conversion"]] = False
            result.loc[picked, "conversion_visible_at"] = pd.NaT
            if code == "bidding":
                result.loc[picked, "bid_price"] = (
                    result.loc[picked, ["bid_price", "paying_price"]].min(axis=1) - 1
                ).clip(lower=0)
            else:
                result.loc[picked, "bid"] = False
                if code != "indistinguishable_policy":
                    result.loc[picked, "policy_signal"] = True
            result.loc[picked, "paying_price"] = 0
        elif code == "click_loss":
            result.loc[picked, "click"] = False
        else:
            result.loc[picked, "conversion_visible_at"] = end + pd.Timedelta(days=1)
        if result.equals(frame):
            raise ValueError(
                f"Intervention {code} did not change the underlying observations"
            )
        if "conversion" in result and (
            ((result["click"] | result["conversion"]) & ~result["impression"]).any()
            or ((result["paying_price"] > 0) & ~result["impression"]).any()
        ):
            raise ValueError("Intervention broke auction-to-outcome associations")
        if (
            "realshow" in result
            and (result["realshow"] != result["exposure_source"]).any()
        ):
            raise ValueError("Intervention broke exposure associations")
        return result

    @staticmethod
    def _dominant(frame: pd.DataFrame, dimension: str):
        sizes = frame[dimension].value_counts()
        if len(sizes) < 2:
            return frame[dimension].isna() & False
        return frame[dimension] == sizes.index[0]
