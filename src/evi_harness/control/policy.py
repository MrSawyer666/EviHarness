from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, Sequence

from evi_harness.config import BudgetTierConfig
from evi_harness.schemas import ControlDecision, Passage
from evi_harness.telemetry import StageTimer


class System1Scorer(Protocol):
    """Protocol compatible with EvoScientist/SearchJev JEVPredictor or calibrated API scorer."""

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        """Return calibrated probability p in [0, 1] that passages suffice to answer question."""
        ...


class BaseStopController(ABC):
    name: str = "base"

    @abstractmethod
    def decide(
        self,
        *,
        question: str,
        turn_idx: int,
        tier: BudgetTierConfig,
        delivered_passages: Sequence[Passage],
        novelty_ratio: float,
        subgoal_coverage: float,
        did_search: bool = True,
    ) -> ControlDecision:
        """Decide whether to stop, continue, redirect, or escalate to System-2."""


class HeuristicStagnationController(BaseStopController):
    """Strong Baseline B2 inspired by RAAC (arXiv:2608.15191).

    Monitors consecutive low-novelty retrieval turns (reasoning stagnation)
    without requiring any extra LLM call.
    """

    name = "b2_heuristic_stagnation"

    def __init__(
        self,
        min_novelty: float = 0.20,
        stagnation_patience: int = 2,
    ) -> None:
        self.min_novelty = min_novelty
        self.stagnation_patience = stagnation_patience
        self._low_novelty_streak = 0

    def reset(self) -> None:
        self._low_novelty_streak = 0

    def decide(
        self,
        *,
        question: str,
        turn_idx: int,
        tier: BudgetTierConfig,
        delivered_passages: Sequence[Passage],
        novelty_ratio: float,
        subgoal_coverage: float,
        did_search: bool = True,
    ) -> ControlDecision:
        timer = StageTimer()
        with timer.measure():
            if turn_idx >= tier.max_turns:
                decision = ControlDecision(
                    action="stop",
                    reason=f"Reached tier max_turns={tier.max_turns}.",
                    novelty_ratio=round(novelty_ratio, 4),
                    subgoal_coverage=round(subgoal_coverage, 4),
                )
            else:
                if did_search:
                    if novelty_ratio < self.min_novelty:
                        self._low_novelty_streak += 1
                    else:
                        self._low_novelty_streak = 0

                if did_search and self._low_novelty_streak >= self.stagnation_patience:
                    action = (
                        "stop"
                        if subgoal_coverage >= 1.0 or not tier.require_all_subgoals_covered
                        else "redirect"
                    )
                    decision = ControlDecision(
                        action=action,
                        reason=(
                            f"Stagnation detected ({self._low_novelty_streak} consecutive turns "
                            f"with novelty={novelty_ratio:.2f} < {self.min_novelty:.2f})."
                        ),
                        novelty_ratio=round(novelty_ratio, 4),
                        subgoal_coverage=round(subgoal_coverage, 4),
                    )
                else:
                    decision = ControlDecision(
                        action="continue",
                        reason=f"Active exploration (novelty={novelty_ratio:.2f}).",
                        novelty_ratio=round(novelty_ratio, 4),
                        subgoal_coverage=round(subgoal_coverage, 4),
                    )
        decision.latency_ms = round(timer.elapsed_ms, 3)
        return decision


class CalibratedBudgetRouter(BaseStopController):
    """Three-zone calibrated System-1 / System-2 budget router.

    Combines SearchJev-style calibrated sufficiency probability with:
    1. Tier-specific thresholds (fast / balanced / deep).
    2. Hard programmatic subgoal-coverage guard (blocks premature stop when
       explicit constraints remain uncovered).
    3. Gray-zone escalation to System-2 only when S1 is genuinely uncertain.
    """

    name = "calibrated_s1_s2_router"

    def __init__(
        self,
        scorer: System1Scorer,
        *,
        stagnation_min_novelty: float = 0.12,
        stagnation_patience: int = 2,
        min_turn_for_stagnation_stop: int = 4,
    ) -> None:
        self.scorer = scorer
        self.stagnation_min_novelty = stagnation_min_novelty
        self.stagnation_patience = stagnation_patience
        self.min_turn_for_stagnation_stop = min_turn_for_stagnation_stop
        self._low_novelty_streak = 0

    def reset(self) -> None:
        self._low_novelty_streak = 0

    def decide(
        self,
        *,
        question: str,
        turn_idx: int,
        tier: BudgetTierConfig,
        delivered_passages: Sequence[Passage],
        novelty_ratio: float,
        subgoal_coverage: float,
        did_search: bool = True,
    ) -> ControlDecision:
        timer = StageTimer()
        with timer.measure():
            # Only track retrieval stagnation on turns that actually issued a search!
            if did_search:
                if novelty_ratio < self.stagnation_min_novelty:
                    self._low_novelty_streak += 1
                else:
                    self._low_novelty_streak = 0

            if turn_idx >= tier.max_turns:
                decision = ControlDecision(
                    action="stop",
                    reason=f"Budget ceiling reached (turn={turn_idx}/{tier.max_turns}).",
                    novelty_ratio=round(novelty_ratio, 4),
                    subgoal_coverage=round(subgoal_coverage, 4),
                )
            else:
                prob = float(self.scorer.score_sufficiency(question, delivered_passages))
                prob = min(1.0, max(0.0, prob))
                p_tok, c_tok, usd = getattr(self.scorer, "last_usage", (0, 0, 0.0))
                tier_tag = getattr(self.scorer, "last_tier_used", "s1")

                # 1. High-confidence sufficiency stop (guarded by programmatic subgoal coverage)
                if prob >= tier.s1_stop_threshold:
                    if tier.require_all_subgoals_covered and subgoal_coverage < 1.0:
                        decision = ControlDecision(
                            action="continue",
                            reason=(
                                f"[{tier_tag}] S1 high confidence ({prob:.3f} >= {tier.s1_stop_threshold:.2f}) "
                                f"blocked by uncovered subgoals (coverage={subgoal_coverage:.2f})."
                            ),
                            s1_confidence=round(prob, 4),
                            novelty_ratio=round(novelty_ratio, 4),
                            subgoal_coverage=round(subgoal_coverage, 4),
                            escalated_to_s2=False,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            estimated_usd=usd,
                        )
                    else:
                        decision = ControlDecision(
                            action="stop",
                            reason=(
                                f"[{tier_tag}] S1 calibrated sufficiency stop "
                                f"({prob:.3f} >= {tier.s1_stop_threshold:.2f}, coverage={subgoal_coverage:.2f})."
                            ),
                            s1_confidence=round(prob, 4),
                            novelty_ratio=round(novelty_ratio, 4),
                            subgoal_coverage=round(subgoal_coverage, 4),
                            escalated_to_s2=False,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            estimated_usd=usd,
                        )
                # 2. Calibrated stagnation exit: ONLY on search turns with repeated low novelty AND weak S1
                elif (
                    did_search
                    and turn_idx >= self.min_turn_for_stagnation_stop
                    and self._low_novelty_streak >= self.stagnation_patience
                    and prob <= tier.s1_continue_threshold
                ):
                    decision = ControlDecision(
                        action="stop",
                        reason=(
                            f"[{tier_tag}] Calibrated stagnation exit (streak={self._low_novelty_streak}, "
                            f"novelty={novelty_ratio:.2f}, s1={prob:.3f})."
                        ),
                        s1_confidence=round(prob, 4),
                        novelty_ratio=round(novelty_ratio, 4),
                        subgoal_coverage=round(subgoal_coverage, 4),
                        escalated_to_s2=False,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        estimated_usd=usd,
                    )
                elif prob <= tier.s1_continue_threshold:
                    decision = ControlDecision(
                        action="continue",
                        reason=(
                            f"[{tier_tag}] S1 low sufficiency ({prob:.3f} <= {tier.s1_continue_threshold:.2f}); "
                            "continuing search without S2 escalation."
                        ),
                        s1_confidence=round(prob, 4),
                        novelty_ratio=round(novelty_ratio, 4),
                        subgoal_coverage=round(subgoal_coverage, 4),
                        escalated_to_s2=False,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        estimated_usd=usd,
                    )
                else:
                    decision = ControlDecision(
                        action="escalate_s2",
                        reason=(
                            f"[{tier_tag}] S1 uncertain ({tier.s1_continue_threshold:.2f} < {prob:.3f} < "
                            f"{tier.s1_stop_threshold:.2f}); escalating to System-2."
                        ),
                        s1_confidence=round(prob, 4),
                        novelty_ratio=round(novelty_ratio, 4),
                        subgoal_coverage=round(subgoal_coverage, 4),
                        escalated_to_s2=True,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        estimated_usd=usd,
                    )
        decision.latency_ms = round(timer.elapsed_ms, 3)
        return decision
