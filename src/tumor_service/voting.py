"""Voting logic for aggregating predictions across multiple models."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from . import config
from .schemas import ModelPrediction, VotingDecision


class VoteStats:
    """Helper structure to track votes and confidences."""

    def __init__(self, class_id: int, class_name: str):
        self.class_id = class_id
        self.class_name = class_name
        self.count = 0
        self.total_confidence = 0.0

    def register(self, confidence: float) -> None:
        self.count += 1
        self.total_confidence += confidence


def voting_result(predictions: List[ModelPrediction]) -> VotingDecision:
    """Perform majority vote with confidence-based tie-breaking."""
    stats: Dict[int, VoteStats] = {}

    for prediction in predictions:
        top = prediction.top_detection
        if top is None:
            continue
        stats.setdefault(top.class_id, VoteStats(top.class_id, top.class_name)).register(top.confidence)

    if not stats:
        return VotingDecision(
            reason="No detections produced by any model",
            agreement=0,
            votes={},
            max_confidence=len(predictions),
        )

    # Prepare mapping for response readability
    votes_summary = {s.class_name: s.count for s in stats.values()}

    # Determine winner by majority vote
    sorted_stats = sorted(
        stats.values(),
        key=lambda s: (s.count, s.total_confidence),
        reverse=True,
    )
    winner = sorted_stats[0]

    if winner.count < config.VOTE_REQUIRED_MATCHES:
        return VotingDecision(
            final_class_id=None,
            final_class_name=None,
            confidence=None,
            agreement=winner.count,
            votes=votes_summary,
            reason=(
                "Consensus not reached: "
                f"required {config.VOTE_REQUIRED_MATCHES} agreeing models, "
                f"highest agreement {winner.count}."
            ),
            max_confidence=len(predictions),
        )

    needs_tiebreak = len(sorted_stats) > 1 and sorted_stats[1].count == winner.count
    if needs_tiebreak:
        tied = [s for s in sorted_stats if s.count == winner.count]
        tied_sorted = sorted(tied, key=lambda s: (s.total_confidence, -s.class_id), reverse=True)
        winner = tied_sorted[0]
        if len(tied_sorted) > 1 and tied_sorted[1].total_confidence == winner.total_confidence:
            reason = "Tie persisted after confidence tiebreak; lowest class id selected."
        else:
            reason = "Tie resolved using total confidence tiebreak."
    else:
        reason = None

    return VotingDecision(
        final_class_id=winner.class_id,
        final_class_name=winner.class_name,
        confidence=round(winner.total_confidence, 3),
        agreement=winner.count,
        votes=votes_summary,
        reason=reason,
        max_confidence=len(predictions),
    )
