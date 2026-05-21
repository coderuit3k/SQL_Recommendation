import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any


@dataclass
class TaxonomyDecision:
    route_id: str
    intent: str
    confidence: float
    strategy: str
    scores: Dict[str, float] = field(default_factory=dict)
    matched_signals: Dict[str, List[str]] = field(default_factory=dict)
    ambiguity: float = 0.0


class TaxonomyRouter:
    """
    Hardened taxonomy router with weighted signals, priors, ambiguity handling,
    confidence calibration, and rich telemetry.
    """

    def __init__(self) -> None:
        # SEARCH = inquiry/discovery intent (recommendations, suggestions, finding)
        self.search_signals: List[Tuple[str, float]] = [
            (r"\b(find|search|show|list|recommend|suggest|similar|discover|browse|looking for)\b", 1.9),
            (r"\b(movie|dvd|title|actor|genre|category|price|under|below|cheap|available|in stock)\b", 1.2),
            (r"\b(best seller|top picks|you may like|recommendation)\b", 1.0),
        ]

        # ANALYTIC = calculation/comparison intent (counting, totals, averages, extremes)
        self.analytic_signals: List[Tuple[str, float]] = [
            (r"\b(count|how many|how much|total|sum|average|avg|mean|median|min|max|highest|lowest|largest|smallest)\b", 2.1),
            (r"\b(revenue|sales|trend|compare|distribution|statistics|insight|percentage|ratio)\b", 1.7),
            (r"\b(group by|per\s+category|by\s+actor|over time|aggregate|breakdown)\b", 1.4),
        ]

        # Intent priors influence route score
        self.intent_prior = {
            "SEARCH": {"search": 1.4, "analytic": 0.6},
            "ANALYTIC": {"search": 0.6, "analytic": 1.4},
            "UNKNOWN": {"search": 1.0, "analytic": 1.0},
        }

        # Minimum margin to avoid unstable routing
        self.margin_threshold = 0.55

    @staticmethod
    def _collect_signal_hits(query: str, specs: List[Tuple[str, float]]) -> Tuple[float, List[str]]:
        score = 0.0
        matched: List[str] = []
        for pattern, weight in specs:
            found = re.findall(pattern, query, flags=re.IGNORECASE)
            if not found:
                continue
            # Count unique normalized matches to avoid overcounting repeated words
            normalized = {str(x).lower() if isinstance(x, str) else str(x).lower() for x in found}
            contrib = weight * min(3, len(normalized))
            score += contrib
            matched.append(pattern)
        return score, matched

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    def decide(self, user_query: str, intent: str) -> TaxonomyDecision:
        q = (user_query or "").strip().lower()
        normalized_intent = intent if intent in {"SEARCH", "ANALYTIC"} else "UNKNOWN"

        # Hard routing rule: explicit "find" requests should stay on SEARCH flow.
        if re.search(r"\bfind\b", q, flags=re.IGNORECASE):
            return TaxonomyDecision(
                route_id="search_recommendation",
                intent="SEARCH",
                confidence=0.92,
                strategy="hard-rule-find-implies-search",
                scores={
                    "search_raw": 0.0,
                    "analytic_raw": 0.0,
                    "search_weighted": 0.0,
                    "analytic_weighted": 0.0,
                    "margin": 1.0,
                },
                matched_signals={
                    "search": [r"\\bfind\\b"],
                    "analytic": [],
                },
                ambiguity=0.0,
            )

        search_raw, search_matches = self._collect_signal_hits(q, self.search_signals)
        analytic_raw, analytic_matches = self._collect_signal_hits(q, self.analytic_signals)

        priors = self.intent_prior[normalized_intent]
        search_score = search_raw * priors["search"]
        analytic_score = analytic_raw * priors["analytic"]

        # Small lexical complexity bonus for analytics
        token_count = len([t for t in re.split(r"\s+", q) if t])
        if token_count >= 10:
            analytic_score += 0.25

        margin = abs(search_score - analytic_score)
        ambiguity = 1.0 / (1.0 + margin)

        if analytic_score > search_score and (margin >= self.margin_threshold or normalized_intent == "ANALYTIC"):
            route_id = "analytic_sql"
            routed_intent = "ANALYTIC"
            strategy = "weighted-taxonomy-analytic"
            winner = analytic_score
            runner_up = search_score
        elif search_score >= analytic_score and (margin >= self.margin_threshold or normalized_intent == "SEARCH"):
            route_id = "search_recommendation"
            routed_intent = "SEARCH"
            strategy = "weighted-taxonomy-search"
            winner = search_score
            runner_up = analytic_score
        else:
            # Conflict: trust model intent if known, else default to search flow
            if normalized_intent == "ANALYTIC":
                route_id = "analytic_sql"
                routed_intent = "ANALYTIC"
                strategy = "conflict-resolved-by-intent"
                winner, runner_up = analytic_score, search_score
            else:
                route_id = "search_recommendation"
                routed_intent = "SEARCH"
                strategy = "conflict-fallback-search"
                winner, runner_up = search_score, analytic_score

        # Confidence from winner-runner gap + winner magnitude
        gap = max(0.0, winner - runner_up)
        confidence = 0.45 + 0.35 * self._sigmoid(gap) + 0.20 * self._sigmoid(winner)
        confidence = max(0.0, min(1.0, confidence))

        return TaxonomyDecision(
            route_id=route_id,
            intent=routed_intent,
            confidence=confidence,
            strategy=strategy,
            scores={
                "search_raw": round(search_raw, 4),
                "analytic_raw": round(analytic_raw, 4),
                "search_weighted": round(search_score, 4),
                "analytic_weighted": round(analytic_score, 4),
                "margin": round(margin, 4),
            },
            matched_signals={
                "search": search_matches,
                "analytic": analytic_matches,
            },
            ambiguity=round(ambiguity, 4),
        )

    @staticmethod
    def telemetry(decision: TaxonomyDecision) -> Dict[str, Any]:
        return {
            "route_id": decision.route_id,
            "intent": decision.intent,
            "route_confidence": round(decision.confidence, 4),
            "route_strategy": decision.strategy,
            "scores": decision.scores,
            "matched_signals": decision.matched_signals,
            "ambiguity": decision.ambiguity,
        }
