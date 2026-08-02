"""
Confidence Scorer Module for AI WhatsApp Message Notification Router.
Calculates normalized multi-factor confidence scores in range [0.0, 1.0].
"""

from feature_engineering import EnrichedMessageContext
from utils import clamp

class ConfidenceScorer:
    """Calculates normalized confidence from multiple evidence and reasoning signals."""

    @staticmethod
    def calculate_confidence(
        llm_certainty: float,
        evidence_sim_score: float,
        rule_summary: str,
        ctx: EnrichedMessageContext
    ) -> float:
        """
        Combines 4 signals into a normalized confidence score [0.0, 1.0]:
        1. LLM Certainty (weight: 0.40)
        2. Evidence Similarity (weight: 0.25)
        3. Rule Agreement (weight: 0.20)
        4. Historical Consistency (weight: 0.15)
        """
        # Signal 1: Base LLM Certainty
        c_llm = clamp(llm_certainty)

        # Signal 2: Evidence Similarity (if no evidence, neutral 0.60)
        c_evid = clamp(evidence_sim_score) if evidence_sim_score > 0 else 0.60

        # Signal 3: Rule Agreement (higher if clean validation)
        c_rule = 0.95 if "None" in rule_summary else 0.85

        # Signal 4: Historical Consistency
        # High user engagement or verified status increases consistency
        if ctx.is_business_verified or ctx.user_past_opens > 5 or ctx.user_muted_group:
            c_hist = 0.90
        else:
            c_hist = 0.75

        # Weighted combination
        final_conf = (0.40 * c_llm) + (0.25 * c_evid) + (0.20 * c_rule) + (0.15 * c_hist)
        
        # Round to 2 decimal places and clamp
        return clamp(round(final_conf, 2), 0.0, 1.0)
