"""
Classifier Pipeline Module for AI WhatsApp Message Notification Router.
Orchestrates context fusion, AI reasoning, and rule engine validation.
"""

from typing import Dict, Any, Tuple
from feature_engineering import EnrichedMessageContext
from llm_reasoner import LLMReasoner
from rule_engine import RuleEngine

class HybridNotificationClassifier:
    """Main classification orchestrator combining AI reasoning and deterministic rules."""

    def __init__(self):
        self.reasoner = LLMReasoner()
        self.rule_engine = RuleEngine()

    def classify_message(
        self,
        ctx: EnrichedMessageContext,
        evidence_str: str
    ) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
        """
        Runs reasoning pipeline:
        1. Executes AI Reasoning Engine (LLM or Zero-Shot Context Engine)
        2. Executes Rule Engine validation
        Returns: (final_prediction_dict, rule_adjustments_summary, llm_raw_prediction)
        """
        # Step 1: AI Reasoning
        llm_pred = self.reasoner.reason(ctx, evidence_str)

        # Step 2: Rule Engine Adjustments
        final_pred, rule_summary = self.rule_engine.validate_and_adjust(ctx, llm_pred)

        return final_pred, rule_summary, llm_pred
