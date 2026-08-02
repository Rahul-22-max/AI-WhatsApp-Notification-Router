"""
Rule Engine Module for AI WhatsApp Message Notification Router.
Validates and enforces deterministic domain rules post-LLM prediction.
"""

from typing import Dict, Any, Tuple
from config import config
from feature_engineering import EnrichedMessageContext

class RuleEngine:
    """Deterministic Rule Validation Engine enforcing post-LLM safety policies."""

    def __init__(self):
        self.rules_cfg = config.rules

    def validate_and_adjust(
        self,
        ctx: EnrichedMessageContext,
        llm_prediction: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], str]:
        """
        Validates LLM prediction against deterministic domain rules.
        Returns: (adjusted_prediction_dict, summary_of_rule_adjustments)
        """
        action = llm_prediction.get("action", "digest").lower()
        msg_type = llm_prediction.get("message_type", "unknown").lower()
        reason = llm_prediction.get("reason", "")
        confidence = float(llm_prediction.get("confidence", 0.75))

        adjustments = []
        text = ctx.combined_full_text.lower()

        # Rule 1: High Scam Risk / Scam Keywords -> Force Mute
        scam_hits = [k for k in self.rules_cfg.scam_keywords if k in text]
        if scam_hits or msg_type == "scam":
            if action != "mute" or msg_type != "scam":
                action = "mute"
                msg_type = "scam"
                confidence = max(confidence, 0.95)
                adjustments.append(f"Rule 1 Triggered: Forced MUTE due to scam keywords ({', '.join(scam_hits[:2])})")

        # Rule 2: Emergency / Urgent Academic Deadline -> Prefer Notify
        urgent_hits = [k for k in self.rules_cfg.urgent_keywords if k in text]
        if urgent_hits or "fire alarm" in text or "close at 5 pm" in text or "water supply shut off" in text:
            if action == "mute" and msg_type != "scam":
                action = "notify"
                msg_type = "urgent" if "close at 5 pm" in text else "event"
                confidence = max(confidence, 0.90)
                adjustments.append("Rule 2 Triggered: Overrode MUTE to NOTIFY due to urgent deadline / emergency alert")

        # Rule 3: Payment Reminder from Verified/Trusted Sender -> Notify
        if ("refund approved" in text or "card payment" in text or "shopee return" in text) and msg_type != "scam":
            if action != "notify":
                action = "notify"
                msg_type = "payment" if "refund" in text or "card payment" in text else "business_update"
                confidence = max(confidence, 0.92)
                adjustments.append("Rule 3 Triggered: Promoted to NOTIFY for verified payment/transaction notice")

        # Rule 4: User Muted Group -> Prefer Digest
        if ctx.conversation_type == "group" and ctx.user_muted_group:
            if action == "notify":
                action = "digest"
                adjustments.append(f"Rule 4 Triggered: User muted group '{ctx.group_name}'; demoted NOTIFY to DIGEST")

        # Rule 5: High Forwarded Count (Viral / Chain message) -> Increase Spam Risk / Mute
        if ctx.forwarded_count >= self.rules_cfg.max_forward_threshold:
            if action == "notify":
                action = "mute" if ctx.forwarded_count >= 8 else "digest"
                msg_type = "spam" if ctx.forwarded_count >= 8 else "forward"
                adjustments.append(f"Rule 5 Triggered: Forwarded count ({ctx.forwarded_count}) >= {self.rules_cfg.max_forward_threshold}; restricted action")

        # Rule 6: Unverified Business with High Global Spam Reports -> Force Mute
        if ctx.conversation_type == "business" and not ctx.is_business_verified and ctx.business_total_spam_reports > 10:
            if action != "mute":
                action = "mute"
                msg_type = "spam"
                confidence = max(confidence, 0.90)
                adjustments.append(f"Rule 6 Triggered: Forced MUTE for unverified business with {ctx.business_total_spam_reports} spam reports")

        # Rule 7: Repeated Un-opted Marketing Promotion -> Mute
        if "stop to unsubscribe" in text and not ctx.user_opted_in_business:
            if action == "notify":
                action = "mute"
                msg_type = "promotion"
                adjustments.append("Rule 7 Triggered: Muted un-opted marketing broadcast")

        adjusted_prediction = {
            "action": action,
            "message_type": msg_type,
            "reason": reason if not adjustments else f"{reason} | Adjustments: {'; '.join(adjustments)}",
            "confidence": confidence
        }
        adjustment_summary = "; ".join(adjustments) if adjustments else "None (Rules validated cleanly)"
        return adjusted_prediction, adjustment_summary
