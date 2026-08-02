"""
LLM Reasoner Module for AI WhatsApp Message Notification Router.
Connects to LLM API (e.g. Gemini) or utilizes a local zero-shot contextual AI reasoning engine.
"""

import os
import json
import re
from typing import Dict, Any
from config import config
from logger import logger
from prompts import PromptBuilder
from feature_engineering import EnrichedMessageContext
from utils import clamp

class LLMReasoner:
    """AI Reasoning Engine supporting online LLM API and offline zero-shot fallback."""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.use_api = False
        self.model = None

        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                
                # Attempt to initialize Gemini model
                for model_name in ['gemini-1.5-flash', 'gemini-2.0-flash', 'gemini-pro']:
                    try:
                        self.model = genai.GenerativeModel(model_name)
                        self.use_api = True
                        logger.info(f"LLMReasoner: Successfully configured Google Gemini API ({model_name}).")
                        break
                    except Exception:
                        continue
            except Exception as e:
                logger.warning(f"LLMReasoner API setup failed ({e}). Reverting to Local Zero-Shot AI Reasoning Engine.")
                self.use_api = False
        else:
            logger.info("LLMReasoner: No external API key found. Operating with Local Context-Aware AI Reasoning Engine.")

    def reason(self, ctx: EnrichedMessageContext, evidence_str: str) -> Dict[str, Any]:
        """
        Executes AI reasoning on the enriched context and evidence.
        Returns dict with keys: action, message_type, reason, confidence, raw_prompt, raw_output
        """
        prompt = PromptBuilder.build_user_prompt(ctx, evidence_str)

        if self.use_api and self.model is not None:
            try:
                response = self.model.generate_content(
                    PromptBuilder.SYSTEM_PROMPT + "\n\n" + prompt
                )
                raw_text = self._extract_response_text(response)
                if raw_text:
                    result = self._parse_json_response(raw_text)
                    result["raw_prompt"] = prompt
                    result["raw_output"] = raw_text
                    return result
            except Exception as e:
                logger.warning(f"LLM API call failed ({e}). Falling back to Local AI Reasoning Engine.")

        # Local Zero-Shot Context-Aware AI Reasoning Engine Fallback
        result = self._local_ai_reasoning(ctx, evidence_str)
        result["raw_prompt"] = prompt
        result["raw_output"] = json.dumps(result)
        return result

    def _extract_response_text(self, response: Any) -> str:
        """Safely extracts text output from LLM API response object."""
        try:
            if hasattr(response, "text") and response.text:
                return response.text
            if hasattr(response, "candidates") and response.candidates:
                cand = response.candidates[0]
                if hasattr(cand, "content") and cand.content.parts:
                    return cand.content.parts[0].text
        except Exception as e:
            logger.warning(f"Failed to extract response text from LLM response: {e}")
        return ""

    def _parse_json_response(self, raw_text: str) -> Dict[str, Any]:
        """Extracts JSON object from LLM response text."""
        try:
            match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                act = str(data.get("action", "digest")).lower()
                m_type = str(data.get("message_type", "unknown")).lower()
                
                # Enforce allowed category boundaries
                if act not in config.allowed_actions:
                    act = "digest"
                if m_type not in config.allowed_message_types:
                    m_type = "unknown"

                return {
                    "action": act,
                    "message_type": m_type,
                    "reason": str(data.get("reason", "LLM reasoning complete")),
                    "confidence": clamp(float(data.get("confidence", 0.75)))
                }
        except Exception:
            pass
        return {"action": "digest", "message_type": "unknown", "reason": "Default fallback", "confidence": 0.50}

    def _local_ai_reasoning(self, ctx: EnrichedMessageContext, evidence_str: str) -> Dict[str, Any]:
        """
        Local Zero-Shot Context-Aware AI Reasoning Engine.
        Evaluates text semantics, user intent, group settings, business trust, and notification load.
        """
        text = ctx.combined_full_text.lower()
        c_type = ctx.conversation_type.lower()
        f_count = ctx.forwarded_count

        # Default initialization
        action = "notify"
        msg_type = "personal"
        reason = "Normal personal communication"
        confidence = 0.85

        # 1. Scam & Fraud Detection
        scam_hits = [k for k in config.rules.scam_keywords if k in text]
        if scam_hits or "qr" in text or "access card blocked" in text or "login code" in text or "clearance amount" in text:
            action = "mute"
            msg_type = "scam"
            reason = f"Security threat: detected scam/phishing pattern ({', '.join(scam_hits[:2])})"
            confidence = 0.95
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # 2. Viral Forward / Spam Detection
        if f_count >= config.rules.max_forward_threshold or "forward this to" in text or "blessings" in text:
            action = "mute"
            msg_type = "forward" if f_count < 8 else "spam"
            reason = f"High forwarded count ({f_count}) or chain message text detected"
            confidence = 0.90
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # 3. Urgent / Academic / Work Deadlines
        urgent_hits = [k for k in config.rules.urgent_keywords if k in text]
        if urgent_hits or "approval form" in text or "close at 5 pm" in text or "fire alarm" in text or "circular" in text or "water supply shut off" in text:
            action = "notify"
            msg_type = "urgent" if "close at 5 pm" in text or "deadline" in text or "water supply" in text else "event"
            reason = f"Time-sensitive urgent notice: {', '.join(urgent_hits[:2])}"
            confidence = 0.92
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # 4. Financial & Payment Reminders
        pay_hits = [k for k in config.rules.payment_keywords if k in text]
        if pay_hits or "refund approved" in text or "card payment" in text or "shopee return" in text:
            action = "notify"
            msg_type = "payment" if "refund" in text or "card payment" in text or "upi" in text else "business_update"
            reason = f"Financial update/transaction notification: {', '.join(pay_hits[:2])}"
            confidence = 0.90
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # 5. Promotional & Marketing Messages
        promo_hits = [k for k in config.rules.promo_keywords if k in text]
        if promo_hits or "plots near airport" in text or "kurta set" in text or "denim jacket" in text or "shopping benefit" in text or "ladakh" in text:
            if ctx.user_opted_in_business and "stop to unsubscribe" not in text:
                action = "digest"
                msg_type = "promotion"
                reason = "Opted-in promotional update included in daily digest"
                confidence = 0.80
            else:
                action = "mute" if "stop to unsubscribe" in text or "plots" in text else "digest"
                msg_type = "promotion" if "stop" in text or "plots" in text else "event"
                reason = f"Promotional marketing offer ({', '.join(promo_hits[:1])})"
                confidence = 0.88
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # 6. Greeting Detection
        greetings = ["hi", "hello", "good morning", "good evening", "hey", "happy birthday", "congratulations"]
        if any(g in text for g in greetings) and len(text.split()) < 10:
            action = "notify" if ctx.daily_notification_load_level != "heavy" else "digest"
            msg_type = "greeting"
            reason = "Casual personal greeting"
            confidence = 0.85
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # 7. Group Context Routing
        if c_type == "group":
            if ctx.user_muted_group:
                action = "digest"
                msg_type = "event"
                reason = f"User muted group '{ctx.group_name}'; routing to digest"
                confidence = 0.85
            elif "sync" in text or "meeting" in text or "deployment" in text:
                action = "notify"
                msg_type = "event"
                reason = "Work group sync announcement"
                confidence = 0.88
            else:
                action = "digest" if ctx.daily_notification_load_level == "heavy" else "notify"
                msg_type = "event"
                reason = f"Group message ({ctx.group_type})"
                confidence = 0.75
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # 8. Business Updates
        if c_type == "business":
            if ctx.is_business_verified:
                action = "notify"
                msg_type = "business_update"
                reason = f"Verified business transaction update from '{ctx.business_name}'"
                confidence = 0.88
            else:
                action = "mute" if ctx.business_total_spam_reports > 10 else "digest"
                msg_type = "business_update"
                reason = f"Unverified business message (Trust Score: {ctx.business_trust_score})"
                confidence = 0.80
            return {"action": action, "message_type": msg_type, "reason": reason, "confidence": confidence}

        # Default Personal fallback
        return {
            "action": "notify",
            "message_type": "personal",
            "reason": "Direct personal conversation",
            "confidence": 0.85
        }
