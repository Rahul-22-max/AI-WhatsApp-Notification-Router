"""
Prompt Template Generator for AI WhatsApp Message Notification Router.
Formats structured context into complete LLM prompt strings.
"""

from feature_engineering import EnrichedMessageContext

class PromptBuilder:
    """Constructs structured, highly personalized LLM prompts."""

    SYSTEM_PROMPT = """You are a Senior AI WhatsApp Notification Router.
Your objective is to decide one of three ACTIONS:
- notify: Deliver notification immediately to the user.
- digest: Group into a daily/periodic notification digest.
- mute: Silently suppress notification completely.

And identify the exact MESSAGE_TYPE from:
- personal, urgent, event, payment, business_update, promotion, greeting, forward, spam, scam, unknown.

Analyze the structured context thoroughly (User Profile, Business Status, Group Settings, Multimodal Text, Forward Count, Historical Engagement, Notification Load, Evidence).
Return your response in strict JSON format with keys:
"action", "message_type", "reason", "confidence" (0.0 to 1.0).
"""

    @staticmethod
    def build_user_prompt(ctx: EnrichedMessageContext, evidence_str: str) -> str:
        """Formats an EnrichedMessageContext into a user prompt string."""
        prompt = f"""
MESSAGE TO ROUTE:
Message ID: {ctx.message_id}
Conversation Type: {ctx.conversation_type}
Sender User ID: {ctx.sender_user_id}
Created At: {ctx.created_at}
Forwarded Count: {ctx.forwarded_count}
Primary Text: "{ctx.message_text}"
OCR Image Text: "{ctx.ocr_text}"
Voice Note Transcript: "{ctx.voice_transcript}"
Combined Full Text: "{ctx.combined_full_text}"

USER CONTEXT:
User ID: {ctx.user_id} ({ctx.user_name})
Role: {ctx.user_role}
Language: {ctx.user_primary_lang}
Noise Tolerance: {ctx.user_noise_tolerance}
Daily Notifications Received Today: {ctx.daily_notifications_received} (Load Level: {ctx.daily_notification_load_level})
Historical User Activity: Opens={ctx.user_past_opens}, Replies={ctx.user_past_replies}, Mutes={ctx.user_past_mutes}, Reports={ctx.user_past_reports}

GROUP CONTEXT (if applicable):
Group ID: {ctx.group_id} ({ctx.group_name})
Group Type: {ctx.group_type} (Official: {ctx.is_official_group})
User Group Setting: Muted={ctx.user_muted_group}, Mode={ctx.group_notification_setting}

BUSINESS CONTEXT (if applicable):
Business ID: {ctx.business_id} ({ctx.business_name})
Category: {ctx.business_category}
Is Verified: {ctx.is_business_verified}
Global Trust Score: {ctx.business_trust_score} (Global Spam Reports: {ctx.business_total_spam_reports})
User Opted In: {ctx.user_opted_in_business} (User Open Rate: {ctx.user_business_open_rate})

HISTORICAL SIMILAR EVIDENCE MESSAGES:
Retrieved Top-3 Evidence Message IDs: {evidence_str}

Evaluate and return JSON:
{{
  "action": "<notify|digest|mute>",
  "message_type": "<personal|urgent|event|payment|business_update|promotion|greeting|forward|spam|scam|unknown>",
  "reason": "<clear concise explanation>",
  "confidence": <float between 0.0 and 1.0>
}}
"""
        return prompt.strip()
