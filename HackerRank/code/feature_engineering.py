"""
Feature Engineering Module for AI WhatsApp Message Notification Router.
Joins datasets and builds structured contextual feature representations for messages.
"""

from dataclasses import dataclass
from typing import Dict
import pandas as pd
from utils import clean_text

@dataclass
class EnrichedMessageContext:
    """Rich structured context object combining all 10 context dimensions."""
    message_id: str
    user_id: str
    conversation_type: str
    group_id: str
    business_id: str
    sender_user_id: str
    created_at: str
    message_text: str
    media_type: str
    media_id: str
    forwarded_count: int
    
    # OCR & Speech
    ocr_text: str = ""
    voice_transcript: str = ""
    combined_full_text: str = ""

    # User context (users.csv)
    user_name: str = ""
    user_role: str = ""
    user_primary_lang: str = ""
    user_noise_tolerance: str = ""
    
    # Group context (groups.csv, group_members.csv)
    group_name: str = ""
    group_type: str = ""
    is_official_group: bool = False
    user_muted_group: bool = False
    group_notification_setting: str = ""

    # Business context (business_accounts.csv, user_business_history.csv)
    business_name: str = ""
    business_category: str = ""
    is_business_verified: bool = False
    business_trust_score: float = 0.50
    business_total_spam_reports: int = 0
    user_opted_in_business: bool = False
    user_business_open_rate: float = 0.0

    # User Historical Engagement (message_events.csv)
    user_past_opens: int = 0
    user_past_replies: int = 0
    user_past_mutes: int = 0
    user_past_reports: int = 0

    # Daily Notification Load (daily_notification_summary.csv)
    daily_notifications_received: int = 0
    daily_notification_load_level: str = "medium"

class FeatureEngineer:
    """Joins relational datasets to construct EnrichedMessageContext for each message."""

    def __init__(self, datasets: Dict[str, pd.DataFrame]):
        self.datasets = datasets
        self.users_df = datasets.get("users", pd.DataFrame())
        self.groups_df = datasets.get("groups", pd.DataFrame())
        self.group_members_df = datasets.get("group_members", pd.DataFrame())
        self.business_df = datasets.get("business_accounts", pd.DataFrame())
        self.user_biz_df = datasets.get("user_business_history", pd.DataFrame())
        self.events_df = datasets.get("message_events", pd.DataFrame())
        self.dns_df = datasets.get("daily_notification_summary", pd.DataFrame())

    def _safe_int(self, val: any, default: int = 0) -> int:
        """Safely parses float string or integer value."""
        try:
            if pd.isna(val) or val is None or val == "":
                return default
            return int(float(val))
        except (ValueError, TypeError):
            return default

    def _safe_float(self, val: any, default: float = 0.0) -> float:
        """Safely parses float value."""
        try:
            if pd.isna(val) or val is None or val == "":
                return default
            return float(val)
        except (ValueError, TypeError):
            return default

    def enrich_message(
        self,
        row: pd.Series,
        ocr_text: str = "",
        voice_transcript: str = ""
    ) -> EnrichedMessageContext:
        """Constructs an EnrichedMessageContext from a single message row."""
        
        m_id = clean_text(row.get("message_id"))
        u_id = clean_text(row.get("user_id"))
        c_type = clean_text(row.get("conversation_type")).lower()
        g_id = clean_text(row.get("group_id"))
        b_id = clean_text(row.get("business_id"))
        s_id = clean_text(row.get("sender_user_id"))
        created_at = clean_text(row.get("created_at"))
        msg_text = clean_text(row.get("message_text"))
        m_type = clean_text(row.get("media_type")).lower()
        media_id = clean_text(row.get("media_id"))
        f_count = self._safe_int(row.get("forwarded_count", 0))

        # Combine text signals
        full_text_components = [msg_text, ocr_text, voice_transcript]
        combined_full_text = " ".join([t for t in full_text_components if t]).strip()

        ctx = EnrichedMessageContext(
            message_id=m_id,
            user_id=u_id,
            conversation_type=c_type,
            group_id=g_id,
            business_id=b_id,
            sender_user_id=s_id,
            created_at=created_at,
            message_text=msg_text,
            media_type=m_type,
            media_id=media_id,
            forwarded_count=f_count,
            ocr_text=ocr_text,
            voice_transcript=voice_transcript,
            combined_full_text=combined_full_text
        )

        # Join User Profile
        if not self.users_df.empty and u_id:
            u_rows = self.users_df[self.users_df["user_id"] == u_id]
            if not u_rows.empty:
                u_row = u_rows.iloc[0]
                ctx.user_name = clean_text(u_row.get("user_name"))
                ctx.user_role = clean_text(u_row.get("role"))
                ctx.user_primary_lang = clean_text(u_row.get("primary_language"))
                ctx.user_noise_tolerance = clean_text(u_row.get("noise_tolerance", "medium"))

        # Join Group Details & Preferences
        if c_type == "group" and g_id:
            if not self.groups_df.empty:
                g_rows = self.groups_df[self.groups_df["group_id"] == g_id]
                if not g_rows.empty:
                    g_row = g_rows.iloc[0]
                    ctx.group_name = clean_text(g_row.get("group_name"))
                    ctx.group_type = clean_text(g_row.get("group_type"))
                    ctx.is_official_group = bool(g_row.get("is_official", False))

            if not self.group_members_df.empty and u_id:
                gm_rows = self.group_members_df[
                    (self.group_members_df["group_id"] == g_id) & 
                    (self.group_members_df["user_id"] == u_id)
                ]
                if not gm_rows.empty:
                    gm_row = gm_rows.iloc[0]
                    ctx.user_muted_group = bool(gm_row.get("is_muted_by_user", False))
                    ctx.group_notification_setting = clean_text(gm_row.get("notification_setting"))

        # Join Business Profile & User Business Relationship
        if c_type == "business" and b_id:
            if not self.business_df.empty:
                b_rows = self.business_df[self.business_df["business_id"] == b_id]
                if not b_rows.empty:
                    b_row = b_rows.iloc[0]
                    ctx.business_name = clean_text(b_row.get("business_name"))
                    ctx.business_category = clean_text(b_row.get("category"))
                    ctx.is_business_verified = bool(b_row.get("is_verified", False))
                    ctx.business_trust_score = self._safe_float(b_row.get("trust_score"), 0.50)
                    ctx.business_total_spam_reports = self._safe_int(b_row.get("total_spam_reports"), 0)

            if not self.user_biz_df.empty and u_id:
                ub_rows = self.user_biz_df[
                    (self.user_biz_df["user_id"] == u_id) & 
                    (self.user_biz_df["business_id"] == b_id)
                ]
                if not ub_rows.empty:
                    ub_row = ub_rows.iloc[0]
                    ctx.user_opted_in_business = bool(ub_row.get("is_opted_in", False))
                    ctx.user_business_open_rate = self._safe_float(ub_row.get("open_rate"), 0.0)

        # Join User Historical Events
        if not self.events_df.empty and u_id:
            u_events = self.events_df[self.events_df["user_id"] == u_id]
            if not u_events.empty:
                ctx.user_past_opens = len(u_events[u_events["event_type"] == "open"])
                ctx.user_past_replies = len(u_events[u_events["event_type"] == "reply"])
                ctx.user_past_mutes = len(u_events[u_events["event_type"] == "mute"])
                ctx.user_past_reports = len(u_events[u_events["event_type"] == "report"])

        # Join Daily Notification Load
        if not self.dns_df.empty and u_id:
            dns_rows = self.dns_df[self.dns_df["user_id"] == u_id]
            if not dns_rows.empty:
                dns_row = dns_rows.iloc[0]
                ctx.daily_notifications_received = self._safe_int(dns_row.get("total_received"), 0)
                ctx.daily_notification_load_level = clean_text(dns_row.get("load_level", "medium"))

        return ctx
