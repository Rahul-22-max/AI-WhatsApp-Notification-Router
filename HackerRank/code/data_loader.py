"""
Data Loader Module for AI WhatsApp Message Notification Router.
Loads, validates, and reports schemas for all 12 dataset CSV files.
"""

import os
from typing import Dict, List, Tuple
import pandas as pd
from config import config
from logger import logger

EXPECTED_SCHEMAS: Dict[str, List[str]] = {
    "messages": ["message_id", "user_id", "conversation_type", "group_id", "business_id", "sender_user_id", "created_at", "message_text", "media_type", "media_id", "forwarded_count"],
    "sample_messages": ["message_id", "user_id", "conversation_type", "sender_id", "message_text", "action", "message_type", "created_at"],
    "users": ["user_id", "user_name", "role", "primary_language", "noise_tolerance", "notification_mode", "vip_contacts", "preferred_active_hours"],
    "groups": ["group_id", "group_name", "group_type", "description", "is_official", "default_priority"],
    "group_members": ["group_id", "user_id", "member_role", "is_muted_by_user", "notification_setting", "joined_at"],
    "business_accounts": ["business_id", "business_name", "category", "is_verified", "trust_score", "total_spam_reports"],
    "user_business_history": ["user_id", "business_id", "interaction_count", "is_opted_in", "open_rate", "user_spam_reports", "last_interaction"],
    "message_history": ["message_id", "user_id", "conversation_type", "sender_id", "message_text", "action", "message_type", "created_at"],
    "message_events": ["message_id", "user_id", "event_type", "timestamp"],
    "images": ["media_id", "image_path", "ocr_extracted_text", "detected_labels", "poster_category"],
    "voice_notes": ["media_id", "audio_path", "duration_seconds", "transcript", "speaker_id"],
    "daily_notification_summary": ["user_id", "date", "total_received", "notify_count", "digest_count", "mute_count", "load_level"],
}

class DataLoader:
    """Modular data loader reading and validating all CSV datasets into DataFrames."""

    def __init__(self, path_cfg=None):
        self.paths = path_cfg or config.paths
        self.datasets: Dict[str, pd.DataFrame] = {}
        self.schema_report: List[Tuple[str, bool, str]] = []

    def validate_schema(self, dataset_name: str, df: pd.DataFrame) -> Tuple[bool, str]:
        """Validates columns of a DataFrame against EXPECTED_SCHEMAS."""
        expected_cols = EXPECTED_SCHEMAS.get(dataset_name, [])
        if not expected_cols:
            return True, "No schema specification required"

        missing_cols = [col for col in expected_cols if col not in df.columns]
        if missing_cols:
            return False, f"Missing required columns: {missing_cols}"
        return True, "Schema valid"

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Loads and validates all CSV files defined in PathConfig."""
        logger.info("Loading and validating all 12 dataset CSV files...")

        dataset_map = {
            "messages": self.paths.messages_csv,
            "sample_messages": self.paths.sample_messages_csv,
            "users": self.paths.users_csv,
            "groups": self.paths.groups_csv,
            "group_members": self.paths.group_members_csv,
            "business_accounts": self.paths.business_accounts_csv,
            "user_business_history": self.paths.user_business_history_csv,
            "message_history": self.paths.message_history_csv,
            "message_events": self.paths.message_events_csv,
            "images": self.paths.images_csv,
            "voice_notes": self.paths.voice_notes_csv,
            "daily_notification_summary": self.paths.daily_notification_summary_csv,
        }

        for name, path in dataset_map.items():
            if os.path.exists(path):
                df = pd.read_csv(path)
                str_cols = df.select_dtypes(include=['object']).columns
                df[str_cols] = df[str_cols].fillna("")
                
                is_valid, msg = self.validate_schema(name, df)
                self.schema_report.append((name, is_valid, msg))
                self.datasets[name] = df
                
                status_str = "[VALID]" if is_valid else "[INVALID SCHEMA]"
                logger.info(f"Loaded '{name}': {len(df)} rows {status_str} from {os.path.basename(path)}")
            else:
                logger.warning(f"File missing: {path}. Creating empty DataFrame.")
                self.schema_report.append((name, False, "File missing"))
                self.datasets[name] = pd.DataFrame()

        self._validate_messages()
        return self.datasets

    def _validate_messages(self):
        """Ensures messages DataFrame contains expected numeric types."""
        df = self.datasets.get("messages")
        if df is None or df.empty:
            raise ValueError("messages.csv is missing or empty!")

        # Fill forward_count nulls with 0
        df['forwarded_count'] = pd.to_numeric(df['forwarded_count'], errors='coerce').fillna(0).astype(int)
        self.datasets["messages"] = df

    def print_schema_summary(self):
        """Prints a schema validation report for all datasets."""
        print("\n==========================================")
        print("    DATASET CSV SCHEMA VALIDATION REPORT  ")
        print("==========================================")
        for name, is_valid, msg in self.schema_report:
            status = "OK" if is_valid else "FAILED"
            print(f"  {name:30s} -> [{status}] {msg}")
        print("==========================================\n")

if __name__ == "__main__":
    dl = DataLoader()
    data = dl.load_all()
    dl.print_schema_summary()
