"""
System Configuration Module for AI WhatsApp Message Notification Router.
Defines paths, hyperparameters, rule thresholds, and evaluation constants.
"""

from dataclasses import dataclass, field
import os
from typing import List

@dataclass
class PathConfig:
    base_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir: str = os.path.join(base_dir, "dataset")
    media_dir: str = os.path.join(dataset_dir, "media")
    
    # CSV file paths
    messages_csv: str = os.path.join(dataset_dir, "messages.csv")
    sample_messages_csv: str = os.path.join(dataset_dir, "sample_messages.csv")
    users_csv: str = os.path.join(dataset_dir, "users.csv")
    groups_csv: str = os.path.join(dataset_dir, "groups.csv")
    group_members_csv: str = os.path.join(dataset_dir, "group_members.csv")
    business_accounts_csv: str = os.path.join(dataset_dir, "business_accounts.csv")
    user_business_history_csv: str = os.path.join(dataset_dir, "user_business_history.csv")
    message_history_csv: str = os.path.join(dataset_dir, "message_history.csv")
    message_events_csv: str = os.path.join(dataset_dir, "message_events.csv")
    images_csv: str = os.path.join(dataset_dir, "images.csv")
    voice_notes_csv: str = os.path.join(dataset_dir, "voice_notes.csv")
    daily_notification_summary_csv: str = os.path.join(dataset_dir, "daily_notification_summary.csv")
    
    # Output file paths
    output_csv: str = os.path.join(dataset_dir, "output.csv")
    root_output_csv: str = os.path.join(base_dir, "output.csv")
    log_file: str = os.path.join(base_dir, "log.txt")

@dataclass
class RetrievalConfig:
    top_k: int = 3
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    similarity_threshold: float = 0.40

@dataclass
class RuleConfig:
    scam_keywords: List[str] = field(default_factory=lambda: [
        "login code", "security verification", "access card blocked", "clearance amount",
        "pay immediately", "lottery", "prize", "otp", "account blocked", "click link to unlock"
    ])
    urgent_keywords: List[str] = field(default_factory=lambda: [
        "deadline", "close today", "5 pm", "immediately", "emergency", "fire alarm",
        "field trip", "circular", "approval form", "sync", "penalty list"
    ])
    payment_keywords: List[str] = field(default_factory=lambda: [
        "payment update", "banking", "refund approved", "wallet details", "shopee return",
        "upi transfer", "rs 11000", "receipt", "card payment"
    ])
    promo_keywords: List[str] = field(default_factory=lambda: [
        "stop to unsubscribe", "limited travel deal", "shopping benefit", "plots sale",
        "kurta set", "denim jacket", "50% off", "discount offer"
    ])
    max_forward_threshold: int = 5

@dataclass
class Config:
    paths: PathConfig = field(default_factory=PathConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    rules: RuleConfig = field(default_factory=RuleConfig)
    allowed_actions: List[str] = field(default_factory=lambda: ["notify", "digest", "mute"])
    allowed_message_types: List[str] = field(default_factory=lambda: [
        "personal", "urgent", "event", "payment", "business_update",
        "promotion", "greeting", "forward", "spam", "scam", "unknown"
    ])

# Global Singleton Config
config = Config()
