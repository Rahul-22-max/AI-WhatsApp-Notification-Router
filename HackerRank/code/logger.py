"""
Logging Framework for AI WhatsApp Message Notification Router.
Logs OCR output, Voice transcription, Retrieved evidence, Prompt, LLM output, Rule adjustments, and Final prediction.
"""

import logging
import os
import sys
from typing import Optional
from config import config

class SystemLogger:
    """Production logger writing formatted output to console and file."""
    
    def __init__(self, log_file_path: Optional[str] = None):
        self.log_file = log_file_path or config.paths.log_file
        
        # Reset log file
        with open(self.log_file, "w", encoding="utf-8") as f:
            f.write("=== AI WhatsApp Message Notification Router Log ===\n\n")

        self.logger = logging.getLogger("NotificationRouter")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()

        # Console handler
        c_handler = logging.StreamHandler(sys.stdout)
        c_format = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', '%Y-%m-%d %H:%M:%S')
        c_handler.setFormatter(c_format)
        self.logger.addHandler(c_handler)

        # File handler
        f_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        f_format = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', '%Y-%m-%d %H:%M:%S')
        f_handler.setFormatter(f_format)
        self.logger.addHandler(f_handler)

    def info(self, msg: str):
        self.logger.info(msg)

    def warning(self, msg: str):
        self.logger.warning(msg)

    def error(self, msg: str):
        self.logger.error(msg)

    def log_message_routing(
        self,
        message_id: str,
        message_text: str,
        ocr_text: Optional[str],
        voice_transcript: Optional[str],
        retrieved_evidence: str,
        prompt: str,
        llm_output: dict,
        rule_adjustments: str,
        final_prediction: dict
    ):
        """Logs comprehensive decision trace for a single message."""
        log_entry = (
            f"==========================================================\n"
            f"MESSAGE ID: {message_id}\n"
            f"Text: {message_text}\n"
            f"OCR Output: {ocr_text or 'N/A'}\n"
            f"Voice Transcript: {voice_transcript or 'N/A'}\n"
            f"Retrieved Evidence IDs: {retrieved_evidence}\n"
            f"--- PROMPT ---\n{prompt[:300]}...\n"
            f"--- LLM OUTPUT ---\n{llm_output}\n"
            f"--- RULE ADJUSTMENTS ---\n{rule_adjustments}\n"
            f"--- FINAL PREDICTION ---\n"
            f"Action: {final_prediction.get('action')}\n"
            f"Type: {final_prediction.get('message_type')}\n"
            f"Confidence: {final_prediction.get('confidence'):.3f}\n"
            f"Reason: {final_prediction.get('reason')}\n"
            f"Evidence: {final_prediction.get('evidence_message_ids')}\n"
            f"==========================================================\n"
        )
        self.logger.info(f"Processed Message {message_id} -> Action: {final_prediction.get('action')}, Type: {final_prediction.get('message_type')}, Conf: {final_prediction.get('confidence'):.2f}")
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_entry + "\n")

logger = SystemLogger()
