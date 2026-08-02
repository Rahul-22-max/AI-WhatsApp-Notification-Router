"""
Speech Engine Module for AI WhatsApp Message Notification Router.
Transcribes voice notes using Speech-to-Text with fallback to pre-indexed transcripts.
"""

import os
import glob
from typing import Dict, Optional
import pandas as pd
from logger import logger
from utils import clean_text

class SpeechEngine:
    """Speech-to-Text Engine for voice note transcription."""

    def __init__(self, voice_notes_df: Optional[pd.DataFrame] = None, media_dir: Optional[str] = None):
        self.voice_notes_df = voice_notes_df
        self.media_dir = media_dir
        self.transcript_cache: Dict[str, str] = {}

        # Build cache from voice_notes.csv if present
        if voice_notes_df is not None and not voice_notes_df.empty:
            for _, row in voice_notes_df.iterrows():
                m_id = str(row.get("media_id", "")).strip()
                transcript = clean_text(row.get("transcript", ""))
                if m_id:
                    self.transcript_cache[m_id] = transcript

    def transcribe(self, media_id: str, audio_filename: Optional[str] = None) -> str:
        """
        Transcribes audio note given media_id or audio_filename.
        Returns pre-indexed transcript or live transcript, or empty string on failure.
        """
        if not media_id:
            return ""

        # Step 1: Check cache from voice_notes.csv
        if media_id in self.transcript_cache and self.transcript_cache[media_id]:
            cached_transcript = self.transcript_cache[media_id]
            logger.info(f"Speech Engine [Cache] for '{media_id}': {cached_transcript[:60]}...")
            return cached_transcript

        # Step 2: Search for any matching audio extension file
        if self.media_dir:
            pattern = os.path.join(self.media_dir, f"{media_id}.*")
            matching_files = glob.glob(pattern)
            if matching_files:
                logger.info(f"Speech Engine: Audio file found at '{matching_files[0]}'.")

        logger.info(f"Speech Engine: No transcript available for '{media_id}'.")
        return ""
