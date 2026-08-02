"""
OCR Engine Module for AI WhatsApp Message Notification Router.
Extracts text from images using Pytesseract / EasyOCR with fallback to pre-indexed OCR metadata.
"""

import os
from typing import Dict, Optional
import pandas as pd
from PIL import Image
from logger import logger
from utils import clean_text

class OCREngine:
    """Optical Character Recognition Engine with robust fallbacks."""

    def __init__(self, images_df: Optional[pd.DataFrame] = None, media_dir: Optional[str] = None):
        self.images_df = images_df
        self.media_dir = media_dir
        self.ocr_cache: Dict[str, str] = {}
        
        # Build cache from images.csv if present
        if images_df is not None and not images_df.empty:
            for _, row in images_df.iterrows():
                m_id = str(row.get("media_id", "")).strip()
                ocr_text = clean_text(row.get("ocr_extracted_text", ""))
                if m_id:
                    self.ocr_cache[m_id] = ocr_text

        # Check pytesseract availability and Windows binary path
        self.tesseract_available = False
        try:
            import pytesseract
            self.tesseract = pytesseract
            
            # Windows tesseract path fallback search
            tess_win_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe")
            ]
            for p in tess_win_paths:
                if os.path.exists(p):
                    pytesseract.pytesseract.tesseract_cmd = p
                    break

            self.tesseract_available = True
        except ImportError:
            self.tesseract = None

    def extract_text(self, media_id: str, image_filename: Optional[str] = None) -> str:
        """
        Extracts OCR text for a given media_id or image_filename.
        Returns pre-indexed OCR text, live OCR text, or empty string on failure.
        """
        if not media_id:
            return ""

        # Step 1: Check cache from images.csv
        if media_id in self.ocr_cache and self.ocr_cache[media_id]:
            cached_text = self.ocr_cache[media_id]
            logger.info(f"OCR Engine [Cache] for '{media_id}': {cached_text[:60]}...")
            return cached_text

        # Step 2: Attempt live OCR if image file exists
        if image_filename and self.media_dir:
            image_path = os.path.join(self.media_dir, image_filename)
            if os.path.exists(image_path) and self.tesseract_available:
                try:
                    img = Image.open(image_path)
                    live_text = clean_text(self.tesseract.image_to_string(img))
                    if live_text:
                        logger.info(f"OCR Engine [Live Pytesseract] for '{media_id}': {live_text[:60]}...")
                        return live_text
                except Exception as e:
                    logger.warning(f"OCR Engine failed on image '{image_path}': {e}")

        logger.info(f"OCR Engine: No OCR text extracted for '{media_id}'.")
        return ""
