"""
Utility Functions for AI WhatsApp Message Notification Router.
"""

import re
from typing import List, Union
import pandas as pd
import numpy as np

def clean_text(text: Union[str, float, None]) -> str:
    """Safely cleans and normalizes text string."""
    if pd.isna(text) or text is None:
        return ""
    cleaned = str(text).strip()
    return re.sub(r'\s+', ' ', cleaned)

def parse_semicolon_list(text: Union[str, float, None]) -> List[str]:
    """Parses semicolon-separated string into list of trimmed strings."""
    if pd.isna(text) or not text:
        return []
    return [item.strip() for item in str(text).split(';') if item.strip()]

def format_semicolon_list(items: List[str]) -> str:
    """Formats list of strings into semicolon-separated string or 'none'."""
    clean_items = [str(i).strip() for i in items if str(i).strip() and str(i).strip().lower() != 'none']
    if not clean_items:
        return "none"
    return ";".join(clean_items)

def cosine_similarity_vec(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Computes cosine similarity between two 1D numpy vectors."""
    dot = float(np.dot(vec1, vec2))
    norm1 = float(np.linalg.norm(vec1))
    norm2 = float(np.linalg.norm(vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)

def clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamps float value within range [min_val, max_val]."""
    return max(min_val, min(max_val, float(value)))
