"""
Semantic Evidence Retrieval Module for AI WhatsApp Message Notification Router.
Encodes historical messages and retrieves Top-K=3 semantically similar evidence message IDs.
"""

from typing import List, Tuple, Optional
import pandas as pd
import numpy as np
from config import config
from logger import logger
from utils import clean_text, format_semicolon_list, cosine_similarity_vec

class EvidenceRetriever:
    """Retrieves top-3 historical evidence messages via semantic vector similarity."""

    def __init__(self, history_df: pd.DataFrame, top_k: int = 3):
        self.history_df = history_df
        self.top_k = top_k
        self.use_st = False
        self.st_model = None

        if history_df.empty:
            logger.warning("EvidenceRetriever initialized with empty history DataFrame.")
            return

        # Prepare corpus text
        self.corpus_ids = history_df["message_id"].tolist()
        self.corpus_texts = [clean_text(t) for t in history_df["message_text"].tolist()]

        # Attempt to load SentenceTransformers
        try:
            from sentence_transformers import SentenceTransformer
            self.st_model = SentenceTransformer(config.retrieval.model_name)
            self.corpus_embeddings = self.st_model.encode(self.corpus_texts, convert_to_numpy=True)
            self.use_st = True
            logger.info("EvidenceRetriever: SentenceTransformers model initialized successfully.")
        except Exception as e:
            logger.warning(f"SentenceTransformers unavailable ({e}). Falling back to RapidFuzz / TF-IDF similarity.")
            self.use_st = False
            self._init_tfidf_fallback()

    def _init_tfidf_fallback(self):
        """Initializes TF-IDF vectorizer fallback."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer().fit(self.corpus_texts)
            self.corpus_tfidf = self.tfidf.transform(self.corpus_texts).toarray()
        except Exception as e:
            logger.warning(f"TF-IDF vectorizer initialization failed: {e}")
            self.tfidf = None
            self.corpus_tfidf = None

    def retrieve_evidence(self, query_text: str) -> Tuple[str, List[str], float]:
        """
        Retrieves top-K evidence message IDs and returns:
        (semicolon_separated_ids, list_of_ids, average_similarity_score)
        """
        query_text = clean_text(query_text)
        if not query_text or not self.corpus_ids:
            return "none", [], 0.0

        scores = []

        if self.use_st and self.st_model is not None:
            q_emb = self.st_model.encode([query_text], convert_to_numpy=True)[0]
            for idx, c_emb in enumerate(self.corpus_embeddings):
                sim = cosine_similarity_vec(q_emb, c_emb)
                scores.append((self.corpus_ids[idx], float(sim)))
        elif hasattr(self, 'tfidf') and self.tfidf is not None:
            q_vec = self.tfidf.transform([query_text]).toarray()[0]
            for idx, c_vec in enumerate(self.corpus_tfidf):
                sim = cosine_similarity_vec(q_vec, c_vec)
                scores.append((self.corpus_ids[idx], float(sim)))
        else:
            # RapidFuzz fallback
            try:
                from rapidfuzz import fuzz
                for idx, c_text in enumerate(self.corpus_texts):
                    sim = fuzz.token_sort_ratio(query_text, c_text) / 100.0
                    scores.append((self.corpus_ids[idx], float(sim)))
            except ImportError:
                # Basic word overlap
                q_words = set(query_text.lower().split())
                for idx, c_text in enumerate(self.corpus_texts):
                    c_words = set(c_text.lower().split())
                    sim = len(q_words & c_words) / max(1, len(q_words | c_words))
                    scores.append((self.corpus_ids[idx], float(sim)))

        # Sort by similarity score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        top_matches = scores[:self.top_k]

        # Filter matches above minimum similarity threshold
        filtered_ids = [m[0] for m in top_matches if m[1] >= config.retrieval.similarity_threshold]
        avg_score = float(np.mean([m[1] for m in top_matches])) if top_matches else 0.0

        evidence_str = format_semicolon_list(filtered_ids)
        return evidence_str, filtered_ids, avg_score
