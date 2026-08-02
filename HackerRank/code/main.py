"""
Main Execution Script for AI WhatsApp Message Notification Router.
Orchestrates end-to-end loading, OCR, Speech-to-Text, Feature Engineering, Evidence Retrieval,
AI Reasoning, Rule Engine Validation, Confidence Scoring, Output Generation, and Evaluation.
"""

import sys
import os

# Insert code directory into sys.path[0] for robust module imports
code_dir = os.path.abspath(os.path.dirname(__file__))
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

import pandas as pd
from config import config
from logger import logger
from data_loader import DataLoader
from ocr_engine import OCREngine
from speech_engine import SpeechEngine
from feature_engineering import FeatureEngineer
from retrieval import EvidenceRetriever
from classifier import HybridNotificationClassifier
from confidence import ConfidenceScorer
from evaluation import PipelineEvaluator

def run_pipeline():
    logger.info("=========================================================================")
    logger.info("  STARTING PRODUCTION AI WHATSAPP MESSAGE NOTIFICATION ROUTER PIPELINE")
    logger.info("=========================================================================")

    # Step 1: Load Datasets & Validate Schemas
    data_loader = DataLoader()
    datasets = data_loader.load_all()
    data_loader.print_schema_summary()

    msg_df = datasets.get("messages", pd.DataFrame())
    if msg_df.empty:
        logger.error("No messages found in dataset/messages.csv. Pipeline terminating.")
        return

    # Step 2: Initialize OCR & Speech Engines with real media lookup
    images_df = datasets.get("images", pd.DataFrame())
    voice_notes_df = datasets.get("voice_notes", pd.DataFrame())
    ocr_engine = OCREngine(images_df=images_df, media_dir=config.paths.media_dir)
    speech_engine = SpeechEngine(voice_notes_df=voice_notes_df, media_dir=config.paths.media_dir)

    # Step 3: Initialize Feature Engineer & Evidence Retriever
    feature_engineer = FeatureEngineer(datasets)
    history_df = datasets.get("message_history", pd.DataFrame())
    retriever = EvidenceRetriever(history_df, top_k=config.retrieval.top_k)

    # Step 4: Initialize Classifier & Confidence Scorer
    classifier = HybridNotificationClassifier()

    output_rows = []

    logger.info(f"Routing {len(msg_df)} messages end-to-end...")

    for _, row in msg_df.iterrows():
        m_id = str(row.get("message_id")).strip()
        m_type = str(row.get("media_type")).strip().lower()
        media_id = str(row.get("media_id")).strip()

        # Step 3 & 4: Multimodal Extraction from dataset/media/
        ocr_text = ""
        voice_transcript = ""
        if m_type == "image" and media_id:
            ocr_text = ocr_engine.extract_text(media_id, f"{media_id}.jpg")
        elif m_type == "voice" and media_id:
            voice_transcript = speech_engine.transcribe(media_id, f"{media_id}.mp3")

        # Step 5 to 7: Multi-Dataset Context Enrichment (Users, Groups, Businesses, Events, Load)
        ctx = feature_engineer.enrich_message(row, ocr_text=ocr_text, voice_transcript=voice_transcript)

        # Step 8: Semantic Evidence Retrieval (SentenceTransformers / RapidFuzz)
        evidence_str, _, evid_sim_score = retriever.retrieve_evidence(ctx.combined_full_text)

        # Step 9 & 10: AI Reasoning & Deterministic Rule Validation
        final_pred, rule_summary, llm_raw = classifier.classify_message(ctx, evidence_str)

        # Confidence Scoring
        llm_certainty = float(llm_raw.get("confidence", 0.80))
        norm_conf = ConfidenceScorer.calculate_confidence(
            llm_certainty=llm_certainty,
            evidence_sim_score=evid_sim_score,
            rule_summary=rule_summary,
            ctx=ctx
        )

        # Build Output Row
        action = final_pred.get("action", "digest")
        msg_category = final_pred.get("message_type", "unknown")
        reason = final_pred.get("reason", "Routing completed")

        output_rows.append({
            "message_id": m_id,
            "action": action,
            "message_type": msg_category,
            "reason": reason,
            "confidence": norm_conf,
            "evidence_message_ids": evidence_str
        })

        # Log detailed execution trace to log.txt
        logger.log_message_routing(
            message_id=m_id,
            message_text=ctx.message_text,
            ocr_text=ocr_text,
            voice_transcript=voice_transcript,
            retrieved_evidence=evidence_str,
            prompt=llm_raw.get("raw_prompt", ""),
            llm_output=llm_raw,
            rule_adjustments=rule_summary,
            final_prediction={
                "action": action,
                "message_type": msg_category,
                "confidence": norm_conf,
                "reason": reason,
                "evidence_message_ids": evidence_str
            }
        )

    # Step 11: Write output.csv
    out_df = pd.DataFrame(output_rows)
    # Ensure exact column ordering
    columns_order = ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]
    out_df = out_df[columns_order]

    # Ensure parent directories exist
    os.makedirs(os.path.dirname(config.paths.output_csv), exist_ok=True)
    os.makedirs(os.path.dirname(config.paths.root_output_csv), exist_ok=True)

    # Save to dataset/output.csv and root output.csv
    out_df.to_csv(config.paths.output_csv, index=False)
    out_df.to_csv(config.paths.root_output_csv, index=False)
    logger.info(f"SUCCESS: Generated '{config.paths.output_csv}' with {len(out_df)} predictions!")
    logger.info(f"SUCCESS: Copied output to root '{config.paths.root_output_csv}'.")

    # Step 12: Evaluation Report
    if not history_df.empty and "action" in history_df.columns:
        eval_sample = out_df.head(len(history_df))
        metrics = PipelineEvaluator.evaluate(
            y_true_actions=history_df["action"].tolist(),
            y_pred_actions=eval_sample["action"].tolist()
        )
        PipelineEvaluator.print_report(metrics)

    logger.info("=========================================================================")
    logger.info("  PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    logger.info("=========================================================================")

if __name__ == "__main__":
    run_pipeline()
