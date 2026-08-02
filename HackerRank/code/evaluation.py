"""
Evaluation Module for AI WhatsApp Message Notification Router.
Calculates Accuracy, Precision, Recall, F1 Score, and Confusion Matrix metrics.
"""

from typing import Dict, Any, List

class PipelineEvaluator:
    """Evaluates router predictions against ground truth labels if available."""

    @staticmethod
    def evaluate(y_true_actions: List[str], y_pred_actions: List[str],
                 y_true_types: List[str] = None, y_pred_types: List[str] = None) -> Dict[str, Any]:
        """Calculates multi-class precision, recall, f1, and confusion matrix."""
        
        try:
            from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
            
            acc = accuracy_score(y_true_actions, y_pred_actions)
            p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true_actions, y_pred_actions, average='macro', zero_division=0)
            _, _, f1_w, _ = precision_recall_fscore_support(y_true_actions, y_pred_actions, average='weighted', zero_division=0)
            
            unique_labels = sorted(list(set(y_true_actions) | set(y_pred_actions)))
            cm = confusion_matrix(y_true_actions, y_pred_actions, labels=unique_labels)

            results = {
                "accuracy": float(round(acc, 4)),
                "precision_macro": float(round(p_macro, 4)),
                "recall_macro": float(round(r_macro, 4)),
                "f1_macro": float(round(f1_macro, 4)),
                "f1_weighted": float(round(f1_w, 4)),
                "labels": unique_labels,
                "confusion_matrix": cm.tolist()
            }
            return results
        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def print_report(metrics: Dict[str, Any]):
        """Prints a clean human-readable evaluation summary."""
        print("\n==========================================")
        print("     PIPELINE EVALUATION METRICS REPORT   ")
        print("==========================================")
        if "error" in metrics:
            print(f"Evaluation Error: {metrics['error']}")
            return
        
        print(f"Accuracy:            {metrics.get('accuracy'):.4f}")
        print(f"Precision (Macro):   {metrics.get('precision_macro'):.4f}")
        print(f"Recall (Macro):      {metrics.get('recall_macro'):.4f}")
        print(f"F1 Score (Macro):    {metrics.get('f1_macro'):.4f}")
        print(f"F1 Score (Weighted): {metrics.get('f1_weighted'):.4f}")
        print("\nConfusion Matrix (Labels:", metrics.get('labels'), "):")
        for row in metrics.get("confusion_matrix", []):
            print("  ", row)
        print("==========================================\n")
