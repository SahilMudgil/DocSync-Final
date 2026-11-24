"""
Evaluation and benchmark subpackage for DocSync.
"""
from docsync.eval.metrics import compute_classification_metrics, wilson_interval

__all__ = ["wilson_interval", "compute_classification_metrics"]
