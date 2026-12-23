"""Plot helpers. Each function saves a PNG to reports/figures/ when save_as is given."""
from pathlib import Path

import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

FIG_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"


def _finish(save_as):
    plt.tight_layout()
    if save_as:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIG_DIR / save_as, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc_curves(y_test, probs, save_as="roc_curves.png"):
    """probs: dict of {model name: predicted probabilities}."""
    plt.figure(figsize=(7, 6))
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, prob):.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Model Comparison")
    plt.legend(loc="lower right")
    _finish(save_as)


def plot_pr_curves(y_test, probs, save_as="pr_curves.png"):
    plt.figure(figsize=(7, 6))
    for name, prob in probs.items():
        p, r, _ = precision_recall_curve(y_test, prob)
        plt.plot(r, p, label=f"{name} (PR AUC = {average_precision_score(y_test, prob):.2f})")
    plt.axhline(y_test.mean(), linestyle="--", color="gray", label="No skill")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves - Model Comparison")
    plt.legend(loc="lower left")
    _finish(save_as)


def plot_shap_summary(shap_values, bar_as="shap_bar.png", beeswarm_as="shap_beeswarm.png"):
    shap.plots.bar(shap_values, show=False)
    _finish(bar_as)
    shap.plots.beeswarm(shap_values, show=False)
    _finish(beeswarm_as)