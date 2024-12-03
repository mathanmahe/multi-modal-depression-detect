from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np

def get_binary_classification_metrics(true_lbs, pred_lbs, detailed: bool = False):
    """
    Get metrics including precision, recall, and f1 score.
    
    Parameters
    ----------
    true_lbs: list
        True labels.
    pred_lbs: list
        Predicted labels.
    detailed: bool
        Whether to get a detailed report.
    
    Returns
    -------
    dict
        A dictionary of metrics.
    """
    true_lbs = np.array(true_lbs)
    pred_lbs = np.array(pred_lbs)

    # Compute metrics for each class
    precision, recall, f1, support = precision_recall_fscore_support(
        true_lbs, pred_lbs, average=None, labels=[0, 1], zero_division=0
    )
    acc = accuracy_score(true_lbs, pred_lbs)

    metrics = {
        'accuracy': acc,
        'class_0': {
            'precision': precision[0], 'recall': recall[0],
            'f1': f1[0], 'support': support[0]
        },
        'class_1': {
            'precision': precision[1], 'recall': recall[1],
            'f1': f1[1], 'support': support[1]
        },
    }

    # Compute macro-average metrics
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        true_lbs, pred_lbs, average='macro', zero_division=0
    )
    metrics['macro_avg'] = {
        'precision': macro_precision, 'recall': macro_recall, 'f1': macro_f1
    }

    return metrics
