import warnings
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def compute_aul(probs, targets):
    """Compute Area Under Lift curve"""
    # Sort by probability (descending)
    sorted_indices = np.argsort(-probs)
    sorted_targets = targets[sorted_indices]
    
    # Compute cumulative lift
    n_total = len(targets)
    n_positive = np.sum(targets)
    
    if n_positive == 0:
        return 0.0
    
    cumulative_positives = np.cumsum(sorted_targets)
    cumulative_samples = np.arange(1, n_total + 1)
    
    # Lift = (cumulative_positives / cumulative_samples) / (n_positive / n_total)
    lift = (cumulative_positives / cumulative_samples) / (n_positive / n_total)
    
    # Compute AUL using trapezoidal rule
    x = cumulative_samples / n_total  # percentage of samples
    aul = np.trapz(lift, x)
    
    return aul

def compute_metrics(predictions, targets, mode='val'):
    """
    Compute metrics for LAMAP validation
    
    Args:
        predictions: numpy array of prediction probabilities
        targets: numpy array of binary targets (0 or 1)
        mode: string identifier for the mode (e.g., 'val', 'test')
    
    Returns:
        dict: Dictionary containing all computed metrics
    """
    results = {}
    
    # Flatten arrays
    flat_preds = predictions.flatten()
    flat_targets = targets.flatten()
    
    # Remove NaN values
    valid_mask = ~(np.isnan(flat_preds) | np.isnan(flat_targets))
    flat_preds = flat_preds[valid_mask]
    flat_targets = flat_targets[valid_mask]
    
    # Basic statistics
    results['n_samples'] = len(flat_targets)
    results['n_positive'] = np.sum(flat_targets)
    results['n_negative'] = len(flat_targets) - np.sum(flat_targets)
    results['positive_rate'] = np.mean(flat_targets)
    
    # Prediction statistics
    results['pred_mean'] = np.mean(flat_preds)
    results['pred_std'] = np.std(flat_preds)
    results['pred_min'] = np.min(flat_preds)
    results['pred_max'] = np.max(flat_preds)
    
    # Only compute classification metrics if we have both classes
    if results['n_positive'] > 0 and results['n_negative'] > 0:
        try:
            # ROC AUC
            results['auc_roc'] = roc_auc_score(flat_targets, flat_preds)

            # Average Precision (PR AUC)
            results['auc_pr'] = average_precision_score(flat_targets, flat_preds)
        except ValueError as e:
            warnings.warn(f"Could not compute AUC metrics: {e}")
            results['auc_roc'] = np.nan
            results['auc_pr'] = np.nan
    else:
        results['auc_roc'] = np.nan
        results['auc_pr'] = np.nan
    
    # Positive class statistics
    if results['n_positive'] > 0:
        positive_mask = flat_targets == 1
        positive_preds = flat_preds[positive_mask]
        
        results['positive_confidence'] = np.mean(positive_preds)
        results['positive_std'] = np.std(positive_preds)
        
        # Optional: Combined PU metric
        results['pu_score'] = results['positive_confidence'] - 0.1 * results['positive_std']
    else:
        # Fallback values if no positives in batch
        results['positive_confidence'] = 0.0
        results['positive_std'] = 1.0
        results['pu_score'] = 0.0
    
    # Compute AUL (Area Under Lift)
    results['aul'] = compute_aul(flat_preds, flat_targets)
    
    return results
