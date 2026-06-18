import json
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, silhouette_score, roc_auc_score,
    average_precision_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from torch.utils.data import Dataset, DataLoader


def _find_class_column(df):
    """Find the class label column, handling BOM and case variations."""
    for col in df.columns:
        if col.strip().lower().replace('\ufeff', '') == 'class':
            return col
    return None


def _get_channel_columns(df):
    """Detect whether the CSV uses ch{i}_avg or ch{i}_{0,1,2} format.
    Returns (feature_columns, is_averaged) where feature_columns is a list of
    15 column names (or lists of 3 names for non-averaged).
    """
    # Try averaged format first: ch1_avg .. ch15_avg
    avg_cols = [f"ch{i}_avg" for i in range(1, 16)]
    if all(c in df.columns for c in avg_cols):
        return avg_cols, True

    # Try non-averaged format: ch1_0, ch1_1, ch1_2 .. ch15_0, ch15_1, ch15_2
    nonavg_cols = []
    for i in range(1, 16):
        triple = [f"ch{i}_0", f"ch{i}_1", f"ch{i}_2"]
        if not all(c in df.columns for c in triple):
            available = [c for c in df.columns if c.startswith(f"ch{i}_")]
            raise KeyError(
                f"Expected columns {triple} for channel {i}, "
                f"but found {available}. CSV columns: {list(df.columns)[:10]}..."
            )
        nonavg_cols.append(triple)
    return nonavg_cols, False


def _load_and_normalize_data(csv_path, norm_stats_path):
    """Load CSV data, extract labels and normalized features.
    Returns (X, y, file_paths) as numpy arrays.
    """
    df = pd.read_csv(csv_path)

    # Strip BOM from column names if present
    df.columns = [c.strip().replace('\ufeff', '') for c in df.columns]

    # Extract labels
    class_col = _find_class_column(df)
    if class_col is None:
        available = list(df.columns)[:10]
        raise KeyError(
            f"No 'class' column found in {csv_path}. "
            f"Available columns (first 10): {available}"
        )
    labels = (df[class_col] == 'ammonia').astype(int).values

    # Extract file paths for per-file splitting
    file_paths = df['file'].values if 'file' in df.columns else None

    # Detect channel format and build feature matrix
    channel_info, is_averaged = _get_channel_columns(df)

    if is_averaged:
        data = df[channel_info].to_numpy(dtype=np.float32)
    else:
        averaged_features = []
        for triple in channel_info:
            averaged_features.append(df[triple].mean(axis=1).values)
        data = np.stack(averaged_features, axis=1).astype(np.float32)

    # Apply pre-training normalization
    with open(norm_stats_path, 'r') as f:
        stats = json.load(f)
        mean = np.array(stats['mean'], dtype=np.float32)
        std = np.array(stats['std'], dtype=np.float32)

    data = (data - mean) / std

    return data, labels, file_paths


class AmmoniaEvalDataset(Dataset):
    def __init__(self, csv_path, norm_stats_path="norm_stats.json"):
        self.data, self.labels, self.file_paths = _load_and_normalize_data(csv_path, norm_stats_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx])


@torch.no_grad()
def extract_embeddings(encoder, dataloader, device):
    encoder.eval()
    embeddings = []
    labels = []

    # We pass all 15 channels to get the full global representation for eval
    full_indices = torch.arange(15).unsqueeze(0).to(device)

    for x, y in dataloader:
        x = x.to(device)
        batch_size = x.size(0)

        # Expand indices for the batch
        batch_indices = full_indices.expand(batch_size, -1)

        emb = encoder(x, batch_indices)
        embeddings.append(emb.cpu().numpy())
        labels.append(y.numpy())

    return np.concatenate(embeddings), np.concatenate(labels)


def _split_by_val_files(X, y, file_paths, val_files):
    """Split data into train/val using specific files for validation.
    
    All samples from val_files go to the validation set; everything else
    goes to the training set. This enables held-out environment evaluation.
    
    Args:
        X: Feature matrix (N, d).
        y: Labels (N,).
        file_paths: Array of file paths (N,).
        val_files: List of file path strings to use for validation.
    
    Returns:
        (X_train, y_train, X_val, y_val, val_file_paths)
    """
    val_mask = np.isin(file_paths, val_files)
    train_mask = ~val_mask
    
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    
    if len(val_idx) == 0:
        raise ValueError(
            f"No samples found for validation files: {val_files}. "
            f"Available files: {np.unique(file_paths).tolist()}"
        )
    
    return (
        X[train_idx], y[train_idx],
        X[val_idx], y[val_idx],
        file_paths[val_idx]
    )


def _find_best_threshold(y_true, y_score):
    """Find the decision threshold that maximizes F1 score.
    
    Args:
        y_true: Ground truth binary labels (0/1).
        y_score: Predicted probabilities for the positive class.
    
    Returns:
        (best_threshold, best_f1)
    """
    best_threshold = 0.5
    best_f1 = -1.0
    
    # Search thresholds from 0.01 to 0.99
    thresholds = np.linspace(0.01, 0.99, 99)
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t
    
    return float(best_threshold), float(best_f1)


def compute_detailed_metrics(y_true, y_pred, y_score=None):
    """Compute a comprehensive set of classification metrics.
    
    Args:
        y_true: Ground truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).
        y_score: Predicted probabilities for the positive class (needed for AUC, AUPRC).
                 If None, AUC/AUPRC are skipped.
    
    Returns:
        dict with accuracy, precision, recall, f1, auc, auprc, confusion_matrix.
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_score is not None:
        # AUC and AUPRC need probability scores
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics['roc_auc'] = -1.0
        try:
            metrics['auprc'] = float(average_precision_score(y_true, y_score))
        except ValueError:
            metrics['auprc'] = -1.0

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    metrics['tn'] = int(cm[0, 0]) if cm.shape == (2, 2) else -1
    metrics['fp'] = int(cm[0, 1]) if cm.shape == (2, 2) else -1
    metrics['fn'] = int(cm[1, 0]) if cm.shape == (2, 2) else -1
    metrics['tp'] = int(cm[1, 1]) if cm.shape == (2, 2) else -1

    # Class distribution info
    metrics['num_samples'] = len(y_true)
    metrics['num_positive'] = int(y_true.sum())
    metrics['num_negative'] = int(len(y_true) - y_true.sum())
    metrics['positive_ratio'] = float(y_true.mean())

    return metrics


# Files to use as held-out validation set (Starbucks environment)
_VAL_FILES = [
    "datasets/ambient_starbucks_newSensor.csv",
    "datasets/ammonia_starbucks_newSensor.csv",
]


def evaluate_downstream(encoder, train_csv, test_csv, norm_stats_path, device):
    """Evaluates the frozen encoder on downstream ammonia detection tasks.
    
    Uses Starbucks files as a held-out validation set for threshold
    optimization, and optimizes the decision threshold to maximize F1.
    """
    train_dataset = AmmoniaEvalDataset(train_csv, norm_stats_path)
    test_dataset = AmmoniaEvalDataset(test_csv, norm_stats_path)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    X_train_full, y_train_full = extract_embeddings(encoder, train_loader, device)
    X_test, y_test = extract_embeddings(encoder, test_loader, device)

    # Split training data: Starbucks files -> validation, rest -> train
    train_file_paths = train_dataset.file_paths
    if train_file_paths is not None:
        X_train, y_train, X_val, y_val, val_file_paths = _split_by_val_files(
            X_train_full, y_train_full, train_file_paths, _VAL_FILES
        )
    else:
        # Fallback: random split if no file column
        rng = np.random.RandomState(42)
        n_val = int(len(X_train_full) * 0.2)
        idx = rng.permutation(len(X_train_full))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train, y_train = X_train_full[train_idx], y_train_full[train_idx]
        X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]
        val_file_paths = None

    results = {}
    results['train_samples'] = len(X_train)
    results['val_samples'] = len(X_val)
    results['test_samples'] = len(X_test)
    results['val_files'] = _VAL_FILES

    # 1. Linear Probe with threshold optimization
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_train)

    # Find best threshold on validation set
    y_score_val = clf.predict_proba(X_val)[:, 1]
    best_threshold, best_val_f1 = _find_best_threshold(y_val, y_score_val)
    results['linear_probe_best_threshold'] = best_threshold
    results['linear_probe_val_f1'] = best_val_f1

    # Apply to test set
    y_score_test = clf.predict_proba(X_test)[:, 1]
    y_pred_test = (y_score_test >= best_threshold).astype(int)

    linear_metrics = compute_detailed_metrics(y_test, y_pred_test, y_score_test)
    for k, v in linear_metrics.items():
        results[f'linear_probe_{k}'] = v

    # Also report validation metrics at best threshold
    y_pred_val = (y_score_val >= best_threshold).astype(int)
    val_metrics = compute_detailed_metrics(y_val, y_pred_val, y_score_val)
    for k, v in val_metrics.items():
        results[f'linear_probe_val_{k}'] = v

    # 2. KNN (k=5) with threshold optimization
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    y_score_knn_val = knn.predict_proba(X_val)[:, 1]
    best_threshold_knn, best_val_f1_knn = _find_best_threshold(y_val, y_score_knn_val)
    results['knn_best_threshold'] = best_threshold_knn
    results['knn_val_f1'] = best_val_f1_knn

    y_score_knn_test = knn.predict_proba(X_test)[:, 1]
    y_pred_knn_test = (y_score_knn_test >= best_threshold_knn).astype(int)

    knn_metrics = compute_detailed_metrics(y_test, y_pred_knn_test, y_score_knn_test)
    for k, v in knn_metrics.items():
        results[f'knn_{k}'] = v

    # 3. Cluster Quality (K-Means Silhouette Score)
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_test)

    if len(np.unique(cluster_labels)) > 1:
        results['silhouette_score'] = float(silhouette_score(X_test, cluster_labels))
    else:
        results['silhouette_score'] = -1.0

    # 4. Embedding statistics (to detect collapse)
    results['embedding_mean_norm'] = float(np.linalg.norm(X_test.mean(axis=0)))
    results['embedding_std'] = float(X_test.std())
    results['embedding_pairwise_cosine_mean'] = float(
        _mean_pairwise_cosine_similarity(X_test)
    )

    return results


def evaluate_raw_features(train_csv, test_csv, norm_stats_path):
    """Evaluate raw normalized 15-channel features directly (no encoder).
    This serves as a baseline to compare against JEPA embeddings.
    
    Uses Starbucks files as a held-out validation set for threshold
    optimization, and optimizes the decision threshold to maximize F1.
    """
    X_train_full, y_train_full, train_file_paths = _load_and_normalize_data(train_csv, norm_stats_path)
    X_test, y_test, _ = _load_and_normalize_data(test_csv, norm_stats_path)

    # Split training data: Starbucks files -> validation, rest -> train
    if train_file_paths is not None:
        X_train, y_train, X_val, y_val, val_file_paths = _split_by_val_files(
            X_train_full, y_train_full, train_file_paths, _VAL_FILES
        )
    else:
        # Fallback: random split if no file column
        rng = np.random.RandomState(42)
        n_val = int(len(X_train_full) * 0.2)
        idx = rng.permutation(len(X_train_full))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train, y_train = X_train_full[train_idx], y_train_full[train_idx]
        X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]
        val_file_paths = None

    results = {}
    results['train_samples'] = len(X_train)
    results['val_samples'] = len(X_val)
    results['test_samples'] = len(X_test)
    results['val_files'] = _VAL_FILES

    # 1. Linear Probe with threshold optimization
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_train)

    # Find best threshold on validation set
    y_score_val = clf.predict_proba(X_val)[:, 1]
    best_threshold, best_val_f1 = _find_best_threshold(y_val, y_score_val)
    results['linear_probe_best_threshold'] = best_threshold
    results['linear_probe_val_f1'] = best_val_f1

    # Apply to test set
    y_score_test = clf.predict_proba(X_test)[:, 1]
    y_pred_test = (y_score_test >= best_threshold).astype(int)

    linear_metrics = compute_detailed_metrics(y_test, y_pred_test, y_score_test)
    for k, v in linear_metrics.items():
        results[f'linear_probe_{k}'] = v

    # Also report validation metrics at best threshold
    y_pred_val = (y_score_val >= best_threshold).astype(int)
    val_metrics = compute_detailed_metrics(y_val, y_pred_val, y_score_val)
    for k, v in val_metrics.items():
        results[f'linear_probe_val_{k}'] = v

    # 2. KNN (k=5) with threshold optimization
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    y_score_knn_val = knn.predict_proba(X_val)[:, 1]
    best_threshold_knn, best_val_f1_knn = _find_best_threshold(y_val, y_score_knn_val)
    results['knn_best_threshold'] = best_threshold_knn
    results['knn_val_f1'] = best_val_f1_knn

    y_score_knn_test = knn.predict_proba(X_test)[:, 1]
    y_pred_knn_test = (y_score_knn_test >= best_threshold_knn).astype(int)

    knn_metrics = compute_detailed_metrics(y_test, y_pred_knn_test, y_score_knn_test)
    for k, v in knn_metrics.items():
        results[f'knn_{k}'] = v

    # 3. Cluster Quality (K-Means Silhouette Score)
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_test)

    if len(np.unique(cluster_labels)) > 1:
        results['silhouette_score'] = float(silhouette_score(X_test, cluster_labels))
    else:
        results['silhouette_score'] = -1.0

    # 4. Feature statistics
    results['feature_mean_norm'] = float(np.linalg.norm(X_test.mean(axis=0)))
    results['feature_std'] = float(X_test.std())
    results['feature_pairwise_cosine_mean'] = float(
        _mean_pairwise_cosine_similarity(X_test)
    )

    return results


def _mean_pairwise_cosine_similarity(X, max_samples=500):
    """Compute mean pairwise cosine similarity (subsampled for efficiency).
    Returns 1.0 if all vectors are identical (collapse), 0.0 if orthogonal.
    """
    n = min(len(X), max_samples)
    if n < 2:
        return 0.0

    # Subsample for efficiency
    idx = np.random.RandomState(42).choice(len(X), size=n, replace=False)
    X_sub = X[idx]

    # Normalize
    norms = np.linalg.norm(X_sub, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    X_norm = X_sub / norms

    # Compute cosine similarity matrix
    sim_matrix = X_norm @ X_norm.T

    # Exclude diagonal (self-similarity)
    mask = ~np.eye(n, dtype=bool)
    return float(sim_matrix[mask].mean())
