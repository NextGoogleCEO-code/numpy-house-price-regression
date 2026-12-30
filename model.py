"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    Means = np.nanmean(X,axis=0)
    ids = np.isnan(X)
    Means = np.nan_to_num(Means,nan=0)
    X = np.where(ids,Means,X)
    return X

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    F = np.shape(X)[1]
    percentile_25 = np.percentile(X,25,axis=0)
    percentile_75 = np.percentile(X,75,axis=0)
    iqr = percentile_75-percentile_25
    lower = percentile_25-(k*iqr)
    upper = percentile_75+(k*iqr)
    return (lower,upper)

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    New_X = X.copy()
    New_X = np.clip(New_X,lower,upper)
    return New_X

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    Clips = (numerator)/(denominator+eps)
    return Clips

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    New_X = X.copy()
    New_X = np.column_stack([New_X,col])
    return New_X

# Step 6 - one_hot_encode
import numpy as np

def one_hot_encode(labels: np.ndarray) -> np.ndarray:
    categories = np.unique(labels)

    indices = np.searchsorted(categories, labels)

    N = len(labels)
    C = len(categories)

    result = np.zeros((N, C), dtype=float)
    result[np.arange(N), indices] = 1.0

    return result

# Step 7 - fit_standardizer
def fit_standardizer(X):
    mean = np.mean(X,axis=0)
    std  = np.std(X,axis=0)
    std = np.where(std==0,1.0,std)
    return (mean,std)

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    New_X = X.copy()
    return (New_X-mean)/std

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    N = np.shape(X)[0]
    ones = np.ones((N,1))
    New_X = X.copy()
    New_X = np.concatenate([ones,X],axis=1)
    return New_X

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_samples)
    return indices

# Step 11 - partition_indices
import math
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    N = np.shape(indices)[0]
    first = math.floor(N*train_ratio)
    second = first+math.floor(N*val_ratio)
    train_idx = indices[:first]
    val_idx = indices[first:second]
    test_idx = indices[second:]
    return (train_idx,val_idx,test_idx)

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    New_X = X[indices]
    New_Y = y[indices]
    return (New_X,New_Y)

# Step 13 - ols_fit
def ols_fit(X, y):
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return theta

# Step 14 - ols_predict
def ols_predict(X, theta):
    return X@theta

# Step 15 - mean_absolute_error
import math
def mean_absolute_error(y_true, y_pred):
    e = np.abs(y_pred-y_true)
    n = np.shape(y_true)[0]
    return (np.sum(e))/n

# Step 16 - root_mean_squared_error
import numpy as np

def root_mean_squared_error(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    return float(np.sqrt(mse))

# Step 17 - r_squared
import numpy as np

def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1 - ss_res / ss_tot)

# Step 18 - residual_summary
import numpy as np

def residual_summary(y_true, y_pred):
    r = y_true - y_pred

    return {
        'mean': float(np.mean(r)),
        'std': float(np.std(r)),
        'median_abs': float(np.median(np.abs(r)))
    }

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    X = impute_nan_with_mean(X)
    lower,upper = compute_iqr_bounds(X,iqr_k)
    X = clip_columns(X,lower,upper)
    return X

# Step 20 - assemble_feature_matrix
import numpy as np

def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    numerator = X_num[:, ratio_num_idx]
    denominator = X_num[:, ratio_den_idx]

    ratio = make_ratio_feature(numerator, denominator)

    X_extended = append_column(X_num, ratio)

    if cat_labels is not None:
        cat_matrix = one_hot_encode(cat_labels)
        X_extended = np.hstack((X_extended, cat_matrix))

    return X_extended

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    indices = make_shuffled_indices(X.shape[0], seed)

    train_idx, val_idx, test_idx = partition_indices(
        indices, train_ratio, val_ratio
    )

    X_train, y_train = subset_xy(X, y, train_idx)
    X_val, y_val = subset_xy(X, y, val_idx)
    X_test, y_test = subset_xy(X, y, test_idx)

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test
    }

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # Fit statistics using training features only
    mean, std = fit_standardizer(splits["X_train"])

    # Apply the same standardization to all feature splits
    std_splits = {
        "X_train": add_bias_column(
            apply_standardizer(splits["X_train"], mean, std)
        ),
        "y_train": splits["y_train"],

        "X_val": add_bias_column(
            apply_standardizer(splits["X_val"], mean, std)
        ),
        "y_val": splits["y_val"],

        "X_test": add_bias_column(
            apply_standardizer(splits["X_test"], mean, std)
        ),
        "y_test": splits["y_test"],
    }

    return std_splits, mean, std

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r_squared(y_true, y_pred),
        "residual_summary": residual_summary(y_true, y_pred)
    }

# Step 24 - house_price_pipeline
def house_price_pipeline(
    X, y,
    ratio_num_idx,
    ratio_den_idx,
    cat_labels=None,
    train_ratio=0.7,
    val_ratio=0.15,
    seed=42,
    iqr_k=1.5
):
    # 1. Clean numeric features
    X_clean = prepare_cleaned_features(X, iqr_k=iqr_k)

    # 2. Assemble ratio and categorical features
    X_feat = assemble_feature_matrix(
        X_clean,
        ratio_num_idx,
        ratio_den_idx,
        cat_labels=cat_labels
    )

    # 3. Split into training, validation, and test sets
    splits = make_train_val_test(
        X_feat, y, train_ratio, val_ratio, seed
    )

    # 4. Standardize using training statistics and add bias
    std_splits, mean, std = standardize_and_add_bias(splits)

    # 5. Fit OLS on training data
    theta = ols_fit(
        std_splits["X_train"],
        std_splits["y_train"]
    )

    # 6. Generate predictions
    y_val_pred = ols_predict(std_splits["X_val"], theta)
    y_test_pred = ols_predict(std_splits["X_test"], theta)

    # 7. Evaluate validation and test predictions
    val_metrics = evaluate_predictions(
        std_splits["y_val"], y_val_pred
    )

    test_metrics = evaluate_predictions(
        std_splits["y_test"], y_test_pred
    )

    return {
        "theta": theta,
        "y_test": std_splits["y_test"],
        "y_test_pred": y_test_pred,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics
    }

