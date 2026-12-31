"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
import numpy as np
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    X_new = X.copy()
    for j in range(X_new.shape[1]):
        check = np.isnan(X_new[: , j])
        if check.all():
            X_new[: , j] = 0.0
        elif check.any():
            X_new[check , j] = np.nanmean(X_new[: , j])
    return X_new

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    q1 = np.percentile(X, 25, axis = 0)
    q3 = np.percentile(X, 75, axis = 0)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return lower, upper

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    result = np.clip(X, lower, upper)
    return result

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    ratio = numerator / (denominator + eps)
    return ratio

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    new_col = col.reshape(-1,1)
    X_append = np.append(X, new_col, axis = 1)
    return X_append

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    categories, indicies = np.unique( labels, return_inverse = True)
    N = len(labels)
    C = len(categories)
    one_hot = np.zeros((N, C), dtype = float)
    for i in range(N):
        one_hot[i, indicies[i]] = 1.0
    return one_hot

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    mean = np.mean(X, axis = 0)
    std = np.std(X, axis = 0)
    std[std == 0] = 1.0
    return mean, std

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    X_scaled = np.copy(X)
    X_scaled = (X_scaled - mean) / std
    return X_scaled

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    N = X.shape[0] #length of row for our ones
    col_ones = np.ones(N, dtype = float) #1D array of ones
    X = np.column_stack((col_ones, X))
    return X

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.default_rng(seed)
    return rng.permutation(n_samples)

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    N = len(indices)
    N_train = int(N * train_ratio)
    N_val = int(N * val_ratio)
    val_end = N_train + N_val

    train_idx = indices[: N_train]
    val_idx = indices[N_train : val_end]
    test_idx = indices[val_end :]
    return train_idx, val_idx, test_idx

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    X_sub = X[indices]
    y_sub = y[indices]
    return X_sub, y_sub

# Step 13 - ols_fit
def ols_fit(X, y):
    # TODO: return the ordinary-least-squares weight vector for a linear model.
    X = np.array(X)
    y = np.array(y)
    ols = np.linalg.lstsq(X, y, rcond = None)
    return ols[0]

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    predicted = X @ theta
    return predicted

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    error = y_pred - y_true
    abs_error = np.abs(error)
    mean_abs_error = np.mean(abs_error)
    return mean_abs_error

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    error = y_pred - y_true
    sq_error = error ** 2
    mean_sq_error = np.mean(sq_error)
    root_mean_error = np.sqrt(mean_sq_error)
    return root_mean_error

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    res = y_true - y_pred
    avg_y = np.mean(y_true)
    tot = y_true - avg_y
    SS_res = np.sum(res**2)
    SS_tot = np.sum(tot**2)
    r_sq = 1 - (SS_res / SS_tot)
    if SS_tot == 0:
        return 0.0
    else:
        return r_sq

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    r = y_true - y_pred
    r_mean = np.mean(r)
    r_std = np.std(r)
    r_median_abs = np.median(np.abs(r))
    
    summary = {
        'mean' : r_mean.astype(float),
        'std' : r_std.astype(float),
        'median_abs' : r_median_abs.astype(float)
    }

    return summary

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
    lower, upper = compute_iqr_bounds(X, iqr_k)
    X = clip_columns(X, lower, upper)
    return X

# Step 20 - assemble_feature_matrix
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...    
    numerator = X_num[:, ratio_num_idx]
    denom = X_num[:, ratio_den_idx]
    col_ratio = make_ratio_feature(numerator, denom)
    X_out = append_column(X_num, col_ratio)
    
    if cat_labels is not None:
        cat_block = one_hot_encode(cat_labels)
        X_out = np.hstack([X_out, cat_block])
    
    return X_out

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    # TODO: Shuffle and materialize train/validation/test matrices from X and y...
    shuffled = make_shuffled_indices(X.shape[0], seed)
    train_idx, val_idx, test_idx = partition_indices(shuffled, train_ratio, val_ratio)
    X_train, y_train = subset_xy(X, y, train_idx)  
    X_val, y_val = subset_xy(X, y, val_idx)
    X_test, y_test = subset_xy(X, y, test_idx)
    key = {
        'X_train': X_train,
        'y_train' : y_train,
        'X_val' : X_val,
        'y_val' : y_val,
        'X_test' : X_test,
        'y_test' : y_test
    }
    return key

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    mean, std = fit_standardizer(splits['X_train'])

    X_train = add_bias_column(apply_standardizer(splits['X_train'], mean, std))
    X_val = add_bias_column(apply_standardizer(splits['X_val'], mean, std))
    X_test = add_bias_column(apply_standardizer(splits['X_test'], mean, std))

    std_splits = {
        'X_train': X_train,
        'y_train': splits['y_train'],
        'X_val': X_val,
        'y_val': splits['y_val'],
        'X_test': X_test,
        'y_test': splits['y_test'],
    }

    return std_splits, mean, std

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    mae = mean_absolute_error(y_true, y_pred)
    mse = root_mean_squared_error(y_true, y_pred)
    r2 = r_squared(y_true, y_pred)
    res_sum = residual_summary(y_true, y_pred)

    key = {
        'mae' : mae,
        'rmse' : mse,
        'r2' : r2,
        'residual_summary' : res_sum   
    }

    return key

# Step 24 - house_price_pipeline
def house_price_pipeline(
    X,
    y,
    ratio_num_idx,
    ratio_den_idx,
    cat_labels=None,
    iqr_k=1.5,
    train_ratio=0.7,
    val_ratio=0.15,
    seed=42,
):
    X_clean = prepare_cleaned_features(X, iqr_k=iqr_k)
    X_feat = assemble_feature_matrix(
        X_clean, ratio_num_idx, ratio_den_idx, cat_labels=cat_labels
    )

    splits = make_train_val_test(X_feat, y, train_ratio, val_ratio, seed)
    std_splits, _, _ = standardize_and_add_bias(splits)

    theta = ols_fit(std_splits['X_train'], std_splits['y_train'])

    y_val_pred = ols_predict(std_splits['X_val'], theta)
    y_test_pred = ols_predict(std_splits['X_test'], theta)

    val_metrics = evaluate_predictions(std_splits['y_val'], y_val_pred)
    test_metrics = evaluate_predictions(std_splits['y_test'], y_test_pred)

    return {
        'theta': theta,
        'y_test': std_splits['y_test'],
        'y_test_pred': y_test_pred,
        'test_metrics': test_metrics,
        'val_metrics': val_metrics,
    }

