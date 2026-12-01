"""
Reusable model evaluation, cross-validation, and ablation utilities
for the Portugal Real Estate price prediction project.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import (
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
import xgboost as xgb


def mape_euros_scorer(y_true_log, y_pred_log):
    """
    Mean Absolute Percentage Error, computed in real euros rather than
    on the log-transformed target. Converts predictions and true values
    back from log1p scale before scoring.
    """
    return mean_absolute_percentage_error(np.expm1(y_true_log), np.expm1(y_pred_log))


def rmse_euros_scorer(y_true_log, y_pred_log):
    """
    Root Mean Squared Error, computed in real euros rather than on the
    log-transformed target. Converts predictions and true values back
    from log1p scale before scoring.
    """
    return np.sqrt(mean_squared_error(np.expm1(y_true_log), np.expm1(y_pred_log)))


def medae_euros_scorer(y_true_log, y_pred_log):
    """
    Median Absolute Error, computed in real euros rather than on the
    log-transformed target. Robust to outliers compared to MAE/RMSE.
    """
    return median_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))


def run_cv(name, estimator, X, y, results_store, cv, scoring):
    """
    Runs cross-validation for a given estimator/pipeline and stores the
    mean and standard deviation of each scoring metric in results_store,
    keyed by `name`. Prints a one-line summary (MAPE ± std) as it runs.

    Parameters:
        name: label for this run, used as the results_store key and in the printout
        estimator: a fitted-or-unfitted sklearn Pipeline/estimator to evaluate
        X, y: features and target to cross-validate on
        results_store: dict to write results into (mutated in place)
        cv: a cross-validation splitter (e.g. KFold(...))
        scoring: a dict of scorer name -> sklearn scorer, passed to cross_validate
    """
    from sklearn.model_selection import cross_validate

    cv_res = cross_validate(estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    results_store[name] = {
        "RMSE_log": -cv_res["test_RMSE_log"].mean(),
        "RMSE_log_std": cv_res["test_RMSE_log"].std(),
        "R2": cv_res["test_R2"].mean(),
        "R2_std": cv_res["test_R2"].std(),
        "MAPE_euros": -cv_res["test_MAPE_euros"].mean(),
        "MAPE_euros_std": cv_res["test_MAPE_euros"].std(),
        "MedAE_euros": -cv_res["test_MedAE_euros"].mean(),
        "MedAE_euros_std": cv_res["test_MedAE_euros"].std(),
    }
    print(
        f"{name}: MAPE_euros={results_store[name]['MAPE_euros']:.4f} ± {results_store[name]['MAPE_euros_std']:.3f}"
    )


def run_ablation(
    candidates_to_test,
    X,
    y,
    categorical_cols,
    loc_cols,
    best_params_dict,
    baseline_pipeline,
    cv,
    scoring,
):
    """
    Ablation study for XGBoost: evaluates a baseline (all features) pipeline,
    then re-evaluates once per candidate column with that column dropped,
    reusing the same tuned hyperparameters throughout. Rebuilds the
    ColumnTransformer per candidate so it doesn't reference a column that's
    no longer present in X.

    Parameters:
        candidates_to_test: list of column names to try dropping, one at a time
        X, y: full feature dataframe and target (e.g. X_train_t, y_train_t)
        categorical_cols: list of categorical column names used by the ColumnTransformer
        loc_cols: list of location column names (e.g. ['Town', 'City'])
        best_params_dict: dict of tuned hyperparameters (with 'model__' prefixes)
        baseline_pipeline: the full baseline preprocessing+model Pipeline to evaluate as-is
        cv: a cross-validation splitter (e.g. KFold(...))
        scoring: a dict of scorer name -> sklearn scorer, passed to run_cv

    Returns:
        A DataFrame of results (baseline + each ablation), sorted by MAPE_euros.
    """
    ablation_results = {}

    def build_pipeline(current_categorical_cols, current_loc_cols):
        transformer = ColumnTransformer(
            transformers=[
                (
                    "cat_encode",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                    current_categorical_cols + current_loc_cols,
                ),
            ],
            remainder="passthrough",
        )
        model = xgb.XGBRegressor(
            random_state=42, enable_categorical=True, tree_method="hist"
        )
        pipe = Pipeline(
            [
                ("column_transform", transformer),
                ("model", model),
            ]
        )
        pipe.set_params(**best_params_dict)
        return pipe

    baseline_pipeline.set_params(**best_params_dict)
    run_cv(
        "Baseline (all features)",
        baseline_pipeline,
        X,
        y,
        ablation_results,
        cv,
        scoring,
    )

    for col in candidates_to_test:
        X_variant = X.drop(columns=[col]) if col in X.columns else X.copy()

        cat_cols_variant = [c for c in categorical_cols if c != col]
        loc_cols_variant = [c for c in loc_cols if c != col]

        pipe = build_pipeline(cat_cols_variant, loc_cols_variant)
        run_cv(f"Without {col}", pipe, X_variant, y, ablation_results, cv, scoring)

    return pd.DataFrame(ablation_results).T.sort_values("MAPE_euros")


def evaluate(preds_log, label, y_true_actual):
    """
    Prints MAPE and R2 (in real euros) for a set of log-scale predictions
    against known actual (non-log) prices.

    Parameters:
        preds_log: model predictions on the log1p(Price) scale
        label: a short name for this evaluation, used in the printout
        y_true_actual: the true prices in real euros (already expm1'd)
    """
    preds_euros = np.expm1(preds_log)
    mape = mean_absolute_percentage_error(y_true_actual, preds_euros)
    r2 = r2_score(y_true_actual, preds_euros)
    print(f"{label}: MAPE={mape:.4f}, R2={r2:.4f}")
