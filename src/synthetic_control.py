"""
Synthetic Control Methods for Causal Inference
Simple, readable implementation for portfolio demonstration.

Author: Imad Nizami
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# STEP 1: DATA PREPARATION
# ============================================================

def prepare_data(df, treated_unit, outcome_col, unit_col, time_col):
    """
    Convert long-format panel data into matrices for synthetic control.
    
    Think of it like a pivot table:
    - Rows = time periods (years)
    - Columns = units (states)
    - Values = outcome (cigarette sales)
    
    Returns
    -------
    y_treated : array of the treated unit's outcomes over time
    X_control : matrix where each column is a control unit's outcomes
    time_index : the time values (years)
    control_names : list of control unit names
    """
    # Pivot from long to wide format
    wide = df.pivot(index=time_col, columns=unit_col, values=outcome_col)
    
    # Pull out treated unit as a separate array
    y_treated = wide[treated_unit].values
    
    # Everything else is the control pool (donor pool)
    control_names = [c for c in wide.columns if c != treated_unit]
    X_control = wide[control_names].values
    
    time_index = wide.index
    
    return y_treated, X_control, time_index, control_names


# ============================================================
# STEP 2: FIND THE WEIGHTS
# ============================================================

def find_weights_constrained(y_pre, X_pre):
    """
    Find weights for the classic synthetic control method.
    
    We want to find weights w1, w2, ..., wJ (one per control state)
    that make the weighted average of control states match the 
    treated state as closely as possible BEFORE the intervention.
    
    Rules:
    - All weights must be >= 0 (no negative contributions)
    - All weights must sum to 1 (it's a weighted average)
    
    This is just an optimization problem:
    minimize sum((y_treated - X_control @ weights)^2)
    subject to: weights >= 0, sum(weights) = 1
    """
    n_controls = X_pre.shape[1]
    
    # Start with equal weights as initial guess
    w_start = np.ones(n_controls) / n_controls
    
    # The thing we're minimizing: squared difference between
    # treated unit and weighted combo of control units
    def objective(w):
        synthetic = X_pre @ w  # weighted average of control states
        return np.sum((y_pre - synthetic) ** 2)
    
    # Constraints
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1}  # weights sum to 1
    ]
    bounds = [(0, 1) for _ in range(n_controls)]  # each weight between 0 and 1
    
    # Run the optimizer
    result = minimize(
        objective, w_start, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12}
    )
    
    return result.x


def find_weights_ridge(y_pre, X_pre, alpha=1.0):
    """
    Find weights using Ridge regression (simpler alternative).
    
    Ridge adds a penalty to prevent overfitting. Unlike constrained SCM,
    weights CAN be negative and don't have to sum to 1.
    Good as a comparison/robustness check.
    """
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X_pre, y_pre)
    return model.coef_


# ============================================================
# STEP 3: ESTIMATE TREATMENT EFFECT
# ============================================================

def estimate_effect(y_treated, X_control, weights, time_index, intervention_time):
    """
    Calculate the treatment effect at each time period.
    
    Treatment effect = actual outcome - synthetic outcome
    
    If the intervention REDUCED the outcome (like a cigarette tax
    reducing smoking), the treatment effect will be negative.
    """
    # Build the synthetic unit: weighted average of control states
    y_synthetic = X_control @ weights
    
    # Treatment effect = actual - synthetic
    effect = y_treated - y_synthetic
    
    # Package into a nice DataFrame
    results = pd.DataFrame({
        "year": time_index,
        "actual": y_treated,
        "synthetic": y_synthetic,
        "effect": effect,
        "post_intervention": time_index >= intervention_time,
    })
    results = results.set_index("year")
    
    return results


# ============================================================
# STEP 4: PLACEBO TESTS (Statistical Inference)
# ============================================================

def run_placebo_tests(df, treated_unit, outcome_col, unit_col, time_col, intervention_time):
    """
    Run placebo tests across ALL units for statistical inference.
    
    The idea: if we apply the synthetic control method to a state
    that did NOT receive the treatment, we should see NO effect.
    If California's effect is much bigger than all the placebo 
    effects, then the effect is statistically significant.
    
    This is like a permutation test / randomization inference.
    
    Returns
    -------
    all_effects : dict mapping each state to its effect series
    p_value : fraction of states with effect >= California's
    rmspe_ratios : dict of post/pre RMSPE ratios (higher = bigger effect)
    """
    all_units = df[unit_col].unique()
    all_effects = {}
    rmspe_ratios = {}
    
    for unit in all_units:
        try:
            # Prepare data treating this unit as "treated"
            y, X, time_idx, controls = prepare_data(
                df, unit, outcome_col, unit_col, time_col
            )
            
            # Split into pre and post
            pre_mask = time_idx < intervention_time
            y_pre = y[pre_mask]
            X_pre = X[pre_mask]
            
            # Find weights
            weights = find_weights_constrained(y_pre, X_pre)
            
            # Get treatment effect
            results = estimate_effect(y, X, weights, time_idx, intervention_time)
            all_effects[unit] = results["effect"]
            
            # Calculate RMSPE ratio (post / pre)
            # Higher ratio = bigger effect relative to pre-treatment fit
            pre_rmspe = np.sqrt(np.mean(results.loc[~results["post_intervention"], "effect"] ** 2))
            post_rmspe = np.sqrt(np.mean(results.loc[results["post_intervention"], "effect"] ** 2))
            
            if pre_rmspe > 0:
                rmspe_ratios[unit] = post_rmspe / pre_rmspe
            else:
                rmspe_ratios[unit] = np.inf
                
        except Exception:
            # Some states might fail (not enough data, etc.)
            continue
    
    # Calculate p-value:
    # What fraction of states have an RMSPE ratio >= California's?
    treated_ratio = rmspe_ratios.get(treated_unit, 0)
    n_units = len(rmspe_ratios)
    n_as_extreme = sum(1 for r in rmspe_ratios.values() if r >= treated_ratio)
    p_value = n_as_extreme / n_units if n_units > 0 else 1.0
    
    return all_effects, p_value, rmspe_ratios


# ============================================================
# STEP 5: PRE-INTERVENTION VALIDATION
# ============================================================

def validate_pre_intervention(df, treated_unit, outcome_col, unit_col, time_col, 
                               intervention_time, holdout_years=5):
    """
    Check if the model generalizes BEFORE trusting post-intervention estimates.
    
    How it works:
    1. Take the pre-intervention data (e.g., 1970-1987)
    2. Hold out the last 5 years (1983-1987) as a "test set"
    3. Train on earlier years (1970-1982) only
    4. See if the synthetic control accurately predicts 1983-1987
    
    If it can't even predict known pre-intervention data,
    we shouldn't trust its post-intervention counterfactual.
    """
    # Get all pre-intervention years
    all_times = sorted(df[time_col].unique())
    pre_times = [t for t in all_times if t < intervention_time]
    
    # Set the "fake" intervention point
    fake_intervention = pre_times[-holdout_years]
    
    # Only use pre-intervention data
    pre_df = df[df[time_col] < intervention_time]
    
    # Prepare data
    y, X, time_idx, controls = prepare_data(
        pre_df, treated_unit, outcome_col, unit_col, time_col
    )
    
    # Split: train on data before fake intervention
    train_mask = time_idx < fake_intervention
    y_train = y[train_mask]
    X_train = X[train_mask]
    
    # Find weights using ONLY training data
    weights = find_weights_constrained(y_train, X_train)
    
    # Predict for ALL pre-intervention periods (including holdout)
    y_synthetic = X @ weights
    
    # Calculate error on the holdout period
    holdout_mask = time_idx >= fake_intervention
    holdout_actual = y[holdout_mask]
    holdout_predicted = y_synthetic[holdout_mask]
    
    holdout_rmse = np.sqrt(np.mean((holdout_actual - holdout_predicted) ** 2))
    holdout_mape = np.mean(np.abs((holdout_actual - holdout_predicted) / holdout_actual)) * 100
    
    return {
        "fake_intervention": fake_intervention,
        "holdout_rmse": holdout_rmse,
        "holdout_mape_pct": holdout_mape,
        "time_index": time_idx,
        "actual": y,
        "synthetic": y_synthetic,
        "holdout_mask": holdout_mask,
    }