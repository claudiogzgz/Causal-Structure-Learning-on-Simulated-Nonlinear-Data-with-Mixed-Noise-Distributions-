### gp_residuals.py: trains per-variable Exact GPs and returns test residuals ###
# - set_gpytorch_jitter(): baseline numerical jitter.
# - _with_extra_stability(): context to temporarily raise jitter on retry.
# - train_gp_return_dist_info(...): Dask-delayed; mini-batch trains a single GP,
#   runs test inference, returns {"dataset_idx","var_idx","residuals","true_values"}.
#   Robust: retry once with higher jitter; otherwise return empty arrays (safe NaN downstream).
# - process_single_dataset(...): schedules one task per variable, computes in parallel,
#   shows tqdm progress, and returns a list of those result dicts.

import torch
import gpytorch
from dask import delayed, compute
from tqdm import tqdm

# >>> Extra imports used only by the new safety/placeholder logic
import numpy as np
import contextlib

def set_gpytorch_jitter():
    """Set GPyTorch jitter values to improve numerical stability."""
    gpytorch.settings.cholesky_jitter._set_value(1e-3, 1e-3, 1e-3)

# >>> Temporary higher-jitter context for retrying unstable factorizations
@contextlib.contextmanager
def _with_extra_stability(jitter=1e-2):
    """
    Temporarily increases Cholesky jitter inside the 'with' block.
    Keeps your default settings elsewhere unchanged.
    """
    with gpytorch.settings.cholesky_jitter(jitter):
        yield

@delayed
def train_gp_return_dist_info(
    dataset_idx,
    var_idx,
    model,
    likelihood,
    train_loader,
    data,
    device,
    training_iterations=10
):
    """
    Trains a single GP model for one variable and returns residuals and true values.
    """
    print(f"\n--- Training model for dataset {dataset_idx}, variable {var_idx} ---")

    # >>> Small helper so we don't duplicate return dicts on failure
    def _placeholder_result(error_msg=None):
        return {
            "dataset_idx": dataset_idx,
            "var_idx": var_idx,
            "residuals": np.array([]),   # empty -> downstream NOV should become NaN
            "true_values": np.array([]),
            "failed": True,
            "error": str(error_msg) if error_msg else None,
        }

    # >>> Wrap original training/eval in try, then retry once with higher jitter
    try:
        # ===== ORIGINAL TRAINING BLOCK =====
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

        for _ in range(training_iterations):
            for train_x, train_y in train_loader:
                train_x = train_x.to(device).to(dtype=torch.float64)
                train_y = train_y.to(device).to(dtype=torch.float64)

                model.set_train_data(inputs=train_x, targets=train_y, strict=False)

                with gpytorch.settings.fast_pred_samples():
                    optimizer.zero_grad()
                    output = model(train_x)
                    loss = (
                        torch.stack([-mll(out, train_y) for out in output]).mean()
                        if isinstance(output, list)
                        else -mll(output, train_y).mean()
                    )
                    loss.backward()
                    optimizer.step()

        # ===== ORIGINAL INFERENCE BLOCK =====
        model.eval()
        likelihood.eval()
        X_test = data["X_test"].to(device).to(dtype=torch.float64)
        y_test = data["y_test"].to(device).to(dtype=torch.float64)

        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            full_output = model(X_test)
            predicted_means = (
                torch.stack([o.mean for o in full_output]).mean(dim=0)
                if isinstance(full_output, list)
                else full_output.mean
            )

        residuals = (y_test - predicted_means).cpu().numpy()
        true_values = y_test.cpu().numpy()

        return {
            "dataset_idx": dataset_idx,
            "var_idx": var_idx,
            "residuals": residuals,
            "true_values": true_values
        }

    except Exception as e_first:
        # >>> Retry once with higher jitter; if that fails, return placeholder
        try:
            with _with_extra_stability(jitter=1e-2):
                # === RETRY: TRAIN ===
                model.train()
                likelihood.train()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
                mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

                for _ in range(training_iterations):
                    for train_x, train_y in train_loader:
                        train_x = train_x.to(device).to(dtype=torch.float64)
                        train_y = train_y.to(device).to(dtype=torch.float64)

                        model.set_train_data(inputs=train_x, targets=train_y, strict=False)

                        with gpytorch.settings.fast_pred_samples():
                            optimizer.zero_grad()
                            output = model(train_x)
                            loss = (
                                torch.stack([-mll(out, train_y) for out in output]).mean()
                                if isinstance(output, list)
                                else -mll(output, train_y).mean()
                            )
                            loss.backward()
                            optimizer.step()

                # === RETRY: INFERENCE ===
                model.eval()
                likelihood.eval()
                X_test = data["X_test"].to(device).to(dtype=torch.float64)
                y_test = data["y_test"].to(device).to(dtype=torch.float64)

                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    full_output = model(X_test)
                    predicted_means = (
                        torch.stack([o.mean for o in full_output]).mean(dim=0)
                        if isinstance(full_output, list)
                        else full_output.mean
                    )

                residuals = (y_test - predicted_means).cpu().numpy()
                true_values = y_test.cpu().numpy()

                return {
                    "dataset_idx": dataset_idx,
                    "var_idx": var_idx,
                    "residuals": residuals,
                    "true_values": true_values
                }
        except Exception as e_retry:
            # last resort: return a safe placeholder so the pipeline keeps going
            return _placeholder_result(error_msg=f"first:{e_first} | retry:{e_retry}")

def process_single_dataset(
    model_dict,
    likelihood_dict,
    loader_dict,
    split_dict,
    device,
    training_iterations=10,
    dataset_idx=0
):
    """
    Trains GP models for all variables in a single dataset using explicit arguments.
    Returns a list of dicts: one per variable, with residuals and true values.
    """
    delayed_tasks = []

    for var_idx in model_dict:
        model = model_dict[var_idx].to(dtype=torch.float64)
        likelihood = likelihood_dict[var_idx].to(dtype=torch.float64)
        train_loader = loader_dict[var_idx]
        data = split_dict[var_idx]

        task = train_gp_return_dist_info(
            dataset_idx,
            var_idx,
            model,
            likelihood,
            train_loader,
            data,
            device,
            training_iterations
        )
        delayed_tasks.append(task)

    results = list(tqdm(compute(*delayed_tasks), total=len(delayed_tasks)))
    return results