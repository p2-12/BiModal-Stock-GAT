"""Training service helpers for node-level graph models.

Purpose:
    Encapsulate fit-loop logic, early stopping, and dataset split handling.
Inputs/Outputs:
    Input is a torch model plus graph snapshot dataset; output is TrainResult,
    split indices, classification thresholds, and the test loader.
Assumptions:
    Regression targets come from graph dataset tensors where the last horizon is
    commonly used for class labeling; feature index conventions are defined in
    ``src/data/graph_dataset.py`` (e.g., log-return at feature position 0).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from src.data.price_features import FEATURE_COLS
from src.data.scaling import PriceFeatureScaler

from .labels import thresholds_from_train, to_3class_labels


@dataclass
class TrainResult:
    best_state_dict: dict[str, torch.Tensor] | None
    history: dict[str, list[float]]
    scaler: PriceFeatureScaler | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_time_splits(
    n: int,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    dates: list[str] | None = None,
    embargo_days: int = 0,
):
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    idx = np.arange(n)
    tr = idx[:n_train]
    va = idx[n_train : n_train + n_val]
    te = idx[n_train + n_val :]
    if dates is None or embargo_days <= 0 or len(dates) != n:
        return tr, va, te

    d = np.asarray(dates, dtype="datetime64[D]")
    train_cutoff = d[tr[-1]] + np.timedelta64(embargo_days, "D") if len(tr) else d[0]
    va = va[d[va] > train_cutoff]
    if len(va):
        val_cutoff = d[va[-1]] + np.timedelta64(embargo_days, "D")
    else:
        val_cutoff = train_cutoff
    te = te[d[te] > val_cutoff]
    return tr, va, te


def scalar_regression_target(y_reg: torch.Tensor) -> torch.Tensor:
    if y_reg.ndim == 1:
        return y_reg
    if y_reg.ndim == 2:
        return y_reg[:, -1]
    return y_reg.view(-1)


def model_logits_and_return(out):
    if isinstance(out, dict):
        return out["logits"], out.get("pred_return")
    return out, None


def valid_target_mask(data, target: torch.Tensor | None = None) -> torch.Tensor:
    if hasattr(data, "label_mask"):
        mask: torch.Tensor = data.label_mask.view(-1).bool()
        return mask
    size = int(target.numel()) if target is not None else int(data.y.view(-1).numel())
    return torch.ones(size, dtype=torch.bool, device=data.y.device)


def prepare_data_item(data, task, lo=None, hi=None, scaler: PriceFeatureScaler | None = None):
    if not hasattr(data, "y_reg"):
        data.y_reg = data.y.clone()
    if scaler is not None:
        price_mask = data.price_mask if hasattr(data, "price_mask") else None
        data.price = scaler.transform_tensor(data.price, price_mask)
    if task in {"classify", "dual"}:
        y = scalar_regression_target(data.y_reg).detach().cpu().numpy()
        data.y = torch.tensor(to_3class_labels(y, lo, hi), dtype=torch.long)
    return data


def train_node_model(
    model,
    dataset,
    task,
    batch_size,
    epochs,
    lr,
    weight_decay,
    patience,
    label_mode="std",
    threshold_k=0.5,
    regression_loss_weight=0.2,
    device=None,
    splits=None,
    embargo_days=0,
    scaler: PriceFeatureScaler | None = None,
    print_every=1,
    logger=None,
):
    device = device or pick_device()
    dates = getattr(getattr(dataset, "arr", None), "dates", None)
    tr_idx, va_idx, te_idx = (
        splits
        if splits is not None
        else make_time_splits(len(dataset), dates=dates, embargo_days=embargo_days)
    )
    lo = hi = None
    if task in {"classify", "dual"}:
        train_values = []
        for index in tr_idx:
            item = dataset[int(index)]
            target = item.y.view(-1)
            train_values.append(target[valid_target_mask(item, target)].detach().cpu().numpy())
        train_future = np.concatenate(train_values)
        lo, hi = thresholds_from_train(train_future, mode=label_mode, k=threshold_k)

    scaler = scaler or PriceFeatureScaler.fit_dataset(dataset, tr_idx, FEATURE_COLS)

    tr_loader = DataLoader(
        [prepare_data_item(dataset[i], task, lo, hi, scaler) for i in tr_idx],
        batch_size=batch_size,
        shuffle=True,
    )
    va_loader = DataLoader(
        [prepare_data_item(dataset[i], task, lo, hi, scaler) for i in va_idx],
        batch_size=batch_size,
        shuffle=False,
    )
    te_loader = DataLoader(
        [prepare_data_item(dataset[i], task, lo, hi, scaler) for i in te_idx],
        batch_size=batch_size,
        shuffle=False,
    )
    model = model.to(device)
    cls_criterion = nn.CrossEntropyLoss()
    reg_criterion = nn.MSELoss()
    if task not in {"classify", "regress", "dual"}:
        raise ValueError("task must be one of {'classify', 'regress', 'dual'}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    bad = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        nb = 0
        for batch in tr_loader:
            batch = batch.to(device)
            opt.zero_grad()
            out = model(
                batch.price,
                batch.text,
                batch.text_mask,
                batch.edge_index,
                batch.edge_attr,
                price_mask=getattr(batch, "price_mask", None),
            )
            logits, pred_return = model_logits_and_return(out)
            target_return = scalar_regression_target(batch.y_reg)
            target_mask = valid_target_mask(batch, target_return)
            if not target_mask.any():
                continue
            if task == "classify":
                loss = cls_criterion(logits[target_mask], batch.y.view(-1)[target_mask])
            elif task == "regress":
                reg_out = pred_return if pred_return is not None else logits.view(-1)
                loss = reg_criterion(reg_out[target_mask], target_return[target_mask])
            else:
                if pred_return is None:
                    raise RuntimeError("dual task requires model to return pred_return")
                loss = cls_criterion(
                    logits[target_mask], batch.y.view(-1)[target_mask]
                ) + regression_loss_weight * reg_criterion(
                    pred_return[target_mask], target_return[target_mask]
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
            nb += 1
        tr_loss /= max(1, nb)
        model.eval()
        va_loss = 0.0
        nb = 0
        with torch.no_grad():
            for batch in va_loader:
                batch = batch.to(device)
                out = model(
                    batch.price,
                    batch.text,
                    batch.text_mask,
                    batch.edge_index,
                    batch.edge_attr,
                    price_mask=getattr(batch, "price_mask", None),
                )
                logits, pred_return = model_logits_and_return(out)
                target_return = scalar_regression_target(batch.y_reg)
                target_mask = valid_target_mask(batch, target_return)
                if not target_mask.any():
                    continue
                if task == "classify":
                    loss = cls_criterion(logits[target_mask], batch.y.view(-1)[target_mask])
                elif task == "regress":
                    reg_out = pred_return if pred_return is not None else logits.view(-1)
                    loss = reg_criterion(reg_out[target_mask], target_return[target_mask])
                else:
                    if pred_return is None:
                        raise RuntimeError("dual task requires model to return pred_return")
                    loss = cls_criterion(
                        logits[target_mask], batch.y.view(-1)[target_mask]
                    ) + regression_loss_weight * reg_criterion(
                        pred_return[target_mask], target_return[target_mask]
                    )
                va_loss += loss.item()
                nb += 1
        va_loss /= max(1, nb)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        if print_every and (epoch % print_every == 0 or epoch == 1 or epoch == epochs):
            (logger.info if logger else print)(
                f"Epoch {epoch:03d} | train_loss={tr_loss:.6f} | val_loss={va_loss:.6f}"
            )
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            if print_every:
                (logger.info if logger else print)(
                    f"Early stopping at epoch {epoch} (patience={patience})"
                )
            break
    return (
        TrainResult(best_state_dict=best_state, history=history, scaler=scaler),
        (tr_idx, va_idx, te_idx),
        (lo, hi),
        te_loader,
    )
