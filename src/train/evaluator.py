"""Evaluation service helpers for collecting model outputs and metrics.

Purpose: centralize test-time forward passes for classification/regression.
Inputs/Outputs: receives model, dataloader, and task; returns numpy arrays.
Assumptions: loaders carry ``price/text/text_mask/edge_*`` tensors.
"""

from __future__ import annotations

import numpy as np
import torch

from .trainer import model_logits_and_return, scalar_regression_target, valid_target_mask


def collect_batch_outputs(model, loader, device, task):
    ys = []
    yregs = []
    preds = []
    probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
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
            target_return = (
                scalar_regression_target(batch.y_reg) if hasattr(batch, "y_reg") else None
            )
            target_mask = valid_target_mask(batch, target_return)
            if hasattr(batch, "y"):
                ys.append(batch.y.view(-1)[target_mask].detach().cpu().numpy())
            if target_return is not None:
                yregs.append(target_return[target_mask].detach().cpu().numpy())
            if task in {"classify", "dual"}:
                p = torch.softmax(logits[target_mask], dim=-1)
                probs.append(p.detach().cpu().numpy())
                preds.append(logits[target_mask].argmax(dim=-1).detach().cpu().numpy())
            else:
                reg_out = pred_return if pred_return is not None else logits.view(-1)
                preds.append(reg_out[target_mask].detach().cpu().numpy())
    return (
        np.concatenate(ys) if ys else None,
        np.concatenate(yregs) if yregs else None,
        np.concatenate(preds) if preds else None,
        np.concatenate(probs) if probs else None,
    )
