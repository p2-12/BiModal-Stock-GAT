from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.train.labels import to_3class_labels


@dataclass(frozen=True)
class BaselineResult:
    name: str
    metrics: dict[str, float]


def _flatten_samples(dataset, indices):
    xs = []
    ys = []
    rs = []
    for idx in indices:
        data = dataset[int(idx)]
        # Last timestep features are a compact tabular baseline over node samples.
        x = data.price[:, -1, :].detach().cpu().numpy()
        r = data.y.detach().cpu().numpy()
        mask = (
            data.label_mask.view(-1).detach().cpu().numpy().astype(bool)
            if hasattr(data, "label_mask")
            else np.ones(r.reshape(-1).shape, dtype=bool)
        )
        xs.append(x[mask])
        rs.append(r[mask])
        ys.append(r[mask])
    return np.vstack(xs), np.concatenate(ys), np.concatenate(rs)


def run_tabular_baselines(dataset, splits, thresholds) -> list[BaselineResult]:
    tr_idx, _va_idx, te_idx = splits
    lo, hi = thresholds
    x_train, y_train_ret, _ = _flatten_samples(dataset, tr_idx)
    x_test, y_test_ret, _ = _flatten_samples(dataset, te_idx)
    y_train_cls = to_3class_labels(y_train_ret, lo, hi)
    y_test_cls = to_3class_labels(y_test_ret, lo, hi)

    results = []
    cls = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", multi_class="auto"),
    )
    cls.fit(x_train, y_train_cls)
    pred_cls = cls.predict(x_test)
    results.append(
        BaselineResult(
            "logistic_last_step",
            {"accuracy": float(accuracy_score(y_test_cls, pred_cls))},
        )
    )

    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    reg.fit(x_train, y_train_ret)
    pred_ret = reg.predict(x_test)
    results.append(
        BaselineResult(
            "ridge_last_step",
            {"mae": float(mean_absolute_error(y_test_ret, pred_ret))},
        )
    )

    try:
        from xgboost import XGBClassifier

        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            eval_metric="mlogloss",
        )
        xgb.fit(x_train, y_train_cls)
        pred_xgb = xgb.predict(x_test)
        results.append(
            BaselineResult(
                "xgboost_last_step",
                {"accuracy": float(accuracy_score(y_test_cls, pred_xgb))},
            )
        )
    except Exception:
        results.append(BaselineResult("xgboost_last_step", {"skipped": 1.0}))

    return results
