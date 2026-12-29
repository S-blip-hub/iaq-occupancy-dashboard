"""Train every occupancy model the same way and log each run to MLflow.

    python track_models.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # compare the runs in a browser

Each model gets time-series cross-validation inside the training period. Its threshold comes from the last
20% of that period, and the test months are scored once.
"""
import json
import mlflow, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from data import NAMES, build
from neural_net import best_threshold, scores

MODELS = {
    "logistic regression": lambda w: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random forest": lambda w: RandomForestClassifier(400, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=2, random_state=0),
    "gradient boosting": lambda w: HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=60,
                                                                  l2_regularization=5, class_weight="balanced", random_state=0),
    "xgboost depth 3": lambda w: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05, min_child_weight=20, subsample=.8,
                                               colsample_bytree=.8, reg_lambda=5, scale_pos_weight=w, n_jobs=2, random_state=0),
    "xgboost depth 5": lambda w: XGBClassifier(n_estimators=300, max_depth=5, learning_rate=.03, min_child_weight=40, subsample=.8,
                                               colsample_bytree=.6, reg_lambda=10, scale_pos_weight=w, n_jobs=2, random_state=0),
}


def main():
    values, rows, y, train = build()
    X = pd.DataFrame(values[rows], columns=NAMES); X = X.fillna(X[train].median())
    Xa, ya, Xb, yb = X[train], y[train], X[~train], y[~train]
    weight, k, table = float((ya == 0).sum() / (ya == 1).sum()) ** .5, int(.8 * len(ya)), {}
    mlflow.set_tracking_uri("sqlite:///mlflow.db"); mlflow.set_experiment("occupancy")
    for name, make in MODELS.items():
        with mlflow.start_run(run_name=name):
            cv = cross_val_score(make(weight), Xa, ya, cv=TimeSeriesSplit(5), scoring="average_precision").mean()
            t = best_threshold(ya[k:], make(weight).fit(Xa[:k], ya[:k]).predict_proba(Xa[k:])[:, 1])
            model = make(weight).fit(Xa, ya)
            s = scores(yb, model.predict_proba(Xb)[:, 1], t)
            mlflow.log_params({"model": name, "threshold": round(float(t), 2), "train_rows": len(ya), "test_rows": len(yb), "features": X.shape[1]})
            mlflow.log_metrics({"cv_average_precision": cv, **{"test_" + a: float(v) for a, v in s.items()}})
            table[name] = {"cv_average_precision": float(cv), **{a: float(v) for a, v in s.items()}}
            if name.startswith("xgboost"):
                import shap
                impact = np.abs(shap.TreeExplainer(model).shap_values(Xb)).mean(0)
                table[name]["shap_share"] = {a: float(b) for a, b in sorted(zip(NAMES, impact / impact.sum()), key=lambda z: -z[1])}
                mlflow.log_dict(table[name]["shap_share"], "shap_share.json")
    n = json.load(open("nn_metrics.json"))
    with mlflow.start_run(run_name="neural network"):
        mlflow.log_param("model", n["chosen"]); mlflow.log_metrics({"cv_average_precision": max(n["cv_average_precision"].values()), **{"test_" + a: v for a, v in n["test_mean"].items() if a != "threshold"}})
    json.dump(table, open("tracked_metrics.json", "w"), indent=2)
    print(pd.DataFrame(table).T.drop(columns="shap_share").astype(float).round(3).to_string())
    print({a: {k: round(v, 2) for k, v in list(b["shap_share"].items())[:6]} for a, b in table.items() if "shap_share" in b})


if __name__ == "__main__":
    main()
