"""Course alignment script implementing OOB error, permutation importance, Logistic Regression, AdaBoost, and HistGradientBoosting with early stopping."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLS, FEATURE_LABELS, TARGET_COL

DATA_PATH = ROOT / "data" / "processed" / "enaho2024_features.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def eval_metrics(y_true: pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    """Compute binary classification metrics at default 0.50 threshold."""
    y_pred = (y_prob >= 0.50).astype(int)
    return {
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    strat_key = df[TARGET_COL].astype(str) + "_" + df["es_puno"].astype(str)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=strat_key)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]
    puno_mask = test_df["es_puno"] == 1
    X_puno, y_puno = X_test[puno_mask], y_test[puno_mask]

    # 1. Course-aligned models
    log_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    adaboost = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42),
        n_estimators=150,
        learning_rate=0.1,
        random_state=42,
    )
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=500,
        early_stopping=True,
        class_weight="balanced",
        random_state=42,
    )
    rf_oob = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=5,
        class_weight="balanced",
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )

    course_models = {
        "Regresión Logística (Lineal Base)": log_reg,
        "AdaBoost (Árboles prof. 3)": adaboost,
        "HistGradientBoosting (Parada temprana)": hgb,
        "Random Forest (con OOB)": rf_oob,
    }

    rows = []
    for name, model in course_models.items():
        model.fit(X_train, y_train)
        prob_nac = model.predict_proba(X_test)[:, 1]
        prob_puno = model.predict_proba(X_puno)[:, 1]

        m_nac = eval_metrics(y_test, prob_nac)
        m_puno = eval_metrics(y_puno, prob_puno)

        extra = ""
        if name.startswith("HistGradientBoosting"):
            extra = f"Parada temprana en {model.n_iter_} iteraciones"
        elif name.startswith("Random Forest"):
            oob_auc = roc_auc_score(y_train, model.oob_decision_function_[:, 1])
            extra = f"OOB Acc={model.oob_score_:.4f}, OOB AUC={oob_auc:.4f}"

        rows.append(
            {
                "Modelo": name,
                "ROC_AUC_Peru": m_nac["ROC_AUC"],
                "F1_Peru": m_nac["F1_Score"],
                "Recall_Peru": m_nac["Recall"],
                "ROC_AUC_Puno": m_puno["ROC_AUC"],
                "F1_Puno": m_puno["F1_Score"],
                "Recall_Puno": m_puno["Recall"],
                "Nota": extra,
            }
        )

    course_df = pd.DataFrame(rows)
    course_df.to_csv(OUT_DIR / "oob_and_course_models.csv", index=False)

    # 2. OOB Error Curve: Bagging vs Random Forest (Figura 1b concept from PDF)
    n_trees_list = [20, 40, 60, 100, 150, 200]
    bag_oob_err = []
    rf_oob_err = []
    for n_trees in n_trees_list:
        bag = BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=14, class_weight="balanced", random_state=42),
            n_estimators=n_trees,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        ).fit(X_train, y_train)
        rf_tmp = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        ).fit(X_train, y_train)
        bag_oob_err.append(1.0 - bag.oob_score_)
        rf_oob_err.append(1.0 - rf_tmp.oob_score_)

    # 3. Permutation Importance on Test Set (Random Forest)
    perm = permutation_importance(
        rf_oob,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "Variable": FEATURE_COLS,
            "Etiqueta": [FEATURE_LABELS[c] for c in FEATURE_COLS],
            "Importancia_Permutacion_AUC": np.round(perm.importances_mean, 5),
            "Desviacion": np.round(perm.importances_std, 5),
        }
    ).sort_values("Importancia_Permutacion_AUC", ascending=False)
    perm_df.to_csv(OUT_DIR / "permutation_importance.csv", index=False)

    # 4. Combined 2-panel figure: OOB error curve + Top 10 Permutation Importance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    axes[0].plot(n_trees_list, bag_oob_err, marker="o", color="#e67e22", linewidth=2.2, label="Bagging (OOB)")
    axes[0].plot(n_trees_list, rf_oob_err, marker="s", color="#16a085", linewidth=2.2, label="Bosque Aleatorio (OOB)")
    axes[0].set_xlabel("Número de árboles (B)")
    axes[0].set_ylabel("Error Fuera de Bolsa (1 - Accuracy OOB)")
    axes[0].set_title("Estabilización del Error OOB: Bagging vs. Bosque Aleatorio", fontweight="bold")
    axes[0].legend(loc="upper right")

    top10 = perm_df.head(10).iloc[::-1]
    bars = axes[1].barh(top10["Etiqueta"], top10["Importancia_Permutacion_AUC"], color="#2b5c8f")
    for bar in bars:
        w = bar.get_width()
        axes[1].text(w + 0.0005, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5)
    axes[1].set_xlabel("Caída en ROC-AUC de prueba al permutar la variable")
    axes[1].set_title("Top 10 Importancia por Permutación (Datos de Prueba)", fontweight="bold")
    axes[1].set_xlim(0, top10["Importancia_Permutacion_AUC"].max() * 1.22)

    plt.suptitle("Alineación con Lectura del Curso: Error OOB e Importancia por Permutación (ENAHO 2024)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "10_oob_y_permutacion.png", dpi=160)
    plt.close(fig)

    print("=== MODELOS ADICIONALES Y OOB (LECTURA DEL CURSO) ===")
    print(course_df.to_string(index=False))
    print("\n=== TOP 10 IMPORTANCIA POR PERMUTACIÓN (TEST ROC-AUC) ===")
    print(perm_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
