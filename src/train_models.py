"""Train, evaluate, and compare baseline vs ensemble models for poverty targeting in Peru and Puno."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLS, FEATURE_LABELS, TARGET_COL

DATA_PATH = ROOT / "data" / "processed" / "enaho2024_features.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def build_models(scale_pos_weight: float) -> dict[str, object]:
    """Instantiate baseline Decision Tree and 6 ensemble models."""
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=200,
        learning_rate=0.06,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    lgbm = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.06,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    models: dict[str, object] = {
        "Árbol de Decisión (Base)": DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=42,
        ),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": rf,
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            random_state=42,
        ),
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "Stacking": StackingClassifier(
            estimators=[("rf", rf), ("xgb", xgb), ("lgbm", lgbm)],
            final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced"),
            cv=5,
            n_jobs=-1,
        ),
    }
    return models


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def plot_model_comparison(df_nac: pd.DataFrame, df_puno: pd.DataFrame) -> None:
    """Plot ROC-AUC and F1-Score comparison across models for Peru and Puno."""
    merged = pd.DataFrame(
        {
            "Modelo": df_nac["Modelo"],
            "ROC-AUC Perú": df_nac["ROC_AUC"],
            "ROC-AUC Puno": df_puno["ROC_AUC"],
            "F1 Perú": df_nac["F1_Score"],
            "F1 Puno": df_puno["F1_Score"],
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    y_pos = np.arange(len(merged))
    h = 0.36

    axes[0].barh(y_pos + h / 2, merged["ROC-AUC Perú"], height=h, label="Perú (Test)", color="#2b5c8f")
    axes[0].barh(y_pos - h / 2, merged["ROC-AUC Puno"], height=h, label="Puno (Test)", color="#c0392b")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(merged["Modelo"])
    axes[0].set_xlim(0.55, 0.90)
    axes[0].set_xlabel("ROC-AUC")
    axes[0].set_title("Capacidad Discriminativa (ROC-AUC)", fontweight="bold")
    axes[0].legend(loc="lower right")
    for i, (v1, v2) in enumerate(zip(merged["ROC-AUC Perú"], merged["ROC-AUC Puno"])):
        axes[0].text(v1 + 0.005, i + h / 2, f"{v1:.3f}", va="center", fontsize=8.5)
        axes[0].text(v2 + 0.005, i - h / 2, f"{v2:.3f}", va="center", fontsize=8.5)

    axes[1].barh(y_pos + h / 2, merged["F1 Perú"], height=h, label="Perú (Test)", color="#2b5c8f")
    axes[1].barh(y_pos - h / 2, merged["F1 Puno"], height=h, label="Puno (Test)", color="#c0392b")
    axes[1].set_xlim(0.30, 0.75)
    axes[1].set_xlabel("F1-Score")
    axes[1].set_title("Equilibrio Precisión-Cobertura (F1-Score)", fontweight="bold")
    axes[1].legend(loc="lower right")
    for i, (v1, v2) in enumerate(zip(merged["F1 Perú"], merged["F1 Puno"])):
        axes[1].text(v1 + 0.005, i + h / 2, f"{v1:.3f}", va="center", fontsize=8.5)
        axes[1].text(v2 + 0.005, i - h / 2, f"{v2:.3f}", va="center", fontsize=8.5)

    plt.suptitle("Comparación de Modelos de Ensamble: Perú vs. Puno (ENAHO 2024)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_comparacion_modelos.png", dpi=160)
    plt.close(fig)


def plot_roc_curves(roc_data: list[tuple[str, np.ndarray, np.ndarray, float]]) -> None:
    """Plot ROC curves for all trained models on the national test set."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, fpr, tpr, auc_val in roc_data:
        lw = 2.6 if "Stacking" in name or "XGBoost" in name or "LightGBM" in name else 1.6
        ls = "--" if "Base" in name else "-"
        ax.plot(fpr, tpr, linewidth=lw, linestyle=ls, label=f"{name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], color="#7f8c8d", linestyle=":", label="Azar (AUC = 0.500)")
    ax.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (Sensibilidad / Recall)")
    ax.set_title("Curvas ROC Comparativas en Test Nacional (ENAHO 2024)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_curvas_roc.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrices(
    best_name: str,
    y_test: pd.Series,
    prob_test: np.ndarray,
    y_puno: pd.Series,
    prob_puno: np.ndarray,
) -> None:
    """Plot confusion matrices for the top ensemble model on Peru and Puno test sets."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, y_t, p_t, title in [
        (axes[0], y_test, prob_test, f"{best_name} — Perú (Test)"),
        (axes[1], y_puno, prob_puno, f"{best_name} — Puno (Test)"),
    ]:
        cm = confusion_matrix(y_t, (p_t >= 0.5).astype(int))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: No Pobre", "Pred: Pobre"],
            yticklabels=["Real: No Pobre", "Real: Pobre"],
            ax=ax,
        )
        ax.set_title(title, fontweight="bold")
    plt.suptitle("Matrices de Confusión del Mejor Modelo de Ensamble", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_matriz_confusion_mejor_modelo.png", dpi=160)
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame) -> None:
    """Plot top 12 most important structural features."""
    top12 = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(top12["Etiqueta"], top12["Importancia_Normalizada"], color="#2b5c8f")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Importancia relativa normalizada (promedio RF / XGBoost / LightGBM)")
    ax.set_title("Top 12 Variables Estructurales para Predecir la Pobreza (ENAHO 2024)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, top12["Importancia_Normalizada"].max() * 1.18)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_importancia_variables.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    strat_key = df[TARGET_COL].astype(str) + "_" + df["es_puno"].astype(str)

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=strat_key,
    )

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    puno_mask = test_df["es_puno"] == 1
    X_puno, y_puno = X_test[puno_mask], y_test[puno_mask]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    models = build_models(scale_pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    nac_rows: list[dict[str, object]] = []
    puno_rows: list[dict[str, object]] = []
    roc_data: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    test_probs: dict[str, np.ndarray] = {}
    puno_probs: dict[str, np.ndarray] = {}

    for name, model in models.items():
        print(f"Entrenando: {name}...")
        cv_auc = float(cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean())
        model.fit(X_train, y_train)

        prob_nac = model.predict_proba(X_test)[:, 1]
        prob_puno = model.predict_proba(X_puno)[:, 1]
        test_probs[name] = prob_nac
        puno_probs[name] = prob_puno

        m_nac = evaluate_predictions(y_test, prob_nac)
        m_nac["CV5_ROC_AUC"] = round(cv_auc, 4)
        m_nac["Modelo"] = name
        nac_rows.append(m_nac)

        m_puno = evaluate_predictions(y_puno, prob_puno)
        m_puno["Modelo"] = name
        puno_rows.append(m_puno)

        fpr, tpr, _ = roc_curve(y_test, prob_nac)
        roc_data.append((name, fpr, tpr, m_nac["ROC_AUC"]))

    df_nac = pd.DataFrame(nac_rows)[["Modelo", "CV5_ROC_AUC", "ROC_AUC", "F1_Score", "Recall", "Precision", "Accuracy"]]
    df_puno = pd.DataFrame(puno_rows)[["Modelo", "ROC_AUC", "F1_Score", "Recall", "Precision", "Accuracy"]]

    df_nac.to_csv(OUT_DIR / "metrics_nacional.csv", index=False)
    df_puno.to_csv(OUT_DIR / "metrics_puno.csv", index=False)

    best_row = df_nac.sort_values("ROC_AUC", ascending=False).iloc[0]
    best_name = str(best_row["Modelo"])

    rf_imp = models["Random Forest"].feature_importances_
    xgb_imp = models["XGBoost"].feature_importances_
    lgbm_raw = models["LightGBM"].feature_importances_.astype(float)
    lgbm_imp = lgbm_raw / lgbm_raw.sum()
    avg_imp = (rf_imp + xgb_imp + lgbm_imp) / 3.0

    imp_df = pd.DataFrame(
        {
            "Variable": FEATURE_COLS,
            "Etiqueta": [FEATURE_LABELS[c] for c in FEATURE_COLS],
            "RF_Importancia": np.round(rf_imp, 4),
            "XGB_Importancia": np.round(xgb_imp, 4),
            "LGBM_Importancia": np.round(lgbm_imp, 4),
            "Importancia_Normalizada": np.round(avg_imp / avg_imp.sum(), 4),
        }
    ).sort_values("Importancia_Normalizada", ascending=False)
    imp_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    plot_model_comparison(df_nac, df_puno)
    plot_roc_curves(roc_data)
    plot_confusion_matrices(best_name, y_test, test_probs[best_name], y_puno, puno_probs[best_name])
    plot_feature_importance(imp_df)

    print("\n=== MÉTRICAS TEST NACIONAL ===")
    print(df_nac.to_string(index=False))
    print("\n=== MÉTRICAS TEST PUNO ===")
    print(df_puno.to_string(index=False))
    print(f"\nMejor modelo (ROC-AUC Nacional): {best_name} ({best_row['ROC_AUC']})")


if __name__ == "__main__":
    main()
