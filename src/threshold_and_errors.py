"""Threshold optimization and Puno-specific error analysis for the winning XGBoost ensemble."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLS, TARGET_COL

DATA_PATH = ROOT / "data" / "processed" / "enaho2024_features.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_thresholds(
    y_true: pd.Series,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    ambito: str,
) -> pd.DataFrame:
    """Compute Precision, Recall, and F1-Score across decision thresholds."""
    rows = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        rows.append(
            {
                "Ambito": ambito,
                "Umbral": round(float(thr), 2),
                "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            }
        )
    return pd.DataFrame(rows)


def plot_threshold_curves(thr_nac: pd.DataFrame, thr_puno: pd.DataFrame) -> None:
    """Plot Precision, Recall, and F1 vs threshold for Peru and Puno."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, df_t, title in [
        (axes[0], thr_nac, "Perú (Test Nacional)"),
        (axes[1], thr_puno, "Puno (Test Regional)"),
    ]:
        ax.plot(df_t["Umbral"], df_t["Precision"], label="Precision", color="#2b5c8f", linewidth=2.2)
        ax.plot(df_t["Umbral"], df_t["Recall"], label="Recall (Cobertura)", color="#e67e22", linewidth=2.2)
        ax.plot(df_t["Umbral"], df_t["F1_Score"], label="F1-Score", color="#16a085", linewidth=2.5)
        best_idx = df_t["F1_Score"].idxmax()
        best_thr = df_t.loc[best_idx, "Umbral"]
        best_f1 = df_t.loc[best_idx, "F1_Score"]
        ax.axvline(0.50, color="#64748b", linestyle=":", linewidth=1.2, label="Umbral estándar (0.50)")
        ax.axvline(best_thr, color="#c0392b", linestyle="--", linewidth=1.4, label=f"Óptimo F1 ({best_thr:.2f})")
        ax.scatter([best_thr], [best_f1], color="#c0392b", zorder=5)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Umbral de probabilidad para clasificar como Pobre")
        ax.set_xlim(0.20, 0.80)
        ax.set_ylim(0.15, 1.0)
        ax.legend(loc="best", fontsize=8.5)

    axes[0].set_ylabel("Métrica")
    plt.suptitle("Trade-off Precisión vs. Cobertura según Umbral de Decisión (XGBoost)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_umbral_precision_recall.png", dpi=160)
    plt.close(fig)


def plot_puno_error_profile(err_df: pd.DataFrame) -> None:
    """Plot structural profile of TP, FN, FP, and TN households in Puno."""
    plot_cols = [
        ("hacinamiento", "Hacinamiento\n(pers./dorm.)"),
        ("cocina_lena_bosta", "Cocina leña/bosta\n(proporción)"),
        ("piso_tierra", "Piso de tierra\n(proporción)"),
        ("es_rural", "Área rural\n(proporción)"),
        ("indice_servicios", "Índice servicios\n(0 a 5)"),
    ]

    melted_rows = []
    for _, row in err_df.iterrows():
        for col, label in plot_cols:
            melted_rows.append(
                {
                    "Grupo": row["Grupo"],
                    "Variable": label,
                    "Valor": row[col],
                }
            )
    melted = pd.DataFrame(melted_rows)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.barplot(
        data=melted,
        x="Variable",
        y="Valor",
        hue="Grupo",
        palette=["#16a085", "#e67e22", "#3498db", "#64748b"],
        ax=ax,
    )
    ax.set_title("Perfil Estructural de Aciertos y Errores de XGBoost en Puno (Test, n=225)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Promedio en el grupo")
    ax.legend(title="Resultado en Test Puno", loc="upper right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_perfil_errores_puno.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    strat_key = df[TARGET_COL].astype(str) + "_" + df["es_puno"].astype(str)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=strat_key)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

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
    xgb.fit(X_train, y_train)

    prob_nac = xgb.predict_proba(X_test)[:, 1]
    puno_mask = test_df["es_puno"] == 1
    puno_test = test_df[puno_mask].copy()
    prob_puno = prob_nac[puno_mask.values]

    thresholds = np.arange(0.20, 0.81, 0.05)
    thr_nac = evaluate_thresholds(y_test, prob_nac, thresholds, "Perú")
    thr_puno = evaluate_thresholds(puno_test[TARGET_COL], prob_puno, thresholds, "Puno")

    thr_all = pd.concat([thr_nac, thr_puno], ignore_index=True)
    thr_all.to_csv(OUT_DIR / "threshold_comparison.csv", index=False)
    plot_threshold_curves(thr_nac, thr_puno)

    puno_test["pred"] = (prob_puno >= 0.50).astype(int)
    puno_test["prob"] = prob_puno

    def classify_outcome(row: pd.Series) -> str:
        if row[TARGET_COL] == 1 and row["pred"] == 1:
            return "VP: Pobre detectado"
        if row[TARGET_COL] == 1 and row["pred"] == 0:
            return "FN: Pobre no detectado"
        if row[TARGET_COL] == 0 and row["pred"] == 1:
            return "FP: No pobre alertado"
        return "VN: No pobre correcto"

    puno_test["Grupo"] = puno_test.apply(classify_outcome, axis=1)
    profile_cols = ["hacinamiento", "cocina_lena_bosta", "piso_tierra", "es_rural", "indice_servicios", "tasa_dependencia"]
    err_df = (
        puno_test.groupby("Grupo", as_index=False)
        .agg(
            Hogares=("Grupo", "count"),
            **{col: (col, "mean") for col in profile_cols},
        )
    )
    for col in profile_cols:
        err_df[col] = err_df[col].round(3)

    order = ["VP: Pobre detectado", "FN: Pobre no detectado", "FP: No pobre alertado", "VN: No pobre correcto"]
    err_df["Grupo"] = pd.Categorical(err_df["Grupo"], categories=order, ordered=True)
    err_df = err_df.sort_values("Grupo").reset_index(drop=True)
    err_df.to_csv(OUT_DIR / "puno_error_analysis.csv", index=False)
    plot_puno_error_profile(err_df)

    best_nac = thr_nac.loc[thr_nac["F1_Score"].idxmax()]
    best_puno = thr_puno.loc[thr_puno["F1_Score"].idxmax()]
    print("=== MEJOR UMBRAL F1 ===")
    print(f"Perú: umbral={best_nac['Umbral']:.2f} -> F1={best_nac['F1_Score']:.4f}, Precision={best_nac['Precision']:.4f}, Recall={best_nac['Recall']:.4f}")
    print(f"Puno: umbral={best_puno['Umbral']:.2f} -> F1={best_puno['F1_Score']:.4f}, Precision={best_puno['Precision']:.4f}, Recall={best_puno['Recall']:.4f}")
    print("\n=== PERFIL DE ERRORES EN PUNO (Test, n=225) ===")
    print(err_df.to_string(index=False))


if __name__ == "__main__":
    main()
