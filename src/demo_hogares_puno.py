"""Interactive-style demonstration comparing Base Tree vs Random Forest vs XGBoost on 3 real Puno households."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLS, TARGET_COL

DATA_PATH = ROOT / "data" / "processed" / "enaho2024_features.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    strat_key = df[TARGET_COL].astype(str) + "_" + df["es_puno"].astype(str)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=strat_key)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    scale_pos = int((y_train == 0).sum()) / max(int((y_train == 1).sum()), 1)

    tree = DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42).fit(X_train, y_train)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=14, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1
    ).fit(X_train, y_train)
    xgb = XGBClassifier(
        n_estimators=200,
        learning_rate=0.06,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ).fit(X_train, y_train)

    puno_test = test_df[test_df["es_puno"] == 1].copy()
    puno_test["prob_arbol"] = tree.predict_proba(puno_test[FEATURE_COLS])[:, 1]
    puno_test["prob_rf"] = rf.predict_proba(puno_test[FEATURE_COLS])[:, 1]
    puno_test["prob_xgb"] = xgb.predict_proba(puno_test[FEATURE_COLS])[:, 1]

    # Case 1: Rural vulnerable household (actual poor)
    c1_pool = puno_test[(puno_test[TARGET_COL] == 1) & (puno_test["es_rural"] == 1)].sort_values("prob_xgb", ascending=False)
    case1 = c1_pool.iloc[0]

    # Case 2: Urban consolidated household (actual non-poor)
    c2_pool = puno_test[(puno_test[TARGET_COL] == 0) & (puno_test["es_rural"] == 0)].sort_values("prob_xgb", ascending=True)
    case2 = c2_pool.iloc[0]

    # Case 3: Difficult case where Base Tree fails at 0.50 and XGBoost succeeds
    used_idx = {case1.name, case2.name}
    remaining = puno_test.drop(index=list(used_idx))
    tree_pred = (remaining["prob_arbol"] >= 0.50).astype(int)
    xgb_pred = (remaining["prob_xgb"] >= 0.50).astype(int)
    disagree = remaining[(tree_pred != remaining[TARGET_COL]) & (xgb_pred == remaining[TARGET_COL])].copy()
    if len(disagree) > 0:
        disagree["gap"] = (disagree["prob_xgb"] - disagree["prob_arbol"]).abs()
        case3 = disagree.sort_values("gap", ascending=False).iloc[0]
    else:
        remaining["gap"] = (remaining["prob_xgb"] - remaining["prob_arbol"]).abs()
        case3 = remaining.sort_values("gap", ascending=False).iloc[0]

    selected = [
        ("Caso 1: Hogar rural vulnerable", case1),
        ("Caso 2: Hogar urbano consolidado", case2),
        ("Caso 3: Caso difícil (Árbol falla, XGB acierta)", case3),
    ]

    rows = []
    for label, r in selected:
        rows.append(
            {
                "Caso": label,
                "Realidad": "Pobre" if int(r[TARGET_COL]) == 1 else "No pobre",
                "Area": "Rural" if int(r["es_rural"]) == 1 else "Urbano",
                "Hacinamiento": round(float(r["hacinamiento"]), 2),
                "Piso_tierra": "Sí" if int(r["piso_tierra"]) == 1 else "No",
                "Cocina_lena_bosta": "Sí" if int(r["cocina_lena_bosta"]) == 1 else "No",
                "Prob_Arbol_Base": round(float(r["prob_arbol"]), 3),
                "Prob_Random_Forest": round(float(r["prob_rf"]), 3),
                "Prob_XGBoost": round(float(r["prob_xgb"]), 3),
            }
        )

    demo_df = pd.DataFrame(rows)
    demo_df.to_csv(OUT_DIR / "demo_hogares_puno.csv", index=False)

    plot_df = demo_df.melt(
        id_vars=["Caso", "Realidad"],
        value_vars=["Prob_Arbol_Base", "Prob_Random_Forest", "Prob_XGBoost"],
        var_name="Modelo",
        value_name="Probabilidad",
    )
    plot_df["Modelo"] = plot_df["Modelo"].replace(
        {
            "Prob_Arbol_Base": "Árbol Base",
            "Prob_Random_Forest": "Random Forest",
            "Prob_XGBoost": "XGBoost",
        }
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    sns.barplot(
        data=plot_df,
        x="Caso",
        y="Probabilidad",
        hue="Modelo",
        palette=["#94a3b8", "#2b5c8f", "#16a085"],
        ax=ax,
    )
    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.4, label="Umbral de decisión (0.50)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Probabilidad predicha de pobreza")
    ax.set_xlabel("")
    ax.set_title("Simulación en Vivo: 3 Hogares Reales de Puno (Árbol Base vs. Ensambles)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "11_demo_hogares_puno.png", dpi=160)
    plt.close(fig)

    print("=== DEMO: 3 HOGARES REALES DE PUNO ===")
    print(demo_df.to_string(index=False))


if __name__ == "__main__":
    main()
