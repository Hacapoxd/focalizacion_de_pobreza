"""Generate Gradient Boosting train vs test log-loss curve to illustrate overfitting and early stopping."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLS, TARGET_COL

DATA_PATH = ROOT / "data" / "processed" / "enaho2024_features.csv"
FIG_DIR = ROOT / "outputs" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    strat_key = df[TARGET_COL].astype(str) + "_" + df["es_puno"].astype(str)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=strat_key)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    gb = GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    ).fit(X_train, y_train)

    train_loss = [log_loss(y_train, p) for p in gb.staged_predict_proba(X_train)]
    test_loss = [log_loss(y_test, p) for p in gb.staged_predict_proba(X_test)]

    best_iter = int(np.argmin(test_loss)) + 1
    best_loss = float(test_loss[best_iter - 1])
    iters = np.arange(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(iters, train_loss, color="#1e293b", linewidth=2.0, label="Entrenamiento (Log-Loss)")
    ax.plot(iters, test_loss, color="#e67e22", linewidth=2.4, label="Prueba (Log-Loss)")
    ax.axvline(best_iter, color="#16a085", linestyle="--", linewidth=1.6, label=f"Mínimo en prueba: iteración {best_iter} ({best_loss:.4f})")
    ax.scatter([best_iter], [best_loss], color="#16a085", zorder=5)
    ax.set_xlabel("Número de iteraciones (árboles secuenciales)")
    ax.set_ylabel("Pérdida Log-Loss (menor es mejor)")
    ax.set_title("Boosting y Sobreajuste: Necesidad de Parada Temprana (ENAHO 2024)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "12_curva_sobreajuste_boosting.png", dpi=160)
    plt.close(fig)

    print(f"Iteración óptima en prueba: {best_iter} | Test Log-Loss mínimo: {best_loss:.4f} | Final (iter 400): {test_loss[-1]:.4f}")


if __name__ == "__main__":
    main()
