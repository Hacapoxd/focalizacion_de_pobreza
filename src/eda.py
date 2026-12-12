"""Exploratory Data Analysis (EDA) of monetary poverty in Peru and Puno (ENAHO 2024)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "enaho2024_hogares_clean.csv"
FIG_DIR = ROOT / "outputs" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def plot_peru_vs_puno(df: pd.DataFrame) -> None:
    """Plot poverty rate comparing Peru vs Puno and Urban vs Rural."""
    summary = pd.DataFrame(
        [
            {
                "Ambito": "Perú (Total)",
                "Tasa": df["pobre"].mean() * 100,
                "Grupo": "General",
            },
            {
                "Ambito": "Puno (Total)",
                "Tasa": df.loc[df["es_puno"] == 1, "pobre"].mean() * 100,
                "Grupo": "General",
            },
            {
                "Ambito": "Perú Urbano",
                "Tasa": df.loc[df["es_rural"] == 0, "pobre"].mean() * 100,
                "Grupo": "Por Área",
            },
            {
                "Ambito": "Perú Rural",
                "Tasa": df.loc[df["es_rural"] == 1, "pobre"].mean() * 100,
                "Grupo": "Por Área",
            },
            {
                "Ambito": "Puno Urbano",
                "Tasa": df.loc[(df["es_puno"] == 1) & (df["es_rural"] == 0), "pobre"].mean() * 100,
                "Grupo": "Por Área",
            },
            {
                "Ambito": "Puno Rural",
                "Tasa": df.loc[(df["es_puno"] == 1) & (df["es_rural"] == 1), "pobre"].mean() * 100,
                "Grupo": "Por Área",
            },
        ]
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = ["#2b5c8f", "#c0392b", "#4a89aa", "#d9822b", "#6c5ce7", "#e74c3c"]
    bars = ax.bar(summary["Ambito"], summary["Tasa"], color=palette, width=0.6)
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Tasa de pobreza monetaria (%)")
    ax.set_title("Brecha de Pobreza Monetaria: Perú vs. Puno (ENAHO 2024)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(summary["Tasa"]) + 8)
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_pobreza_peru_vs_puno.png", dpi=160)
    plt.close(fig)


def plot_vivienda_puno(df: pd.DataFrame) -> None:
    """Plot Puno poverty rates conditioned on structural housing indicators."""
    puno = df[df["es_puno"] == 1].copy()
    indicators = [
        ("Piso de tierra", puno["P103"] == 6),
        ("Sin agua red pública", ~puno["P110"].isin([1, 2])),
        ("Sin internet en el hogar", puno["P1144"] == 0),
        ("Cocina con leña o bosta", (puno["P1136"] == 1) | (puno["P1137"] == 1)),
        ("Área rural", puno["es_rural"] == 1),
    ]

    rows = []
    for label, cond in indicators:
        rows.append({"Indicador": label, "Condición": "Con carencia / condición", "Tasa": puno.loc[cond, "pobre"].mean() * 100})
        rows.append({"Indicador": label, "Condición": "Sin carencia / condición", "Tasa": puno.loc[~cond, "pobre"].mean() * 100})

    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.barplot(
        data=plot_df,
        x="Tasa",
        y="Indicador",
        hue="Condición",
        palette=["#c0392b", "#2e86de"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xlabel("Tasa de pobreza monetaria en Puno (%)")
    ax.set_ylabel("")
    ax.set_title("Puno: Tasa de Pobreza según Características de la Vivienda (ENAHO 2024)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 65)
    ax.legend(title="", loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_vivienda_y_pobreza_puno.png", dpi=160)
    plt.close(fig)


def plot_correlaciones(df: pd.DataFrame) -> None:
    """Plot correlation of structural household indicators with monetary poverty."""
    corr_df = pd.DataFrame(
        {
            "Pobreza (objetivo)": df["pobre"],
            "Miembros del hogar": df["MIEPERHO"],
            "Perceptores de ingreso": df["PERCEPHO"],
            "Área rural": df["es_rural"],
            "Reside en Puno": df["es_puno"],
            "N.º de habitaciones": df["P104"],
            "N.º de dormitorios": df["P104A"],
            "Tiene electricidad": (df["P1121"] == 1).astype(int),
            "Usa gas para cocinar": (df["P1132"] == 1).astype(int),
            "Usa leña o bosta": ((df["P1136"] == 1) | (df["P1137"] == 1)).astype(int),
            "Tiene celular": (df["P1142"] == 1).astype(int),
            "Tiene internet": (df["P1144"] == 1).astype(int),
            "Piso de tierra": (df["P103"] == 6).astype(int),
            "NBI vivienda/servicios": df["NBI1"] + df["NBI2"] + df["NBI3"],
        }
    )

    target_corr = corr_df.corr()["Pobreza (objetivo)"].drop("Pobreza (objetivo)").sort_values()
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    colors = ["#2e86de" if v < 0 else "#c0392b" for v in target_corr.values]
    ax.barh(target_corr.index, target_corr.values, color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    for i, v in enumerate(target_corr.values):
        offset = 0.008 if v >= 0 else -0.008
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, i, f"{v:+.2f}", va="center", ha=ha, fontsize=9)
    ax.set_xlabel("Correlación de Pearson con pobreza monetaria")
    ax.set_title("Correlación de Variables Estructurales con la Pobreza (Perú, ENAHO 2024)", fontsize=12, fontweight="bold")
    ax.set_xlim(-0.35, 0.35)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_correlacion_variables.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    print(f"Registros cargados para EDA: {len(df)} (Puno: {int(df['es_puno'].sum())})")
    print(f"Pobreza Perú: {df['pobre'].mean():.2%} | Pobreza Puno: {df.loc[df['es_puno'] == 1, 'pobre'].mean():.2%}")
    print(f"Pobreza Perú Rural: {df.loc[df['es_rural'] == 1, 'pobre'].mean():.2%} | Pobreza Puno Rural: {df.loc[(df['es_puno'] == 1) & (df['es_rural'] == 1), 'pobre'].mean():.2%}")
    plot_peru_vs_puno(df)
    plot_vivienda_puno(df)
    plot_correlaciones(df)
    print(f"Figuras EDA guardadas en {FIG_DIR}")


if __name__ == "__main__":
    main()
