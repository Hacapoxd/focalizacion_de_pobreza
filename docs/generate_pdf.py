"""Generate the mandatory 1-page A4 submission PDF for the course exposition."""

from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = ROOT / "docs" / "entrega_exposicion_221301.pdf"
REPO_URL = "https://github.com/Hacapoxd/focalizacion_de_pobreza"


def build_pdf(youtube_url: str, out_path: Path) -> None:
    """Create a clean, single-page A4 PDF with student info, topic, and links."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header banner
    header = FancyBboxPatch(
        (0.06, 0.855),
        0.88,
        0.095,
        boxstyle="round,pad=0.012",
        facecolor="#0f172a",
        edgecolor="none",
    )
    ax.add_patch(header)
    ax.text(0.085, 0.915, "EXPOSICIÓN DE CURSO — ENTREGA INDIVIDUAL", color="#38bdf8", fontsize=11, fontweight="bold")
    ax.text(0.085, 0.878, "Semana 5: Modelos de Ensamble", color="#ffffff", fontsize=19, fontweight="bold")

    # Student card
    student_box = FancyBboxPatch(
        (0.06, 0.705),
        0.88,
        0.125,
        boxstyle="round,pad=0.01",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.2,
    )
    ax.add_patch(student_box)
    ax.text(0.085, 0.805, "DATOS DEL ESTUDIANTE", color="#0f172a", fontsize=11, fontweight="bold")
    ax.text(0.085, 0.773, "Apellidos y Nombres:  CAPIA TINTAYA HARRISON", color="#1e293b", fontsize=11)
    ax.text(0.085, 0.745, "Código de Estudiante:  221301     |     N.º de orden:  5", color="#1e293b", fontsize=11)
    ax.text(0.085, 0.717, "Semana / Tema asignado:  Semana 5 — Modelos de ensamble", color="#1e293b", fontsize=11)

    # Links card
    links_box = FancyBboxPatch(
        (0.06, 0.515),
        0.88,
        0.165,
        boxstyle="round,pad=0.01",
        facecolor="#eff6ff",
        edgecolor="#93c5fd",
        linewidth=1.2,
    )
    ax.add_patch(links_box)
    ax.text(0.085, 0.655, "ENLACES DEL PROYECTO Y VIDEO", color="#1e3a8a", fontsize=11, fontweight="bold")
    ax.text(0.085, 0.618, "Repositorio público en GitHub (código, datos procesados y +20 commits):", color="#1e293b", fontsize=10.5, fontweight="bold")
    ax.text(0.085, 0.592, REPO_URL, color="#1d4ed8", fontsize=10.5)
    ax.text(0.085, 0.556, "Video de exposición en YouTube (público, 15–20 min, cámara encendida):", color="#1e293b", fontsize=10.5, fontweight="bold")
    ax.text(0.085, 0.530, youtube_url, color="#b91c1c" if "PENDIENTE" in youtube_url else "#1d4ed8", fontsize=10.5)

    # Summary card
    summary_box = FancyBboxPatch(
        (0.06, 0.105),
        0.88,
        0.385,
        boxstyle="round,pad=0.01",
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        linewidth=1.2,
    )
    ax.add_patch(summary_box)
    ax.text(0.085, 0.465, "RESUMEN DEL EJEMPLO ORIGINAL (PERÚ Y PUNO — ENAHO 2024)", color="#0f172a", fontsize=11, fontweight="bold")

    paragraphs = [
        "Problemática: Predicción de pobreza monetaria en hogares del Perú con análisis focalizado en Puno "
        "a partir de 26 características estructurales de vivienda y hogar (enfoque tipo SISFOH, sin fuga de "
        "datos de ingreso o gasto), usando microdatos reales del INEI (ENAHO 2024: 33,691 hogares en Perú; "
        "1,123 hogares en Puno, donde la tasa muestral de pobreza alcanza 34.82% frente a 20.22% nacional).",
        "Métodos comparados en Python + Positron: Líneas base (Árbol de Decisión y Regresión Logística) frente "
        "a modelos de ensamble: Bagging, Random Forest (con error OOB), AdaBoost, Gradient Boosting / "
        "HistGradientBoosting (con parada temprana), XGBoost, LightGBM y Stacking.",
        "Resultados clave: En Perú, XGBoost obtuvo el mayor ROC-AUC (0.8301) y F1-Score (0.5379) frente al "
        "Árbol Base (0.7840). En Puno, el Árbol Base cayó a 0.6270 por alta varianza, mientras XGBoost alcanzó "
        "0.7503 de ROC-AUC, 0.5956 de F1-Score y 85.90% de Recall (OOB AUC en RF = 0.8176 vs. Test = 0.8177). "
        "Las variables más determinantes (impureza y permutación) fueron hacinamiento, habitaciones por persona, "
        "tasa de dependencia, uso de leña o bosta para cocinar y material del piso.",
    ]

    y_cursor = 0.436
    for para in paragraphs:
        wrapped = fill(para, width=90)
        n_lines = wrapped.count("\n") + 1
        ax.text(0.085, y_cursor, wrapped, color="#334155", fontsize=9.8, va="top", linespacing=1.42)
        y_cursor -= 0.0205 * n_lines + 0.016

    ax.text(
        0.50,
        0.055,
        "FINESI – UNA Puno  |  Ciencia de Datos 2026-II  |  Repositorio reproducible en GitHub",
        color="#64748b",
        fontsize=9,
        ha="center",
    )

    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print(f"PDF de 1 página generado en: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera el PDF de 1 página para la entrega.")
    parser.add_argument(
        "--youtube-url",
        default="[PENDIENTE - ejecutar: python docs/generate_pdf.py --youtube-url \"TU_LINK_YOUTUBE\"]",
        help="Enlace público del video en YouTube.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_PDF),
        help="Ruta de salida del PDF.",
    )
    args = parser.parse_args()
    build_pdf(args.youtube_url, Path(args.output))


if __name__ == "__main__":
    main()
