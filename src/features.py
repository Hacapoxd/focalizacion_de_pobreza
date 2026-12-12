"""Feature engineering for household poverty targeting (SISFOH-style, no income/expenditure leakage)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "processed" / "enaho2024_hogares_clean.csv"
OUT_PATH = ROOT / "data" / "processed" / "enaho2024_features.csv"

TARGET_COL = "pobre"

FEATURE_LABELS: dict[str, str] = {
    "MIEPERHO": "Miembros del hogar",
    "PERCEPHO": "Perceptores de ingreso",
    "tasa_dependencia": "Tasa de dependencia económica",
    "hacinamiento": "Hacinamiento (personas/dormitorio)",
    "habitaciones_por_persona": "Habitaciones por persona",
    "es_rural": "Área rural",
    "es_puno": "Reside en Puno",
    "DOMINIO": "Dominio geográfico",
    "ESTRATO": "Estrato geográfico",
    "P101": "Tipo de vivienda",
    "P102": "Material de paredes",
    "P103": "Material del piso",
    "P103A": "Material del techo",
    "P105A": "Régimen de tenencia",
    "piso_tierra": "Piso de tierra",
    "pared_material_noble": "Pared de material noble",
    "agua_red_publica": "Agua por red pública",
    "desague_red_publica": "Desagüe por red pública",
    "tiene_electricidad": "Tiene electricidad",
    "usa_gas": "Usa gas para cocinar",
    "cocina_lena_bosta": "Cocina con leña o bosta",
    "tiene_celular": "Tiene teléfono celular",
    "tiene_tv_cable": "Tiene TV por cable",
    "tiene_internet": "Tiene internet en el hogar",
    "indice_servicios": "Índice de servicios básicos (0-5)",
    "total_nbi": "Total de NBI (0-5)",
}

FEATURE_COLS: list[str] = list(FEATURE_LABELS.keys())


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable structural household and housing features."""
    out = df.copy()

    out["tasa_dependencia"] = (out["MIEPERHO"] - out["PERCEPHO"]).clip(lower=0) / out["MIEPERHO"].clip(lower=1)
    out["hacinamiento"] = out["MIEPERHO"] / out["P104A"].clip(lower=1)
    out["habitaciones_por_persona"] = out["P104"] / out["MIEPERHO"].clip(lower=1)

    out["piso_tierra"] = (out["P103"] == 6).astype(int)
    out["pared_material_noble"] = (out["P102"] == 1).astype(int)
    out["agua_red_publica"] = out["P110"].isin([1, 2]).astype(int)
    out["desague_red_publica"] = out["P111A"].isin([1, 2]).astype(int)
    out["tiene_electricidad"] = (out["P1121"] == 1).astype(int)
    out["usa_gas"] = (out["P1132"] == 1).astype(int)
    out["cocina_lena_bosta"] = ((out["P1136"] == 1) | (out["P1137"] == 1)).astype(int)
    out["tiene_celular"] = (out["P1142"] == 1).astype(int)
    out["tiene_tv_cable"] = (out["P1143"] == 1).astype(int)
    out["tiene_internet"] = (out["P1144"] == 1).astype(int)

    out["indice_servicios"] = (
        out["tiene_electricidad"]
        + out["agua_red_publica"]
        + out["desague_red_publica"]
        + out["usa_gas"]
        + out["tiene_internet"]
    )
    out["total_nbi"] = out["NBI1"] + out["NBI2"] + out["NBI3"] + out["NBI4"] + out["NBI5"]

    keep_cols = ["CONGLOME", "VIVIENDA", "HOGAR", "ubigeo", "departamento", TARGET_COL] + FEATURE_COLS
    return out[keep_cols]


def main() -> None:
    df = pd.read_csv(IN_PATH)
    feat_df = build_features(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(OUT_PATH, index=False)
    print(f"Dataset de características guardado en: {OUT_PATH}")
    print(f"Filas: {len(feat_df)} | Variables predictoras: {len(FEATURE_COLS)} | Nulos: {int(feat_df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
