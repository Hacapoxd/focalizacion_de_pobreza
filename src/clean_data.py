"""Clean and integrate INEI ENAHO 2024 Modulo 34 (Sumaria) and Modulo 01 (Vivienda y Hogar)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUMARIA_PATH = ROOT / "data" / "raw" / "modulo34" / "966-Modulo34" / "Sumaria-2024.csv"
MODULO01_PATH = ROOT / "data" / "raw" / "modulo01" / "966-Modulo01" / "Enaho01-2024-100.csv"
OUT_PATH = ROOT / "data" / "processed" / "enaho2024_hogares_clean.csv"

JOIN_KEYS = ["CONGLOME", "VIVIENDA", "HOGAR"]

SUMARIA_COLS = [
    "CONGLOME",
    "VIVIENDA",
    "HOGAR",
    "UBIGEO",
    "DOMINIO",
    "ESTRATO",
    "MIEPERHO",
    "PERCEPHO",
    "POBREZA",
]

MODULO01_COLS = [
    "CONGLOME",
    "VIVIENDA",
    "HOGAR",
    "P101",
    "P102",
    "P103",
    "P103A",
    "P104",
    "P104A",
    "P105A",
    "P110",
    "P111A",
    "P1121",
    "P1132",
    "P1135",
    "P1136",
    "P1137",
    "P1141",
    "P1142",
    "P1143",
    "P1144",
    "NBI1",
    "NBI2",
    "NBI3",
    "NBI4",
    "NBI5",
]

NUMERIC_CONTINUOUS = ["MIEPERHO", "PERCEPHO", "P104", "P104A"]
CATEGORICAL_OR_BINARY = [
    "DOMINIO",
    "ESTRATO",
    "POBREZA",
    "P101",
    "P102",
    "P103",
    "P103A",
    "P105A",
    "P110",
    "P111A",
    "P1121",
    "P1132",
    "P1135",
    "P1136",
    "P1137",
    "P1141",
    "P1142",
    "P1143",
    "P1144",
    "NBI1",
    "NBI2",
    "NBI3",
    "NBI4",
    "NBI5",
]


def clean_and_integrate() -> pd.DataFrame:
    """Load, join, clean, and save structural household data from ENAHO 2024."""
    sumaria = pd.read_csv(SUMARIA_PATH, encoding="latin1", low_memory=False, usecols=SUMARIA_COLS)
    mod01 = pd.read_csv(MODULO01_PATH, encoding="latin1", low_memory=False, usecols=MODULO01_COLS)

    for key in JOIN_KEYS:
        sumaria[key] = sumaria[key].astype(str).str.strip()
        mod01[key] = mod01[key].astype(str).str.strip()

    mod01_unique = mod01.drop_duplicates(subset=JOIN_KEYS, keep="first")
    df = sumaria.merge(mod01_unique, on=JOIN_KEYS, how="inner")

    df["ubigeo"] = df["UBIGEO"].astype(str).str.strip().str.zfill(6)
    df["departamento"] = df["ubigeo"].str[:2]

    for col in NUMERIC_CONTINUOUS + CATEGORICAL_OR_BINARY:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in NUMERIC_CONTINUOUS:
        df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_OR_BINARY:
        df[col] = df[col].fillna(df[col].mode().iloc[0]).astype(int)

    df["pobre"] = df["POBREZA"].isin([1, 2]).astype(int)
    df["es_puno"] = (df["departamento"] == "21").astype(int)
    df["es_rural"] = (df["ESTRATO"] >= 6).astype(int)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    puno_count = int(df["es_puno"].sum())
    nulls = int(df.isna().sum().sum())
    print(f"Dataset limpio guardado en: {OUT_PATH}")
    print(f"Filas totales: {len(df)} | Columnas: {df.shape[1]} | Hogares en Puno: {puno_count} | Nulos: {nulls}")
    print(f"Tasa de pobreza Nacional: {df['pobre'].mean():.2%} | Tasa de pobreza Puno: {df.loc[df['es_puno'] == 1, 'pobre'].mean():.2%}")
    return df


if __name__ == "__main__":
    clean_and_integrate()
