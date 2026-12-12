"""Reproducible download script for INEI ENAHO microdata (Modulo 01 & Modulo 34)."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile
import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

CANDIDATE_URLS: dict[str, list[tuple[str, str]]] = {
    "modulo34": [
        ("2024-CSV", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/966-Modulo34.zip"),
        ("2024-STATA", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/STATA/966-Modulo34.zip"),
        ("2023-CSV", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/906-Modulo34.zip"),
        ("2023-STATA", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/STATA/906-Modulo34.zip"),
    ],
    "modulo01": [
        ("2024-CSV", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/966-Modulo01.zip"),
        ("2024-STATA", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/STATA/966-Modulo01.zip"),
        ("2023-CSV", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/906-Modulo01.zip"),
        ("2023-STATA", "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/STATA/906-Modulo01.zip"),
    ],
}


def has_extracted_data(target_dir: Path) -> bool:
    """Return True if target_dir already contains extracted CSV or DTA files."""
    if not target_dir.exists():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".csv", ".dta"}
        for p in target_dir.rglob("*")
    )


def download_and_extract(module_name: str, force: bool = False) -> Path:
    """Download and extract the first working ENAHO archive for a module."""
    extract_dir = RAW_DIR / module_name
    if not force and has_extracted_data(extract_dir):
        print(f"[{module_name}] Datos ya existen en {extract_dir}; omitiendo descarga.")
        return extract_dir

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    last_error: str | None = None
    for label, url in CANDIDATE_URLS[module_name]:
        zip_path = RAW_DIR / f"{module_name}_{label}.zip"
        print(f"[{module_name}] Intentando {label}: {url}")
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=120) as resp:
                if resp.status_code != 200:
                    last_error = f"HTTP {resp.status_code} en {url}"
                    print(f"[{module_name}] Falló ({last_error})")
                    continue
                with zip_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
            print(f"[{module_name}] Descargado y extraído ({label}) en {extract_dir}")
            return extract_dir
        except (requests.RequestException, zipfile.BadZipFile) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            print(f"[{module_name}] Error en {label}: {last_error}")

    raise RuntimeError(f"No se pudo descargar {module_name}. Último error: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descarga reproducible de microdatos ENAHO (INEI)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Volver a descargar y extraer aunque ya existan archivos.",
    )
    args = parser.parse_args()

    for module in ("modulo34", "modulo01"):
        download_and_extract(module, force=args.force)


if __name__ == "__main__":
    main()
