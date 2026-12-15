"""Generate the Oscuro Data Science video brand kit (intro, outro, lower-thirds, and YouTube thumbnail)."""

from __future__ import annotations

from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BRAND_DIR = ROOT / "videos" / "brand"
SFX_DIR = ROOT / "videos" / "sfx"
HERO_IMG = ROOT / "slides" / "assets" / "portada_puno_ensambles.jpg"

BG_NAVY = (15, 23, 42)
SURFACE = (30, 41, 59)
CYAN = (56, 189, 248)
ORANGE = (249, 115, 22)
EMERALD = (16, 185, 129)
WHITE = (248, 250, 252)
MUTED = (148, 163, 184)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_gradient_bg(width: int, height: int) -> Image.Image:
    """Blend the Nano Banana Puno hero image with a dark navy left gradient."""
    base = Image.new("RGBA", (width, height), BG_NAVY + (255,))
    if HERO_IMG.exists():
        hero = Image.open(HERO_IMG).convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
        base.paste(hero, (0, 0))

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for x in range(width):
        ratio = x / max(width - 1, 1)
        alpha = int(245 * (1.0 - 0.58 * (ratio ** 0.85)))
        draw.line([(x, 0), (x, height)], fill=BG_NAVY + (alpha,))
    return Image.alpha_composite(base, overlay).convert("RGB")


def build_intro_frame(out_path: Path) -> None:
    W, H = 1920, 1080
    img = make_gradient_bg(W, H)
    draw = ImageDraw.Draw(img)

    # Top accent bar
    draw.rectangle([0, 0, W, 10], fill=CYAN)
    draw.rectangle([W // 2, 0, W, 10], fill=ORANGE)

    # Tag pill
    draw.rounded_rectangle([110, 230, 610, 290], radius=30, fill=(14, 42, 68), outline=CYAN, width=2)
    draw.text((140, 245), "EXPOSICIÓN DE CURSO · SEMANA 5", font=load_font(24, bold=True), fill=CYAN)

    # Titles
    draw.text((110, 330), "MODELOS DE", font=load_font(86, bold=True), fill=WHITE)
    draw.text((110, 425), "ENSAMBLE", font=load_font(94, bold=True), fill=CYAN)
    draw.text(
        (110, 555),
        "Focalización de Pobreza en Perú y Puno · ENAHO 2024 (INEI)",
        font=load_font(34, bold=False),
        fill=(226, 232, 240),
    )

    # Author card
    draw.rounded_rectangle([110, 660, 990, 790], radius=18, fill=SURFACE, outline=(51, 65, 85), width=2)
    draw.rectangle([110, 660, 122, 790], fill=ORANGE)
    draw.text((150, 685), "CAPIA TINTAYA HARRISON  |  Código: 221301", font=load_font(32, bold=True), fill=WHITE)
    draw.text((150, 735), "Ciencia de Datos · FINESI – UNA Puno · Python + Positron", font=load_font(25), fill=MUTED)

    img.save(out_path)


def build_outro_frame(out_path: Path) -> None:
    W, H = 1920, 1080
    img = make_gradient_bg(W, H)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 10], fill=EMERALD)
    draw.text((110, 270), "MUCHAS GRACIAS", font=load_font(82, bold=True), fill=WHITE)
    draw.text((110, 375), "Modelos de Ensamble · Perú y Puno (ENAHO 2024)", font=load_font(36, bold=True), fill=CYAN)

    draw.rounded_rectangle([110, 470, 1180, 650], radius=18, fill=SURFACE, outline=CYAN, width=2)
    draw.text((150, 505), "Repositorio público reproducible (código, datos y notebook):", font=load_font(28), fill=MUTED)
    draw.text((150, 555), "github.com/Hacapoxd/focalizacion_de_pobreza", font=load_font(38, bold=True), fill=EMERALD)

    draw.text((110, 720), "CAPIA TINTAYA HARRISON (221301) · FINESI – UNA Puno", font=load_font(28), fill=(226, 232, 240))
    img.save(out_path)


def build_lower_third(out_path: Path, tag: str, title: str, accent: tuple[int, int, int]) -> None:
    W, H = 1920, 1080
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    box = [64, 880, 1060, 1016]
    draw.rounded_rectangle(box, radius=16, fill=(15, 23, 42, 235), outline=(51, 65, 85, 255), width=2)
    draw.rounded_rectangle([64, 880, 78, 1016], radius=6, fill=accent + (255,))

    draw.text((104, 898), tag, font=load_font(24, bold=True), fill=accent + (255,))
    draw.text((104, 938), title, font=load_font(30, bold=True), fill=WHITE + (255,))
    img.save(out_path)


def build_youtube_thumbnail(out_path: Path) -> None:
    W, H = 1280, 720
    img = make_gradient_bg(W, H)
    draw = ImageDraw.Draw(img)

    # Left highlight bar
    draw.rectangle([0, 0, 14, H], fill=CYAN)

    # Top pill
    draw.rounded_rectangle([60, 56, 440, 114], radius=28, fill=ORANGE)
    draw.text((88, 69), "PYTHON + POSITRON", font=load_font(26, bold=True), fill=WHITE)

    # Big readable YouTube title
    draw.text((60, 145), "MODELOS DE", font=load_font(78, bold=True), fill=WHITE)
    draw.text((60, 232), "ENSAMBLE", font=load_font(86, bold=True), fill=CYAN)
    draw.text((60, 345), "Pobreza en Perú y Puno", font=load_font(44, bold=True), fill=WHITE)
    draw.text((60, 405), "Datos reales ENAHO 2024 (INEI)", font=load_font(30), fill=(203, 213, 225))

    # Metric punch badge
    draw.rounded_rectangle([60, 495, 760, 625], radius=16, fill=(15, 23, 42), outline=EMERALD, width=3)
    draw.text((90, 515), "XGBoost vs. Árbol Base en Puno", font=load_font(28, bold=True), fill=EMERALD)
    draw.text((90, 558), "AUC 0.750  |  Recall 85.9%  |  33,691 hogares", font=load_font(28, bold=True), fill=WHITE)

    img.save(out_path)


def encode_clip(frame_png: Path, sfx_wav: Path, out_mp4: Path, duration: float = 4.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(frame_png),
        "-i",
        str(sfx_wav),
        "-t",
        str(duration),
        "-vf",
        f"fps=30,fade=t=in:st=0:d=0.45,fade=t=out:st={duration - 0.5:.2f}:d=0.5",
        "-af",
        "apad",
        "-shortest",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    BRAND_DIR.mkdir(parents=True, exist_ok=True)

    intro_png = BRAND_DIR / "intro_frame.png"
    outro_png = BRAND_DIR / "outro_frame.png"
    build_intro_frame(intro_png)
    build_outro_frame(outro_png)

    encode_clip(intro_png, SFX_DIR / "01_intro_chime.wav", BRAND_DIR / "intro_4s.mp4", duration=4.0)
    encode_clip(outro_png, SFX_DIR / "06_outro_chime.wav", BRAND_DIR / "outro_4s.mp4", duration=4.0)

    lower_thirds = [
        ("lower_third_01_teoria.png", "PARTE 1 · TEORÍA", "Árboles, Sesgo-Varianza, Bagging, Boosting y Stacking", CYAN),
        ("lower_third_02_positron.png", "PARTE 2 · DEMO EN POSITRON", "ENAHO 2024 — 33,691 hogares (1,123 en Puno)", ORANGE),
        ("lower_third_03_puno.png", "PARTE 3 · RESULTADOS EN PUNO", "XGBoost lidera (AUC 0.750 · Recall 85.9%)", EMERALD),
        ("lower_third_04_conclusiones.png", "CIERRE · CONCLUSIONES", "Permutación, Error OOB y 3 Casos Reales de Puno", CYAN),
    ]
    for fname, tag, title, accent in lower_thirds:
        build_lower_third(BRAND_DIR / fname, tag, title, accent)

    build_youtube_thumbnail(BRAND_DIR / "miniatura_youtube.png")

    print("Kit visual generado en:", BRAND_DIR)
    for p in sorted(BRAND_DIR.iterdir()):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
