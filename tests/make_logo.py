"""Update ParkEye logo in the feminine Rose / Plum / Gold palette."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def generate_logo():
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Deep plum background (#302438) with dusty rose border (#B78B9B)
    draw.rounded_rectangle([(12, 12), (244, 244)], radius=56, fill=(48, 36, 56, 255))
    draw.rounded_rectangle(
        [(22, 22), (234, 234)], radius=48, outline=(183, 139, 155, 255), width=6
    )

    try:
        font = ImageFont.truetype("arialbd.ttf", 146)
    except OSError:
        font = ImageFont.load_default()

    draw.text((78, 42), "P", fill=(242, 230, 233, 255), font=font)
    # Champagne gold accent dot (#B49A70)
    draw.ellipse(
        [(168, 168), (210, 210)],
        fill=(180, 154, 112, 255),
        outline=(248, 245, 242, 255),
        width=5,
    )

    png_path = ASSETS_DIR / "logo.png"
    ico_path = ASSETS_DIR / "logo.ico"
    img.save(png_path, format="PNG")
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (32, 32)])


if __name__ == "__main__":
    generate_logo()
