"""Image clean-up before OCR: resolution, contrast and skew."""
import numpy as np
from PIL import Image, ImageFilter, ImageOps

MIN_WIDTH = 1600      # small images are enlarged: Tesseract needs letters ~30 px high
MAX_UPSCALE = 2.0


def to_gray(img):
    """Grayscale on a white background (transparent PNGs would otherwise turn black)."""
    img = ImageOps.exif_transpose(img)                   # phone photos carry their rotation in EXIF
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    return img.convert("L")


def upscale(img):
    if img.width >= MIN_WIDTH:
        return img
    k = min(MIN_WIDTH / img.width, MAX_UPSCALE)
    return img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)


def stretch_contrast(img):
    return ImageOps.autocontrast(img, cutoff=1)


def denoise(img):
    """Median filter, only for speckled images (it would thin the letters of clean ones)."""
    dark = np.asarray(img) < 100
    pad = np.pad(dark, 1).astype(np.uint8)
    h, w = dark.shape
    around = sum(pad[y:y + h, x:x + w] for y in range(3) for x in range(3) if (y, x) != (1, 1))
    lonely = (dark & (around == 0)).sum() / max(dark.size, 1)     # letters have dark neighbours
    return img.filter(ImageFilter.MedianFilter(3)) if lonely > 0.001 else img


def skew_angle(img, limit=10.0, step=0.5):
    """Angle that makes the text lines sharpest (projection profile)."""
    small = img.copy()
    small.thumbnail((800, 800))
    a = np.asarray(small, dtype=np.float32)
    ink = Image.fromarray(((a < a.mean() - a.std()) * 255).astype(np.uint8))

    def score(angle):
        rows = np.asarray(ink.rotate(angle, resample=Image.NEAREST), dtype=np.float64).sum(axis=1)
        return float(((rows[1:] - rows[:-1]) ** 2).sum())

    best = max(np.arange(-limit, limit + step, step), key=score)
    return float(best) if score(best) > score(0.0) * 1.05 else 0.0


def deskew(img):
    angle = skew_angle(img)
    if abs(angle) < 0.5:
        return img
    return img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)


def preprocess(img, steps=("denoise", "contrast", "upscale", "deskew")):
    out = to_gray(img)
    funcs = {"denoise": denoise, "upscale": upscale, "contrast": stretch_contrast, "deskew": deskew}
    for name in steps:
        out = funcs[name](out)
    return out
