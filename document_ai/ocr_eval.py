"""Measure OCR errors (CER / WER) before and after image clean-up.

python -m document_ai.ocr_eval                  # synthetic Arabic + English samples
python -m document_ai.ocr_eval --folder DIR     # your own pairs: x.png + x.txt (no patient data)
python -m document_ai.ocr_eval --backend qwen   # comparison, on a machine that has the model
"""
import argparse
import csv
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from document_ai import ocr
from document_ai.preprocess import preprocess

SAMPLES = {
    "eng": ["The library opens every day at nine in the morning.",
            "Students can borrow five books for two weeks.",
            "Please return the laptop charger to room 214.",
            "The team meeting was moved to Thursday afternoon.",
            "A backup of the server is created every night.",
            "The train to Alexandria leaves at 7:45 from platform 3."],
    "ara": ["تفتح المكتبة أبوابها كل يوم في التاسعة صباحا",
            "يمكن للطالب استعارة خمسة كتب لمدة أسبوعين",
            "يرجى إعادة شاحن الحاسوب إلى الغرفة رقم 214",
            "تم تأجيل اجتماع الفريق إلى يوم الخميس",
            "يتم حفظ نسخة احتياطية من الخادم كل ليلة",
            "يغادر القطار المتجه إلى الإسكندرية من الرصيف الثالث"],
}
FONTS = ["DejaVuSans.ttf", "arial.ttf", "tahoma.ttf"]          # Linux, Windows


def font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise SystemExit("No suitable font found (DejaVu, Arial or Tahoma).")


def render(lines, lang):
    img = Image.new("L", (1400, 90 * len(lines) + 120), 255)
    draw, f = ImageDraw.Draw(img), font(34)
    rtl = lang == "ara"
    if rtl and not features.check("raqm"):
        raise SystemExit("Drawing Arabic needs Pillow with libraqm; use --folder with your own scans.")
    for i, line in enumerate(lines):
        draw.text((1330 if rtl else 70, 60 + 90 * i), line, font=f, fill=0,
                  anchor="ra" if rtl else "la", direction="rtl" if rtl else "ltr")
    return img


def _small(img):
    return img.resize((img.width * 9 // 20, img.height * 9 // 20), Image.BILINEAR)


def _noise(img):
    rnd, out = random.Random(0), img.copy()
    px = out.load()
    for _ in range(img.width * img.height // 100):
        px[rnd.randrange(img.width), rnd.randrange(img.height)] = rnd.choice((0, 255))
    return out


DAMAGE = {
    "clean": lambda im: im,
    "skewed 4 deg": lambda im: im.rotate(4, resample=Image.BICUBIC, expand=True, fillcolor=255),
    "skewed 8 deg": lambda im: im.rotate(-8, resample=Image.BICUBIC, expand=True, fillcolor=255),
    "low contrast": lambda im: im.point(lambda v: 150 + v * 60 // 255),
    "low resolution": _small,
    "blurred": lambda im: im.filter(ImageFilter.GaussianBlur(1.6)),
    "salt-pepper noise": _noise,
}

VARIANTS = {"raw": (), "upscale": ("upscale",), "contrast": ("contrast",), "deskew": ("deskew",),
            "denoise": ("denoise",), "all": ("denoise", "contrast", "upscale", "deskew")}


def normalize(text):
    """Ignore diacritics, tatweel, direction marks and extra spaces."""
    text = re.sub(r"[\u064B-\u0652\u0640\u200e\u200f]", "", text)
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return " ".join(text.split())


def edits(ref, hyp):
    """Levenshtein distance between two sequences."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def cer_wer(ref, hyp):
    ref, hyp = normalize(ref), normalize(hyp)
    return (edits(ref, hyp) / max(len(ref), 1),
            edits(ref.split(), hyp.split()) / max(len(ref.split()), 1))


def cases(folder):
    """Yields (language, condition, image, true text)."""
    if folder:
        for p in sorted(Path(folder).iterdir()):
            truth = p.with_suffix(".txt")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and truth.exists():
                text = truth.read_text(encoding="utf-8-sig")
                lang = "ara" if re.search(r"[\u0600-\u06FF]", text) else "eng"
                yield lang, "own", Image.open(p), text
        return
    for lang, lines in SAMPLES.items():
        page = render(lines, lang)
        for name, damage in DAMAGE.items():
            yield lang, name, damage(page), "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder")
    ap.add_argument("--backend", default="tesseract", choices=["tesseract", "qwen"])
    ap.add_argument("--out", default="document_ai/ocr_results.csv")
    args = ap.parse_args()

    variants = VARIANTS if args.backend == "tesseract" else {"raw": ()}
    rows = []
    for lang, condition, img, truth in cases(args.folder):
        for variant, steps in variants.items():
            x = preprocess(img, steps)
            # one language is known for each sample; "auto" is what the app does
            for langs in (lang, "auto") if args.backend == "tesseract" else (args.backend,):
                got = ocr.read_image(x, backend=args.backend, langs=None if langs == "auto" else langs, clean=False)
                cer, wer = cer_wer(truth, got)
                rows.append({"text_lang": lang, "condition": condition, "variant": variant,
                             "ocr_langs": langs, "cer": round(cer, 4), "wer": round(wer, 4)})
        print("done:", lang, condition, flush=True)
    if not rows:
        raise SystemExit("No image + .txt pairs found.")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    app_langs = "auto" if args.backend == "tesseract" else args.backend
    print(f"\nCER% / WER% with OCR languages = {app_langs}")
    print(f"{'text':5} {'condition':18}" + "".join(f"{v:>14}" for v in variants))
    for lang, condition in dict.fromkeys((r["text_lang"], r["condition"]) for r in rows):
        line = f"{lang:5} {condition:18}"
        for v in variants:
            r = next(r for r in rows if (r["text_lang"], r["condition"], r["variant"], r["ocr_langs"])
                     == (lang, condition, v, app_langs))
            line += f"{100 * r['cer']:7.1f}/{100 * r['wer']:<6.1f}"
        print(line)
    if args.backend == "tesseract":
        print("\nAverage CER% / WER% over all conditions")
        for lang in dict.fromkeys(r["text_lang"] for r in rows):
            for langs in (lang, "auto"):
                for v in ("raw", "all"):
                    sel = [r for r in rows if (r["text_lang"], r["ocr_langs"], r["variant"]) == (lang, langs, v)]
                    print(f"  {lang} with {langs:8} {v:4}: "
                          f"{100 * sum(r['cer'] for r in sel) / len(sel):5.1f} / "
                          f"{100 * sum(r['wer'] for r in sel) / len(sel):5.1f}")
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
