# العضو ١: Document AI

تحويل أي مدخل لنص صحيح ومنظم.

- **المدخل:** text وPDF وDOCX وصور
- **المخرج:** قائمة صفحات `{page, text}` (وفي الـ PDF كمان `method`)

## التشغيل من غير أي موديل
1. ثبت Tesseract ومعاه اللغة العربية:
   - Windows: نسخة UB Mannheim، واختار Arabic أثناء التثبيت.
   - Linux: `sudo apt install tesseract-ocr tesseract-ocr-ara`
   - macOS: `brew install tesseract tesseract-lang`
2. `pip install -r document_ai/requirements.txt`
3. من فولدر المشروع:
```bash
python -m document_ai.ingest path/to/file
python -m pytest document_ai/tests
python -m document_ai.ocr_eval
```

## الملفات
| الملف | وظيفته |
|---|---|
| `ingest.py` | تحديد نوع الملف وقراءته |
| `tables.py` | كل صف في الجدول يبقى سطر فيه أسماء الأعمدة |
| `ocr.py` | Tesseract (الافتراضي) أو Qwen |
| `preprocess.py` | تنقيط، تباين، resolution، ميل |
| `errors.py` | `DocumentError` برسالة واضحة |
| `ocr_eval.py` | قياس CER وWER |

## إمتى بنستخدم OCR؟
- صفحة نصها أقل من 30 حرف وفيها صورة أو رسم.
- صورة مغطية 70% من الصفحة أو أكتر والنص أقل من 200 حرف.
- أغلب النص رموز مش مقروءة.
- صفحة مختلطة: النص بيتقري مباشرة، والصور (5% من الصفحة أو أكبر) بتتقري بـ OCR.
- الصفحة الفاضية مبيتعملهاش OCR.

## الرجوع لـ Qwen
متغير البيئة `OCR_BACKEND=qwen` (محتاج torch والموديل).
