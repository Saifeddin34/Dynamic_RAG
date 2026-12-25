# دليل الفريق

| العضو | الفولدر |
|---|---|
| العضو ١: Document AI | `document_ai/` |
| العضو ٢: هندسة البيانات | `data_engineering/` |
| العضو ٣: الاسترجاع والـ ranking | `retrieval/` |
| العضو ٤: التوليد ومقارنة الموديلات | `generation/` |
| العضو ٥: التقييم وتحليل الأخطاء | `evaluation/` |
| العضو ٦: Full-stack والـ deployment | `deployment/` |
| العضو ٧: Fine-tuning | `finetuning/` |
| العضو ٨: المحادثة والذاكرة (Conversational RAG) | `conversation/` |

كل فولدر فيه `GUIDE.md` و`tasks.md`.

## قواعد الشغل
- كل عضو يشتغل في فولدره وفي branch لوحده.
- `app.py` و`config.py` و`requirements.txt` مشتركين، فأي تعديل فيهم يتراجع من العضو ٦.
- أي تغيير في الـ schema يتفق عليه العضو ٢ والعضو ٣.
- العضو ٥ يعيد التقييم بعد أي دمج يأثر على الإجابة.
