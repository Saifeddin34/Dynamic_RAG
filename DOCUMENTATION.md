# توثيق المشروع

## الفكرة
نظام RAG محلي بيجاوب من مستنداتك بس، مع استشهادات. البيانات التجريبية طبية من MedlinePlus، للتعليم فقط ومش نصيحة طبية.

## الـ pipeline
```mermaid
flowchart TD
  F[Files] --> P[Parse and OCR] --> C[3-tier chunking] --> E[bge-m3] --> DB[(Chroma)]
  Q[Question] --> S{Small talk?}
  S -- yes --> R[Fixed reply]
  S -- no --> T[Translate if Arabic] --> H[Dense + BM25 + RRF] --> K[Rerank]
  DB --> H
  K --> G{Score at least 0.12?}
  G -- no --> N[I don't know]
  G -- yes --> A[Assemble context] --> L[Generate or extract] --> X[Clean and translate back]
```

## الموديلات
| الموديل | الاستخدام | الجهاز |
|---|---|---|
| Qwen3.5-0.8B | التوليد وترجمة السؤال (والـ OCR لو `OCR_BACKEND=qwen`) | GPU لو موجود |
| bge-m3 | embeddings | CPU |
| bge-reranker-v2-m3 | reranking | CPU |
| opus-mt-en-ar | ترجمة الإجابة | CPU |
| Tesseract (برنامج منفصل) | OCR (الافتراضي) | CPU |

## الفولدرات
| المسار | وظيفته |
|---|---|
| `app.py`، `config.py` | الواجهة والإعدادات |
| `document_ai/` | قراءة الملفات |
| `data_engineering/` | التقطيع والتخزين |
| `retrieval/` | البحث والترتيب واختيار السياق |
| `generation/` | التوليد والتنضيف والترجمة |
| `evaluation/` | التقييم وأسئلته ونتايجه |
| `deployment/` | تحميل الموديلات والداتا |
| `finetuning/`، `conversation/` | شغل جديد |

## الـ schema في Chroma
| الحقل | معناه |
|---|---|
| `id` | اسم الملف والصفحة ورقم الـ chunk |
| `document` | مسار العناوين مع الفقرة |
| `embedding` | vector بعد الـ normalization |
| `source`، `page` | المصدر |
| `parent_text` | القسم الأب |
| `sub_id` | رقم القسم |

## نتايج مسجلة في اللوجات
| اللوج | النجاح | الاسترجاع | الاستشهادات |
|---|---|---|---|
| eval_100 | 96/100 | 94% | 84% |
| eval_100_large | 98/100 | 94% | 85% |
| eval_fresh | 17/17 | 100% | 100% |

## قيود معروفة
- جداول الصور الممسوحة بتتقري كنص عادي من غير أعمدة.
- إعدادات الـ sweep مش بتأثر على النتيجة.
- `TOP_K` و`MAX_DIST_GAP` مبقوش مستخدمين في الاسترجاع.
- التوليد بياخد الفقرة أو الأقسام كاملة، مش جمل مختارة.
