# العضو ٢: هندسة البيانات

تنضيف وتقطيع وتمثيل وتخزين البيانات.

- **الملفات:** `chunking.py`، `store.py`
- **المدخل:** صفحات نص
- **المخرج:** chunks متخزنة في Chroma

## بيشتغل إزاي دلوقتي
- تقطيع topic ثم sub-topic ثم paragraph، بحد 1500 حرف للفقرة و2500 للقسم
- embeddings بـ bge-m3 ومعمول لها normalization
- الـ schema: `id, document, embedding, source, page, parent_text, sub_id`

## أسئلة متوقعة
- ليه 3-tier؟
- ليه بنعمل normalization؟
