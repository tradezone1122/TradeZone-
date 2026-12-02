# المرحلة 10 — الخطة والحالة (توسيع المعمارية)

> **البيئة لكل الأرقام:** آلة افتراضية KVM، 4 أنوية Xeon (AVX-512 VNNI)، ‏15 GB RAM، قرص virtio. **لا GPU، لا FPGA، لا SSD خارجي حقيقي.** كل رقم مقاس هنا من `results/phase10/`؛ الجداول مولدة بـ `tools/vz_phase10_tables.py`. القيم تتذبذب ±15–25% بين الجولات على هذه الآلة؛ لذلك تُعرض كل الجولات والوسيط، والإعدادات متناوبة في عمليات منفصلة.

## الهدفان النهائيان وحالتهما (لا تتغير إلا بدليل عتادي)

| الهدف | الحالة | السبب |
|---|---|---|
| **A — الاستقلال عن GPU** (عتاد VOID ينفذ نماذج كاملة) | **BLOCKED** | لا عتاد VOID: التنفيذ اليوم على CPU (مسار مرجعي) و NDP محاكاة. لغة/مترجم/IR/ISA/وقت تشغيل خاصة موجودة ومختبرة، لكنها تعمل على CPU |
| **B — منافسة/تفوق على NVIDIA** | **BLOCKED** | لا GPU من NVIDIA ولا عتاد VOID. أداة القياس جاهزة وتسجل BLOCKED بدل الأرقام |
| المستويات 1–5 (09/الطلب §13) | كلها **BLOCKED** | تحتاج عتاد VOID + عتاد NVIDIA حقيقيين |

## التدقيق (الخطوتان 1–2)

- المستودع والفرع نفسهما؛ آخر التزام للمرحلة 9 `0148b2f`؛ **91 اختباراً ناجحاً** قبل أي تغيير (أُعيد تشغيلها)؛ نتائج المرحلة 9 محفوظة
  دون تعديل في `results/phase9/`.
- المكونات المذكورة في الطلب والموجودة فعلاً: نوى المصفوفات، محرك التخزين/البث، VZM v0/v1، مخطط الإقامة، محرك الاستدلال `vz_llm`،
  NDP البرمجي، VOID LANG، VOID IR، VOID ISA v0، VZX، المترجم، وقت التشغيل، `libvoidzero.so`.

## خطة المرحلة 10 ونتيجتها

| المعلم | الحالة | التقرير |
|---|---|---|
| 10A — نماذج كثيفة (OLMo-1B، Qwen2.5-0.5B) بـ VOID LANG | **COMPLETE** (على CPU) | [10A](10A-dense-model-report.md) |
| 10B — دمج وقت التشغيل مع محرك البث والمخطط | **COMPLETE** (prefetch الخبراء بالتنبؤ: NOT IMPLEMENTED في وقت التشغيل) | [10B](10B-storage-integration-report.md) |
| 10C — دعم SSD خارجي (برمجي) | **PARTIAL**: البرمجيات مُنفذة ومختبرة على وحدة محاكاة؛ اختبار SSD حقيقي 5 TB **BLOCKED** | [10C](10C-external-ssd-report.md) |
| 10D — توازي العمليات العنصرية | **COMPLETE** | [10D](10D-parallel-compute-report.md) |
| 11 — معمارية VOID COMPUTE ENGINE | تصميم (لا عتاد) | [11](11-void-compute-engine-report.md) |
| 12 — نموذج FPGA | دراسة جدوى؛ **BLOCKED** (لا عتاد، لا شراء) | [12](12-fpga-hardware-report.md) |
| 13 — الاستقلال عن GPU | **BLOCKED** | [13](13-gpu-independence-report.md) |
| 14 — مقارنة NVIDIA | منهجية + أداة؛ **BLOCKED** | [14](14-nvidia-benchmark-report.md) |
| 15 — معالج VOID مخصص | تصميم/بحث فقط | [15](15-custom-processor-architecture.md) |

## الاختبارات

**113 اختباراً آلياً، كلها ناجحة، 0 متخطى:** 91 من المرحلة 9 + 22 جديدة (`test_void_dense` 6، `test_void_stream` 9،
`test_external` 6، `test_void_parallel` 1). سجلات الانحدار بعد كل معلم: `results/phase10/10*/regress_*.txt`.

## إعادة الإنتاج
```
make
for t in tests/test_*.py; do python3 $t; done          # test_external يحتاج root (جهاز loop)
python3 tools/vz_phase10_bench.py --program qwen2 --vzm qwen2.5-0.5b-q4.vzm --tokens qwen_eval.npy --out x.json
python3 tools/vz_phase10_tables.py && python3 tools/vz_phase10_report.py
```
