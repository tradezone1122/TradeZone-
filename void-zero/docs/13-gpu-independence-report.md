# 13 — الاستقلال عن GPU: تقرير الحالة — **BLOCKED**

> لا يُعلن هذا الهدف COMPLETE إلا بعتاد VOID فعلي ينفذ نماذج كاملة مع قياسات أداء وطاقة. تنفيذ CPU لا يحقق الهدف.

| المكوّن المطلوب | الحالة | الدليل |
|---|---|---|
| معمارية حوسبة خاصة | DESIGN ONLY | [11](11-void-compute-engine-report.md) |
| محرك حوسبة | PARTIAL: مرجع CPU + NDP محاكاة | 09_1، 10A–10D |
| ISA خاصة | COMPLETE (v0، افتراضية) | `src/vz_rt.h`، 7 اختبارات + كل اختبارات النماذج |
| لغة برمجة | COMPLETE (v0) | `lang/*.void`، `tests/test_voidc.py` |
| IR | COMPLETE (v0) | `tools/voidc/ir.py` |
| مترجم | COMPLETE (v0، هدف CPU/NDP) | `tools/voidc/` |
| وقت تشغيل | COMPLETE (CPU)، PARTIAL (NDP) | `src/vz_rt.c` |
| معمارية ذاكرة | برمجياً COMPLETE (مخطط، بث، حدود)؛ عتادياً DESIGN ONLY | 07–10B |
| معمارية حركة بيانات | برمجياً مقاسة؛ عتادياً DESIGN ONLY | 08_1، 09_1 |
| تنفيذ عتادي / خلفية عتادية | NOT IMPLEMENTED | — |
| معالج/مسرّع مخصص | NOT IMPLEMENTED | [15](15-custom-processor-architecture.md) |

**نماذج تعمل اليوم على حزمة VOID الكاملة (لغة ← مترجم ← ISA ← وقت تشغيل) بلا GPU:** OLMoE-1B-7B، OLMo-1B، Qwen2.5-0.5B — مطابقة
بت-ببت للمحرك المرجعي. **لكن على CPU عادي**، وهذا لا يحقق الهدف A: لم يُستبدل GPU بعتاد VOID؛ استُخدم CPU مكانه، كما تفعل أي مكتبة
استدلال على CPU.

**المستوى 1 (استقلال وظيفي على عتاد VOID): BLOCKED** حتى توجد خلفية FPGA (12) أو عتاد VOID.
