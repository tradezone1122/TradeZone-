# VOID ZERO — Memory-Based Universal Computing Engine

بحث وهندسة لمحرك حوسبة يجعل **الذاكرة والتخزين محور التصميم**، مع فصل صارم بين ما هو مثبت بالقياس وما هو نظري.

## الخلاصة في سطور

1. **استبدال CPU/GPU ببرنامج فقط مستحيل فيزيائياً**: لا توجد دوائر حسابية في RAM أو SSD التجارية، ولا يملك أي برنامج
   أمراً يجعلها تحسب. (التفاصيل والأدلة: [02](docs/02-feasibility.md))
2. **الممكن اليوم (VZ-L0) مثبت بالقياس**: نموذج اصطناعي **24 GB** (أكبر من RAM البالغة 15 GB) يعمل بـ **130 MB RAM**،
   أسرع من الطريقة التقليدية (mmap) بـ **2–2.5×**، والإنتاجية ترتفع **×37–41** بإعادة استخدام كل بايت مقروء لعدة رموز.
   ([04](docs/04-prototype-results.md))
3. **نموذج 2TB كثيف**: يمكن تشغيله بذاكرة صغيرة، لكنه سيكون **بطيئاً جداً**: ~143 ث/رمز على NVMe PCIe 5.0، و~33 دقيقة/رمز
   عبر USB (إسقاط من نموذج أداء تحقق من قياساتنا ضمن ±17%). النماذج المتفرقة (MoE) هي المسار العملي.
4. **الحوسبة بالبحث في الجداول (بلا ضرب)** نُفّذت وقيست: **ليست أسرع دائماً** على CPU حديث (النواة التقليدية أسرع بـ 1.9×
   عند 4-بت)، وقيمتها الحقيقية في **العتاد داخل التخزين** حيث المساحة المنطقية محدودة.
5. **الهدف النهائي (حساب بلا CPU)** يتطلب عتاداً: قرص "VOID-SSD" يحسب GEMV عند قنوات الفلاش ويعيد النتائج فقط
   (~1000× بايتات أقل عبر الواجهة). مواصفاته في [03 §5](docs/03-architecture.md).

## المرحلة 17 — الإكمال النهائي (انظر [PROJECT_STATUS](docs/PROJECT_STATUS.md) و [FEATURE_STATUS](docs/FEATURE_STATUS.md))

- **الأمان**: ملفات VZM/VZX تُعامل كمدخلات غير موثوقة؛ التحقق الكامل عند التحميل. الـ fuzzing: ‏14 انهياراً في 600 ملف
  قبل الإصلاح، **0 في 1200** بعده؛ 0 تقارير ASan/UBSan. ([SECURITY_AUDIT](docs/SECURITY_AUDIT.md))
- **تكميم 4-بت واعٍ بالتفعيلات** لكل المصفوفات (بما فيها `wo` ومدخلات كل خبير)، بنفس صيغة الملف ونفس السرعة: فجوة perplexity
  عن Q8 على بيانات مستقلة انخفضت من ‎+5.1…10.6% إلى **‎+1.3…3.6%**، وأفضل من llama.cpp q4_0 على كل الملفات.
  ([QUANTIZATION_REPORT](docs/QUANTIZATION_REPORT.md))
- **RTL حقيقي** (SystemVerilog): مسار QMV بلا ضاربات، وحدة حوسبة (tile) ببنوك بلا تعارض، شبكة حلقية NoC، وعنقود من 4 وحدات —
  **مطابق بت-ببت لأوزان OLMoE الحقيقية في محاكاة HDL**؛ lint نظيف؛ تقديرات موارد من Yosys. ليس معالجاً مصنّعاً ولا FPGA.
  ([HARDWARE_DESIGN](docs/HARDWARE_DESIGN.md))
- **المحاكي**: منحنى تكلفة مقاس للنوى؛ خطأ OLMo من ‎+30% إلى ‎−7%، Qwen ‎+4%، و OLMoE ما زال ‎+26% (موثّق، بلا ضبط).
- **محظور (BLOCKED)**: تشغيل على عتاد VOID، FPGA، مقارنة NVIDIA، الطاقة، قرص 5TB فعلي، ونموذج "Kimi K3.1 Pro" (لا يوجد ملف).

## المرحلة 6B + 7 — نماذج لغة حقيقية (مقاسة، انظر [06](docs/06-phase6b-real-llm.md))

- **Qwen2.5-0.5B (Apache-2.0)** يعمل بالكامل داخل محرك VOID ZERO المكتوب بـ C. نسخة FP32 تطابق PyTorch:
  خطأ logits ‎4.4×10⁻⁶، perplexity ‏20.2888 = 20.2888، توليد جشع متطابق حتى 48/48 رمزاً حتى بسياق 1500 رمز.
- التكميم: Q8 ‎+0.4% perplexity؛ Q4-mix (وصفة مبنية على قياس الحساسية) ‎+2.8%؛ Q4 الخالص ‎+19.5%.
- **OLMoE-1B-7B (MoE، 64 خبيراً، Apache-2.0)**: ملف FP32 بحجم **27.7 GB على جهاز RAM فيه 15 GB** يعمل بالبث،
  ومطابق لمرجع PyTorch طبقة-بطبقة (خطأ ≤ ‎2.4×10⁻⁶، نفس الخبراء المختارين 100%). نسخة Q4 (4.0 GB) تعمل تحت حد ذاكرة
  صارم 1.5 GB. **نسبة البايتات المقروءة لكل رمز مقاسة** (وليست 5% المفترضة).

## المرحلة 7B — الإقامة الذكية في الذاكرة (مقاسة تحت cgroup حقيقي، انظر [07](docs/07-memory-residency.md))

- الطبقات الكثيفة تُقرأ من القرص **مرة واحدة** ثم تبقى في RAM (صفر إعادة قراءة)، ومخطِّط ذاكرة يوزّع الميزانية حسب أثر اختيار الخبراء
  الحقيقي وتكلفة القراءة المقاسة — بلا نسب ثابتة.
- OLMoE Q4 (ملف 4.0 GB) تحت حدود 512 MB → 6 GB: **أسرع 1.5–2.3×** من سياسة المرحلة 7 تحت نفس الحد، وقراءة أقل 28–97% لكل رمز،
  ومخرجات مطابقة بت-ببت في كل التشغيلات الـ 42.
- الجلب المسبق للخبراء بـ pre-gating (دقة تنبؤ 87%): تسريع إضافي 1.04–3.8× بين 768 و 2048 MB؛ بلا فائدة عند 512 MB.
- Sweep-Verify (OLMo-1B مسودة): مطابق للجشع، قبول عالٍ، لكنه **أبطأ** على MoE (المسح يقرأ اتحاد الخبراء) — فشل بالمعايير المحددة.

## المرحلة 8 — ذكاء الذاكرة التكيّفي والأمان (انظر [08](docs/08-adaptive-memory-computing.md))

- مخطط تكيّفي أثناء التشغيل: مع **تغيّر الميزانية** يتكيف فوراً (انفراج 768→2048 MB: أسرع ~2×؛ ضغط 2048→1024: يتقلص فيُقبل الحد
  بينما الثابت يُرفض)؛ مع **تغيّر المحتوى** لم يجد ربحاً يستحق النقل (نتيجة سلبية معلنة).
- محرك أمان الميزانية: **0 قتل OOM** مقابل 10 من 14 لسياسة 7B عند نمو السياق؛ رفض مسبق مع السبب، إعادة محاولة القراءة، استعادة من checksum.
- KV مقسّم بالصفحات + int8: ذاكرة أقل 3.9× و perplexity +0.11–1.2% حتى 4080 رمزاً.
- رأس اللغة المبثوث الدقيق يوفر 104 MB (أبطأ 4×)؛ التقليم الدقيق بالحدود **فشل**.
- مقابل llama.cpp: decode متقارب (~23 رمز/ث)، llama.cpp أسرع prefill وأفضل perplexity (تكميم مختلف)، لكنه قُتل تحت 1–2 GB حيث عمل VOID ZERO.
- **لم يُختبر تخزين حقيقي ولا GPU**؛ أداة `tools/vz_hw_suite.sh` جاهزة للتشغيل على أجهزة حقيقية.

## المرحلة 8.1 — سلامة أدوات العتاد والنموذج الأولي لـ VOID COMPUTE (انظر [08_1](docs/08_1-hardware-compute-prototype.md))

- أدوات اختبار التخزين صارت آمنة: مجلد عمل خاص، لا كتابة فوق ولا حذف لملفات لم تنشئها، تشغيل تجريبي افتراضي، موافقة صريحة،
  لا drop_caches إلا بإذن — 18 اختبار سلامة.
- قياس الحساب مقابل حركة البيانات: عند رمز واحد من RAM، ~44% من زمن GEMV حركة و ~56% حساب/تنسيق.
- توازي الخبراء: decode أسرع 10–17% بمخرجات مطابقة بت-ببت.
- نموذج أولي **محاكى** لحساب الخبراء قرب البيانات: مطابق بت-ببت، المضيف 421 MB بدل 3877 MB، حركة الواجهة ~264 KB/رمز بدل 453 MB.
- **لا عتاد حقيقي** (تخزين، FPGA، UPMEM، GPU) في هذه البيئة؛ الأدوات والتصميم جاهزان.

## المرحلة 9 — VOID LANG و VOID ISA و VOID RUNTIME (انظر [09](docs/09-void-lang-isa-compute-plan.md) و [09_1](docs/09_1-void-lang-compute-report.md))

- لغة برمجة قابلة للتنفيذ (`lang/*.void`) ومترجم `tools/voidc/voidc.py` ← VOID IR ← تعليمات VOID ISA v0 (`.vzx`) ← وقت تشغيل `src/vz_rt.c`.
- نموذج OLMoE-1B-7B كاملاً بـ VOID LANG: logits مطابقة بت-ببت للمحرك في كل خطوة، نفس perplexity والتوليد؛ خلفيات CPU و NDP (محاكاة).
- لا عتاد جديد ولا مقارنة GPU (PENDING)؛ الطريق إلى FPGA محدد بمعايير قبول.

## المرحلة 10 — توسيع المعمارية (انظر [10](docs/10-phase10-plan.md))

- 10A: OLMo-1B و Qwen2.5-0.5B بـ VOID LANG، مطابقة بت-ببت (4 ملفات نماذج).
- 10B: وقت تشغيل VOID فوق محرك البث والمخطط الموجودين (نفس حركة التخزين، مطابقة بت-ببت).
- 10C: دعم SSD خارجي برمجياً (اكتشاف، فهرسة للقراءة فقط، تنفيذ من المكان، انقطاع/استئناف)؛ اختبار SSD حقيقي 5 TB **BLOCKED**.
- 10D: توازي العمليات العنصرية: prefill أعلى من المحرك بـ ~20–35% على CPU، حتمي.
- **الاستقلال عن GPU والتفوق على NVIDIA: BLOCKED** (لا عتاد VOID، لا GPU) — [13](docs/13-gpu-independence-report.md)، [14](docs/14-nvidia-benchmark-report.md).

## المرحلة 10E–15 — إكمال البرمجيات، المحاكي، والتحضير للعتاد (انظر [PROJECT_STATUS](docs/PROJECT_STATUS.md))

- الجلب المسبق التنبؤي للخبراء في وقت التشغيل (VZX v1، تعليمة `VPF`): decode أسرع 28% (5 تشغيلات، مقاس) بنتائج مطابقة.
- KV بالصفحات F32 (مطابق) و INT8 (تقريبي، جودته تعتمد على النموذج) في وقت التشغيل.
- تقوية دعم SSD الخارجي (إصلاح حد الفهرسة، مستويات تحقق منفصلة، كشف الانقطاع بالفحص المباشر).
- محاكي دورات ينفذ برامج VOID LANG الحقيقية (أزمنة **محاكاة** فقط)، سجل الخلفيات، ومواصفة المعمارية وتحليل الاختناقات.
- منهجية قابلة لإعادة الإنتاج (manifest، 5 تشغيلات): فرق prefill بين VOID والمحرك ضمن الضجيج (تصحيح لادعاء 10D).
- المرحلة 16 ([التقرير](docs/PHASE16_AMX_AND_PLACEMENT_REPORT.md)): مسار AMX-INT8 اختياري (`VZ_AMX=1`) يضاعف prefill على Qwen (×2.1–2.4) بجودة perplexity مكافئة لكن ليس مطابقاً بت-ببت؛ وتوزيع الخبراء "المخطط" على كل البلاطات أسرع 2.3× في المحاكي.
- **143 اختباراً ناجحاً، 0 فاشل، 0 متخطى**؛ 5 اختبارات قبول عتادية BLOCKED ([TEST_RESULTS](docs/TEST_RESULTS.md)).
- **الاستقلال عن GPU والتفوق على NVIDIA: BLOCKED** حتى توفر العتاد.

## التدقيق النهائي — هل VOID ZERO معمارية مستقلة عن NVIDIA؟ (انظر [FINAL_PROJECT_STATUS](docs/FINAL_PROJECT_STATUS.md))

- **البرمجيات: جاهزة.** نماذج حقيقية (Qwen2.5-0.5B و OLMo-1B و OLMoE-1B-7B) بتشتغل بالكامل على مكدس VOID الخاص
  (VOID LANG → المترجم → VOID ISA/VZX → الـ runtime) **من غير أي GPU**، ومطابقة بت-ببت للمحرك.
- **العتاد: العملية المسيطرة موجودة كـ RTL متحقق منه، ومفيش عتاد فعلي.** ضرب المصفوفة×المتجه 4-بت (حوالي 95% من زمن
  التوليد و ≥ 99.9% من بايتات الأوزان، مقاس) مكتوب بـ SystemVerilog ومعاه الآن **حساب المقاييس والجمع على الوحدة نفسها**
  (fp32)، ومطابق بت-ببت لأوزان OLMoE الحقيقية **في محاكاة HDL فقط**.
- **الاستقلال عن NVIDIA على عتاد VOID: BLOCKED** — الخطوة الجاية (H1): الوحدة تشتغل على لوحة FPGA بقياس حقيقي
  ([FINAL_ROADMAP](docs/FINAL_ROADMAP.md))، ومحتاجة لوحة وأدوات المصنّع ([FINAL_BLOCKERS](docs/FINAL_BLOCKERS.md)).
- جديد: جلسات KV متعددة + مُجدول طلبات (`tools/vz_serve.py`)، واختبارات التخزين 21/21، وتحليل Kimi K3.1 Pro من ملف
  الإعداد الحقيقي (غير مدعوم: [FINAL_MODEL_COMPATIBILITY](docs/FINAL_MODEL_COMPATIBILITY.md)).

## المستندات (حسب مراحل المشروع)

| المرحلة | المستند |
|---|---|
| 1 — تحليل البحث المرفق (ORNL PIM survey) والأبحاث المشابهة | [docs/01-paper-analysis.md](docs/01-paper-analysis.md) |
| 2 — الإمكانية والقيود الفيزيائية | [docs/02-feasibility.md](docs/02-feasibility.md) |
| 3–5 — المعمارية، الخوارزميات، تصميم المحركات التسعة | [docs/03-architecture.md](docs/03-architecture.md) |
| 6–7 — النموذج الأولي والقياسات الحقيقية + إسقاط 2TB | [docs/04-prototype-results.md](docs/04-prototype-results.md) |
| 8 — خارطة الطريق والتطبيق | [docs/05-roadmap.md](docs/05-roadmap.md) |
| 6B + 7 — نموذج لغة حقيقي، التحقق، الجودة، الأداء، MoE أكبر من RAM | [docs/06-phase6b-real-llm.md](docs/06-phase6b-real-llm.md) |
| 7B — إقامة الطبقات، مخطِّط الذاكرة، الجلب المسبق، Sweep-Verify | [docs/07-memory-residency.md](docs/07-memory-residency.md) |
| 8 (بحث) — الإقامة التكيفية، أمان الذاكرة، KV، رأس اللغة، التخزين، المقارنة، VOID COMPUTE ENGINE | [docs/08-adaptive-memory-computing.md](docs/08-adaptive-memory-computing.md) |
| 8.1 — سلامة أدوات العتاد، الحساب مقابل الحركة، النموذج الأولي قرب البيانات، FPGA/UPMEM | [docs/08_1-hardware-compute-prototype.md](docs/08_1-hardware-compute-prototype.md) |
| 9 — دراسة GPU، تصميم VOID LANG/IR/ISA/COMPUTE ENGINE وخطته | [docs/09-void-lang-isa-compute-plan.md](docs/09-void-lang-isa-compute-plan.md) |
| 9 — التقرير: اللغة والمترجم والتعليمات ووقت التشغيل منفّذة ومقاسة | [docs/09_1-void-lang-compute-report.md](docs/09_1-void-lang-compute-report.md) |
| 10 — الخطة والحالة؛ 10A نماذج كثيفة؛ 10B دمج البث؛ 10C SSD خارجي؛ 10D التوازي | [10](docs/10-phase10-plan.md)، [10A](docs/10A-dense-model-report.md)، [10B](docs/10B-storage-integration-report.md)، [10C](docs/10C-external-ssd-report.md)، [10D](docs/10D-parallel-compute-report.md) |
| 10E–15 — التدقيق، الإكمال، المحاكي، المواصفة، FPGA، أداة NVIDIA، إعادة الإنتاج، النتائج، الحالة، السجل | [AUDIT](docs/PHASE10E_AUDIT.md)، [10E](docs/PHASE10E_COMPLETION_REPORT.md)، [SIM](docs/PHASE11_EXECUTABLE_SIMULATOR_REPORT.md)، [SPEC](docs/PHASE11_ARCHITECTURE_SPEC.md)، [FPGA](docs/PHASE12_VERIFIED_FPGA_COMPARISON.md)، [GPU harness](docs/PHASE13_GPU_BENCHMARK_HARNESS_REPORT.md)، [REPRO](docs/PHASE14_BENCHMARK_REPRODUCIBILITY_REPORT.md)، [ROADMAP](docs/PHASE15_ROADMAP_UPDATE.md)، [TESTS](docs/TEST_RESULTS.md)، [STATUS](docs/PROJECT_STATUS.md)، [LOG](docs/EXECUTION_LOG.md) |
| 11–15 — محرك الحوسبة، FPGA، الاستقلال عن GPU، منهجية NVIDIA، المعالج المخصص | [11](docs/11-void-compute-engine-report.md)، [12](docs/12-fpga-hardware-report.md)، [13](docs/13-gpu-independence-report.md)، [14](docs/14-nvidia-benchmark-report.md)، [15](docs/15-custom-processor-architecture.md) |
| VZP-1 — شريحة العرض (IHP SG13G2): الحالة، الـ RTL، التحقق، المساحة والتوقيت، جاهزية السيليكون، FPGA، الوصلة | [STATUS](hardware/void_zero_processor/VZP1_IMPLEMENTATION_STATUS.md)، [RTL](hardware/void_zero_processor/VZP1_RTL_COMPLETION_REPORT.md)، [VERIF](hardware/void_zero_processor/VZP1_VERIFICATION_REPORT.md)، [AREA/STA](hardware/void_zero_processor/VZP1_AREA_AND_TIMING_REPORT.md)، [SILICON](hardware/void_zero_processor/VZP1_SILICON_READINESS_CHECKLIST.md)، [FPGA](hardware/void_zero_processor/VZP1_FPGA_VALIDATION_GUIDE.md)، [LINK](hardware/void_zero_processor/VZP1_LINK_PROTOCOL.md) |
| المراجع | [docs/references.md](docs/references.md) |

## الكود

```
src/vz_kernels.{h,c}  VOID MATRIX ENGINE v0: أنوية f32 / mac (bit-plane+VNNI) / mac4n / lut (vpermb)
src/vz_bench.c        قياس الأنوية وعرض نطاق الذاكرة، مع التحقق من الخطأ مقابل مرجع double
src/vz_stream.c       VOID STORAGE + DATAFLOW v0: صيغة VZM، بث O_DIRECT بحلقة مخازن، مقارنة mmap
tools/vz_project.py   VOID OPTIMIZATION planner v0: نموذج الأداء، التحقق، إسقاط 2TB
results/              المخرجات الخام للقياسات المذكورة في 04

# المرحلة 6B + 7
src/vz_llm.{h,c}      VOID NEURAL + AI EXECUTION: Qwen2 و OLMoE، GQA، KV cache، MoE، بث O_DIRECT، ذاكرة خبراء
src/vz_qgemm.c        VOID MATRIX v1: F32 / Q8G64 / Q4G64 (VNNI)
tools/vz_import.py    safetensors → VZM v1 مع التحقق (checksum + إعادة بناء بت-ببت)
tools/vz_lib.py       ربط Python (ctypes) + المرمِّز
tools/vz_validate*.py المقارنة مع PyTorch طبقة-بطبقة
tools/vz_eval.py      perplexity + الأداء؛  tools/vz_moe_bench.py  قياس MoE تحت حد cgroup
tools/vz_generate.py  التوليد من البداية للنهاية
tests/test_vz.py      139 اختباراً آلياً (`python3 tools/run_tests.py --json r.json --md TEST_RESULTS.md`؛ test_external يحتاج root)
tools/vz_planner.py   VOID MEMORY RESIDENCY PLANNER؛ vz_profile.py المعايرة؛ vz_budget.py التشغيل تحت cgroup
tools/vz_prefetch_study.py, vz_sweep_verify.py   الجلب المسبق و A4
results/phase6b/, results/phase7/   المخرجات الخام
```

المتطلبات: Linux، gcc مع OpenMP، معالج x86 بـ AVX-512 (F/BW/VNNI/VBMI). لا يوجد مسار بديل لمعالجات أخرى بعد.

```bash
make && python3 tests/test_vz.py
# نموذج حقيقي (بعد تنزيل Qwen/Qwen2.5-0.5B إلى /models/qwen):
python3 tools/vz_import.py /models/qwen qwen-q4mix.vzm --wtype q4 --override 'tok_embd=q8' --override 'blk\.\d+\.(w_down|w_up|wv)=q8' --verify
python3 tools/vz_generate.py --hf /models/qwen --vzm qwen-q4mix.vzm --prompt "The capital of France is"
./build/vz_bench kernels 4096 4096 20
./build/vz_stream gen /data/model.vzm 8192 64      # 2.1 GB اصطناعي؛ زد الطبقات ليتجاوز RAM
./build/vz_stream run /data/model.vzm -B 32
python3 tools/vz_project.py
```

## ما هذا المشروع *ليس*
- ليس نسخة من llama.cpp أو FlexGen (لا يستخدم كودهما؛ يُستشهد بهما كأعمال سابقة).
- لا يستخدم PyTorch أو llama.cpp للتنفيذ؛ PyTorch مرجع تحقق فقط، ومكتبة `tokenizers` للترميز فقط.
- لا يدّعي التفوق على GPU.
