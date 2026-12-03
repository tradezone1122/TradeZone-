# VOID ZERO — التقرير النهائي الشامل للتطوير (COMPLETE DEVELOPMENT REPORT)

**الفرع:** `claude/void-zero-memory-computing-qcfhzy` · **نقطة البداية:** commit `85b0e5a` (archive `void-zero-85b0e5a.zip`) · **آخر commit:** الـ commit اللي فيه التقرير ده (`git log -1`)، والـ hash القصير بتاعه هو نفسه اللي في اسم الأرشيف

**قاعدة التقرير:** كل رقم هنا عليه واحد من الأوسمة دي، ومفيش رقم بيتنقل من وسم لوسم:

| الوسم | معناه |
|---|---|
| **MEASURED-CPU** | اتقاس على CPU الآلة دي (VM: 4 vCPU Xeon، 15 GB RAM). مش VOID hardware. |
| **HDL-SIM** | محاكاة Icarus Verilog للـ RTL. عدد cycles، من غير أي تردد ساعة. |
| **FORMAL** | إثبات Yosys SAT k-induction. |
| **SYNTH-EST** | تقدير Yosys لعدد الـ cells. مش P&R ومش timing closure. |
| **SIMULATED** | الـ simulator المعماري (`tools/void_sim`). |
| **ARITH** | حساب من أبعاد الموديل. |
| **BLOCKED** | مش ممكن هنا، والسبب مذكور. |

**مفيش أي hardware حقيقي:**
- **MOCK FPGA:** software model، مش FPGA.
- **"Devices" في S6:** processes على CPU.
- **Kimi:** ماتشغّلش.
- **SSD الـ 5 TB:** ماتختبرش، الاختبارات كانت على أجهزة loop افتراضية.

---

## 1. حالة المشروع عند البداية (`85b0e5a`)

**Software stack كامل على CPU:**
- **الـ stack:** VOID LANG ← voidc ← VZX v0/v1 ← runtime ← kernels (Q4/Q8/F32 VNNI).
- **الموديلات:** 3 موديلات حقيقية (Qwen2.5-0.5B، OLMo-1B، OLMoE-1B-7B)، متطابقة bit-exact مع الـ engine ومتحقق منها ضد PyTorch.
- **الذاكرة:** streaming، expert cache، prefetch، paged KV.
- **التكميم:** AWQ-style Q4.
- **التشغيل والأمان:** KV sessions، batching (S1)، MXFP4 (S3)، fuzzing (S8)، و TSan جزئي.

**RTL:**
- **الموجود:** Q4 QMV lane، tile مع fp32 epilogue (pipelined)، ring NoC، cluster من 4 tiles، و AXI wrapper.
- **الـ backend:** `VZ_BK_FPGA` ضد MOCK.

**الاختبارات:** 207 PASS / 0 FAIL / 0 SKIPPED في 25 suite.

**الناقص:**
- S2 و S4–S7.
- H2–H9: Q8/FP32 lanes، vector unit، attention، router، sequencer، DMA، mesh، formal.
- مراجعة معمارية.
- اختبارات end-to-end.
- إطار benchmark موحّد.

## 2. كل الأعمال المنجزة

الترتيب الفعلي للتنفيذ:

S2 → S4 → **S6 قبل S5** → S5 → S7 → H2…H9 → H1.7 → المراجعة المعمارية → end-to-end → benchmark → إعادة TSan → regression

ليه S6 قبل S5: مفيش dependency بينهم، و S6 كانت جاهزة للاختبار الأول.

| المرحلة | اللي اتعمل | النتيجة | الوسم |
|---|---|---|---|
| S2 | نموذج expert-parallel dispatch في الـ simulator + microbenchmark للـ contention (`vz_compute_bench conc`)، من غير fitting | خطأ decode لـ OLMoE **−3.2%**، والـ gate كان ≤ 15% → PASS (كان +26%) | SIMULATED مقابل MEASURED-CPU |
| S4 | VZX v2: `LATT` (linear attention / gated delta rule)، `MLA` (latent KV)، `SATT` (DSA sparse)، `SROUTE` (sigmoid routing) + shared experts | 17/17 ضد صيغ float64 مستقلة؛ برامج v0/v1 من غير تغيير | MEASURED-CPU |
| S6 | multi-device runtime: كل device عبارة عن process على CPU، TCP، placement، recovery بإعادة تشغيل الـ KV، HTTP، monitoring | 7/7؛ Qwen الحقيقي على 3 processes **bit-identical**؛ قتل process وعمل recovery بيدّي نفس الـ tokens | MEASURED-CPU |
| S5 | Kimi K3.1 Pro adapter على مستوى الـ metadata | 9/9؛ **الموديل ماتشغّلش** | — |
| S7 | Q4 بـ error-feedback (GPTQ-style)، بنفس الـ format ونفس الـ kernel | فجوة الـ held-out = **29.5%** من فجوة Q4 (الـ gate ≤ 50%) → **PASS**؛ كل ملف لوحده ≤ 50% (long_eval 48%)؛ Q4-AW (المرحلة 17) 27.9% أحسن شوية؛ نفس الحجم 4,004,646,912 byte | MEASURED-CPU |
| H2 | Q8 lane، FP32 lane | Q8 مطابق تمامًا (منها 100 group حقيقية من OLMoE) + FORMAL لكل element؛ FP32 bit-exact على صفوف router حقيقية | HDL-SIM / FORMAL |
| H3 | VPU بـ microcode (16 عملية fp32) | bit-exact؛ exp 0.74 / rsqrt 1.29 / recip 1.23 ulp | HDL-SIM |
| H4 | attention engine | bit-exact؛ rel 1.7e-7 مقابل f64 | HDL-SIM |
| H5 | MoE engine (softmax أو sigmoid+bias، top-k، combine)، اتوسّع لحد E ≤ 1024 و k ≤ 31 | أبعاد Kimi (896/16) bit-exact، 74,703 cycle | HDL-SIM |
| H6 | VZX-H sequencer + مترجم VZX → VZX-H | برامج VZX حقيقية مقابل الـ C runtime: rel 1.1e-7، والـ ids متطابقة | HDL-SIM |
| H7 | AXI4 DMA | 0 مخالفات protocol؛ خصائص AXI PROVEN مع أي slave | HDL-SIM / FORMAL |
| H8 | 2-D mesh NoC | كل packet بتوصل مرة واحدة وبالترتيب؛ 6 مواقع router PROVEN؛ 5.3 k cells | HDL-SIM / FORMAL / SYNTH-EST |
| H9 | formal | mesh ×6، DMA، Q4 lane 64/64، Q8 lane 64/64 PROVEN | FORMAL |
| H1.7 | أداة إعادة معايرة الـ FPGA preset (fit، قبول عند خطأ ≤ 20%، وبترفض توسم بيانات مش hardware على إنها measured) | 2/2؛ التشغيل الحقيقي BLOCKED (B1) | — |
| المراجعة | الـ 12 سؤال (`docs/ARCHITECTURE_REVIEW.md`) | 3 عيوب اتصلحت، 8 بنود (A1–A8): A1 و A5 خلصوا، A2/A4/A6/A7 جزئي، A3 لسه، A8 BLOCKED — `docs/REPORT_ARCHITECTURE_COMPLETION.md` | HDL-SIM |
| E2E | نص → tokenizer → voidc → VZX → runtime → نص؛ cluster عبر HTTP | Qwen مقابل PyTorch FP32 top-1 **95.8%**؛ OLMoE Q4-AW مقابل Q8 **93%** (الـ gate ≥ 80% اتحدد قبل التشغيل)؛ HTTP = process واحد | MEASURED-CPU |
| Benchmark | `tools/vz_bench.py`: 11 metric، أوسمة، comparison guard | Qwen 4 threads **45.7 tok/s** decode، OLMoE Q4-AW **18.3 tok/s**؛ الطاقة و J/token **BLOCKED** (مفيش RAPL في الـ VM)؛ الـ bandwidth NOT_REPORTED؛ أول تشغيل فشل بـ bug في الأداة واتحفظ كدليل (`results/bench/failed_run1`) | MEASURED-CPU / BLOCKED |
| TSan | إعادة محاولة | `test_cluster` 0 races؛ suites الـ stream والـ prefetch بموديل حقيقي **اتقتلت بسبب الذاكرة تاني** | MEASURED-CPU |

## 3. كل الاختبارات ونتائجها

الـ regression الكامل النهائي (`python3 tools/run_tests.py`)، على الـ RTL والـ software النهائيين:

- **40 suite، و 298 PASS، و 0 FAIL، و 0 SKIPPED** في 1,420 ثانية.
- كل suite ليها حد 2,400 ثانية، واللي بتعدّيه بتتحسب FAIL (TIMEOUT).

التفاصيل في `results/final_regression/TEST_RESULTS.md` و `docs/REPORT_FINAL_REGRESSION.md`.

**الـ formal:**
- H9: كل الـ 135 proof بقوا PROVEN (mesh ×6، DMA، Q4 ×64، Q8 ×64).
- البنود A: كل الـ 3 proofs بقوا PROVEN.

**مشاكل طلعت أثناء الـ regression نفسه، ومتسجّلة:**
- أول محاولة علّقت أكتر من ساعتين. السبب إن Icarus كان بيلف على `vz_vpu_simd` من ساعة الـ workaround بتاع Verilator. اتصلحت، واتضاف حد زمني للـ runner، والـ log متحفوظ.

**BLOCKED:**
- SSD خارجي حقيقي.
- FPGA حقيقي.
- GPU NVIDIA.
- الطاقة.
- تشغيل Kimi.

**اختبارات جديدة في الجلسة دي:**

| الـ suite | عدد الاختبارات |
|---|---|
| `test_ops2` (S4) | 17 |
| `test_cluster` (S6) | 7 |
| `test_kimi_adapter` (S5) | 9 |
| `test_quant_gptq` (S7) | 4 |
| `test_rtl_engine` (H2–H8) | 11 |
| `test_h1_recal` (H1.7) | 2 |
| `test_e2e_stack` | 3 |
| `test_bench` | 8 |

**Formal:** نتائجها في `results/h9/`.

**الاختبارات اللي فشلت أثناء التطوير، ماتخبّتش، واتصلحت:**
- **rsqrt:** كانت 39 ulp → بقت 1.29 ulp.
- **Router induction:** المحاولة الأولى فشلت.
- **DMA induction:** المحاولة الأولى فشلت.
- **Arbiter rewrite:** أول نسخة من إعادة كتابة الـ arbiter فشلت في الـ induction، والـ log متحفوظ.
- **Q4 lane:** الـ monolithic proof عمل TIMEOUT بعد 26 دقيقة، فاتقسم proof لكل element.

**الاختبارات اللي فشلت ولسه متسجّلة FAILED:**
- **Yosys synthesis للـ FP32 lane (NE = 4):** out of memory، حتى مع حد 12.8 GB و 9 GB.
- **TSan على suites الـ stream والـ prefetch بموديل حقيقي:** اتقتلت بسبب الذاكرة.

## 4. الملفات الجديدة والمعدّلة (من `85b0e5a`)

**RTL جديد:**
- `rtl/vz_q8_lane.sv`، `vz_fp32_lane.sv`، `vz_vpu.sv`، `vz_vpu_ucode.svh` (مولَّد)، `vz_attn.sv`، `vz_moe.sv`، `vz_engine.sv`، `vz_dma.sv`، `vz_mesh_router.sv`، `vz_mesh.sv`
- `rtl/tb/tb_{vpu,lanes,engine,dma,mesh}.sv`
- `rtl/formal/{fv_lanes.sv,fv_lane.ys,fv_mesh.ys,fv_dma.ys,run_formal.sh}`
- `rtl/synth_h2h9.sh`

**C:**
- جديد: `src/vz_ops2.c`، `src/vz_ops2.h`
- معدّل: `src/vz_rt.c`، `src/vz_rt.h`، `src/vz_compute_bench.c`، `Makefile`

**Python:**
- جديد: `tools/vz_vpu.py`، `vz_kimi.py`، `vz_cluster.py`، `vz_calib_hess.py`، `vz_bench.py`، `vz_ops2_bench.py`، `void_sim/measure_cpu.py`، `void_sim/recalibrate_fpga.py`
- معدّل: `tools/vz_import.py` (GPTQ، `add_tensors`)، `voidc/vzx.py` (v2)، `void_sim/sim.py`، `void_sim/run_programs.py`، `vz_final_matrix.py`، `vz_phase17_awq_eval.py`

**Tests:**
- جديد: `tests/test_{ops2,cluster,kimi_adapter,quant_gptq,rtl_engine,h1_recal,e2e_stack,bench}.py`
- معدّل: `test_void_sim.py`

**Docs:**
- جديد: `docs/S2_EXPERT_PARALLEL_SIM.md`، `S4_ADVANCED_OPS.md`، `S5_KIMI_ADAPTER.md`، `S6_MULTI_DEVICE_RUNTIME.md`، `S7_QUANTIZATION.md`، `H2_H9_RTL.md`، `ARCHITECTURE_REVIEW.md`، والتقرير ده.
- معدّل: `EXECUTION_LOG`، `FINAL_ROADMAP`، `FINAL_FEATURE_MATRIX` (+json)، `FINAL_BLOCKERS`، `FINAL_HARDWARE_READINESS`، `FINAL_MODEL_COMPATIBILITY`، `FINAL_PROJECT_STATUS`، `FINAL_TEST_RESULTS`، `FINAL_GPU_INDEPENDENCE_REPORT`، `FINAL_BUILD_AND_INSTALLATION_GUIDE`، `FEATURE_STATUS`

**Results:** `results/{s2,s5,s7,s8/retry,h2_h9,h9,e2e,bench}/`

**Scripts:** `scripts/fuzz_check.sh`

**مفيش أي ملف أصلي اتمسح.** الملفات الوحيدة اللي اتمسحت كانت مخرجات اتعملت في الجلسة دي، واتعمل لها build من جديد:
- ملف GPTQ جزئي، بعد ما الـ worker اتعمل له restart.
- ملف GPTQ كامل من غير overrides للـ head، اتمسح عشان مساحة الديسك وعشان المقارنة تبقى عادلة. الـ log بتاعه متحفوظ.

## 5. حالة كل مرحلة S و H

| المرحلة | الحالة |
|---|---|
| S1 | PASS (batching، الجلسة اللي فاتت) |
| S2 | PASS |
| S3 | PARTIAL (مفيش checkpoint MXFP4 حقيقي) |
| S4 | PASS |
| S5 | PARTIAL (metadata)، والتشغيل BLOCKED (B3، B6) |
| S6 | PASS (CPU processes) |
| S7 | PASS (gap ratio 29.5%، `results/s7/gptq_eval.json`) |
| S8 | fuzzing PASS؛ TSan PARTIAL |
| H1.1–H1.3 | PASS |
| H1.4 | وثيقة متطلبات (B2) |
| H1.5 | templates (B1) |
| H1.6 | PASS ضد MOCK بس |
| H1.7 | الـ workflow PASS؛ التشغيل الحقيقي BLOCKED (B1) |
| H2 | PASS (simulation + formal للـ Q8)؛ synthesis الـ FP32 FAILED (ذاكرة الأداة) |
| H3 | PASS |
| H4 | PASS (وظيفيًا؛ الأداء ضعيف، A2) |
| H5 | PASS |
| H6 | PARTIAL (مفيش QMV/DMA ops) |
| H7 | PASS |
| H8 | PASS |
| H9 | PARTIAL (الـ VPU والـ engine مش formal) |

## 6. حالة معمارية المعالج

**كل وحدات خطوة decode موجودة كـ RTL متحقق منه بالمحاكاة:**
- matrix lanes: Q4، Q8، FP32
- vector unit
- attention
- MoE routing
- sequencer
- DMA
- mesh

**المراجعة (`docs/ARCHITECTURE_REVIEW.md`) بتقول بوضوح إن المعمارية لسه مش قابلة للتوسع لـ ASIC متعدد الوحدات:**

| المشكلة | الرقم | الوسم |
|---|---|---|
| VPU scalar | ~11.5 cycle لكل n·D في attention head | HDL-SIM؛ OLMoE عند n = 1024 ≈ 24 M cycle لكل layer لكل token |
| top-k sequential | 2·E·k؛ Kimi = 74.7 k cycle لكل قرار routing | HDL-SIM |
| عناوين VZX-H | 16-bit (256 KB) | — |
| الـ sequencer | مش بيتحكم في QMV ولا الـ DMA | — |
| الـ DMA | 32-bit، burst واحد معلّق في المرة | — |
| الـ mesh | من غير virtual channels | — |
| الصيغ | مفيش MXFP4/FP8/BF16 في الـ RTL | — |
| تحضير ASIC | fp single-cycle، ذاكرة flops/behavioural، مفيش DFT/UPF | — |

**العيوب اللي اتصلحت في الجلسة دي:**
- **حد الـ MoE:** كان E ≤ 64، بقى E ≤ 1024 بنفس الـ encoding.
- **مساحة الـ mesh router:** `% 5` كانت بتعمل 25 divider، فالمساحة كانت 176,300 cell وبقت 5,301 (أصغر 33 مرة) بنفس السلوك، واتعمل لها formal تاني.
- **FP32 lane:** اتعادت هيكلته. الـ synthesis لسه FAILED.

**البنود المفتوحة A1–A8 في `docs/FINAL_ROADMAP.md`، وكل بند ليه gate قابل للقياس.**

## 7. حالة الـ Compiler والـ Runtime

- **VOID LANG → voidc (IR، passes، register allocation) → VZX v0/v1/v2:** الـ loader بيعمل validation لكل opcode، وفيه حدود للذاكرة.
- **الـ runtime:**
  - CPU backend: COMPLETE.
  - NDP: emulated.
  - FPGA backend: MOCK.
- **multi-process runtime (S6):** الـ placement متوازن بعدد bytes الأوزان، وفيه recovery بإعادة تشغيل الـ KV، و HTTP.
- **End-to-end من النص للنص اتحقق منه على موديلين حقيقيين.**
- **مترجم VZX → VZX-H:** بيربط الـ compiler بالـ hardware sequencer. أي op مش مدعومة بيبلّغ عنها، ومش بيسقطها بصمت.
- **الناقص:**
  - syntax في VOID LANG لعمليات v2 (البرامج دلوقتي بتستخدم الـ assembler).
  - برنامج Kimi كامل.

## 8. حالة توافق Kimi

**الحالة: PARTIAL (adapter)، والتشغيل BLOCKED. Kimi ماتشغّلش، ومفيش ادعاء بدعمه.**

**المتحقق منه:**
- **الـ tensor plan:** بيغطي الـ index الحقيقي (497,172 tensor، 0 ناقص).
- **الـ headers:** 10,835 من headers حقيقية، 0 اختلاف.
- **MXFP4 repack:** bit-exact مقابل packer مستقل.
- **بلوك MoE بشكل Kimi في VZX v2:** مطابق لـ numpy. SiLU مستخدمة مكان `situ` اللي تعريفها مش متاح.
- **routing بأبعاد Kimi في الـ RTL:** HDL-SIM.

**الناقص:**
- KDA conv1d / gates.
- DSA فوق الـ latent cache.
- `situ`.
- attn-res.
- البرنامج الكامل.
- الـ checkpoint نفسه: 1,560 GB (B3) ومساحة ≥ 1.6 TB (B6).

**ARITH:** 25.8 GB قراءة experts لكل token.

## 9. حالة دعم الـ SSD

- **الـ software:**
  - كشف الجهاز، الـ index، الـ fingerprint.
  - تحميل جزئي.
  - فصل الجهاز ثم الاستئناف.
  - كشف التلف.
  - سياسة المساحة.
- **الاختبار:** `test_external` و `test_storage_safety`، على **أجهزة loop افتراضية** (صورة ext4 على قرص الـ VM). الأداة بتبلّغ بصراحة إن جهاز loop مش "خارجي".
- **اختبار القبول على SSD حقيقي 5 TB: BLOCKED (B6).** الإجراء جاهز (`docs/10C`، `tools/vz_hw_suite.sh`). **مفيش ادعاء باختبار 5 TB.**

## 10. جاهزية الـ FPGA

**جاهز للتشغيل لما توصل لوحة:**
- **RTL:** كل الوحدات، lint نظيف.
- **AXI4-Lite / Stream wrapper:** `vz_axi_tile`.
- **flow templates:** `fpga/`.
- **backend:** `VZ_BK_FPGA` (اتحقق منه ضد MOCK).
- **إعادة المعايرة:** أداة H1.7.
- **متطلبات اللوحة:** R1–R11.

**SYNTH-EST بس:**

| الوحدة | التقدير |
|---|---|
| tile | ~46 k LUT |
| Q8 lane | 27.5 k cells |
| VPU | 6.6 k cells + 3 BRAM36 |
| engine | 6.3 k cells |
| DMA | 1.4 k cells |
| router | 5.3 k cells |

**مفيش P&R ولا timing ولا bitstream: BLOCKED (B1، B2).**

## 11. جاهزية الـ ASIC

**NOT STARTED / BLOCKED (B7).**

الـ RTL مش بيعمل instantiate لأي primitive خاص بـ FPGA، فممكن يتنقل.

**المتطلبات المحددة (المراجعة §11):**
- SRAM macros من memory compiler.
- pipelining لعمليات fp32.
- DFT (scan، BIST).
- UPF / power gating.
- CDC.
- HBM / PCIe PHY و controller (IP مرخّص).
- PDK.
- formal للـ VPU والـ engine.

## 12. قياسات الأداء: الحقيقية والمحاكاة، كل واحدة لوحدها

**MEASURED-CPU (الـ VOID runtime على الـ CPU. ده مش VOID hardware):**
| الموديل | threads | decode tok/s (median، min–max، 3 runs) | TTFT s | ITL ms | RSS GB | PPL |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4mix | 1 | 16.16 (15.28–16.72) | 1.452 | 61.9 | 1.02 | 21.68 |
| Qwen2.5-0.5B Q4mix | 2 | 26.72 (23.45–33.08) | 0.481 | 37.4 | 1.02 | 21.68 |
| Qwen2.5-0.5B Q4mix | 4 | 45.69 (41.71–52.74) | 0.267 | 21.9 | 1.02 | 21.68 |
| OLMoE-1B-7B Q4-AW | 1 | 7.55 (7.43–9.89) | 2.992 | 132.4 | 4.19 | 15.73 |
| OLMoE-1B-7B Q4-AW | 2 | 14.80 (13.84–15.56) | 1.537 | 67.6 | 4.19 | 15.73 |
| OLMoE-1B-7B Q4-AW | 4 | 18.31 (17.54–20.35) | 0.981 | 54.6 | 4.19 | 15.73 |

prompt 64 token، 32 token توليد؛ `results/bench/{qwen,olmoe}.json`. الطاقة و J/token: **BLOCKED** (مفيش energy counter). مفيش مقارنة مع NVIDIA: مفيش GPU هنا.

**SIMULATED (simulator، `results/s2/sim_programs_s2.json`):**

| الـ preset | decode Qwen | decode OLMoE |
|---|---|---|
| `fpga_hbm_32t` | 995.4 tok/s | 269.6 tok/s |

ده تقدير لمعمارية مش موجودة، **مش قياس**.

**HDL-SIM (cycles، من غير تردد):**
- attention head عند n = 1024 و D = 128: 1,502,119 cycle.
- routing بأبعاد Kimi: 74,703 cycle.
- routing بأبعاد OLMoE: 4,479 cycle.

**ARITH (حدود عليا من الـ bandwidth بس):**

| الموديل | 42.7 GB/s (الـ host، MEASURED-CPU) | 460 GB/s (HBM2e stack) |
|---|---|---|
| Kimi | ≈ 1.7 tok/s | ≈ 17.8 tok/s |

## 13. القياسات اللي ماقدرناش ننفذها

- **الطاقة، J/token، perf/W:** مفيش RAPL ولا sensors (B5). الإطار بيسجّلها BLOCKED، ومش بيقدّرها من الـ TDP.
- **أي أداء على FPGA أو ASIC:** B1، B7.
- **مقارنة NVIDIA:** B4. الـ harness والـ preflight جاهزين.
- **SSD الـ 5 TB:** B6.
- **تشغيل Kimi:** B3، B6.
- **timing / Fmax:** B1.
- **TSan على suites الـ stream والـ prefetch بموديل حقيقي:** الذاكرة.
- **synthesis الـ FP32 lane عند NE = 4:** ذاكرة الأداة.

## 14. كل الـ Hardware blockers

| # | الـ blocker | الجاهز هنا |
|---|---|---|
| B1 | FPGA حقيقية + أدوات الـ vendor | RTL، wrapper، templates، backend، أداة معايرة |
| B2 | مواصفات اللوحة الموثّقة | R1–R11 + checklist |
| B3 | checkpoint Kimi الكامل | adapter + plan + checks |
| B4 | NVIDIA GPU (للقياس بس) | harness + preflight + guard |
| B5 | قياس طاقة حقيقي | دعم RAPL في `vz_bench` |
| B6 | SSD خارجي حقيقي 5 TB | الكود + اختبارات افتراضية |
| B7 | موارد ASIC (PDK، EDA، tape-out) | قائمة متطلبات ASIC |

**مفيش حاجة اتشرت، ولا اتطلبت خدمة مدفوعة.**

## 15. قائمة المشتريات الضرورية لاحقًا (مواصفات فنية؛ القرار والسعر عند المالك)

مفيش موديل أو سعر متسمّي، لأن مواقع الـ vendors مش متاحة من هنا (B2). كل مواصفة جاية من قياسات المشروع.

1. **لوحة FPGA (B1):**
   - **المنطق:** ≥ 46 k LUT، ~7 k FF، 128 BRAM36، و 26 DSP للـ tile الواحدة. والأفضل ≥ 185 k LUT و ~500 BRAM36 لـ 4 tiles، بحيث المنطق ما يزيدش عن 50–60% من الجهاز.
   - **الذاكرة الخارجية:** ≥ 4 GB (والأفضل 8–16 GB). الـ bandwidth ≥ 72 GB/s عشان 100 tok/s على OLMoE، و HBM لأكتر من 300 tok/s.
   - **الربط:** PCIe DMA + AXI4-Lite BAR + MSI.
   - **الأدوات:** ترخيص أدوات الـ vendor للجهاز ده، و driver لـ Linux.
   - **القياس:** sensors طاقة على اللوحة.
   - (`docs/H1_BOARD_REQUIREMENTS.md`)
2. **SSD خارجي (B6):**
   - **السعة:** ≥ 2 TB. الخطة كانت 5 TB، وده كفاية لـ Kimi (1.56 TB) + التحويل.
   - **الواجهة:** NVMe على USB 3.2 Gen 2×2 أو Thunderbolt، قراءة تتابعية ≥ 2 GB/s.
   - **التحميل:** mount مصرّح بيه.
3. **قياس الطاقة (B5):** power meter على PCIe/الحائط بـ sampling ≥ 10 Hz، أو host فيه RAPL مكشوف للـ VM.
4. **الوصول لـ NVIDIA GPU (B4):** للقياس المرجعي بس (إيجار أو وصول، مش شراء، حسب رغبة المالك). CUDA + llama.cpp CUDA build.
5. **مساحة للتطوير:** host بـ RAM ≥ 64 GB. ده بيقفل TSan للـ suites الكبيرة، و Yosys للـ FP32 lane والـ cluster المسطّح.
6. **ASIC (B7):** PDK، SRAM compiler، تراخيص EDA، فريق تصميم وتحقق، tape-out، واختبار الشريحة. ده قرار استراتيجي بعد نجاح مرحلة الـ FPGA.

## 16. الخطوة التالية بالضبط

1. **هنا، من غير hardware:** A1 + A2، يعني SIMD VPU (8–16 lane) و attention على مصفوفة الـ MAC.
   - **الـ gate:** attention head bit-exact، و ≤ 1.5 cycle لكل n·D (النهارده 11.5).
   - بعد كده A5: QMV / DMA ops في VZX-H، وطبقة OLMoE كاملة في HDL-SIM مطابقة للـ C runtime.
2. **بموافقة المالك:** اختيار لوحة FPGA من المواصفات R1–R11 (B1/B2). وبعدها: H1.5 (P&R) ← `tests/test_fpga_backend.py` على اللوحة ← H1.7 (`tools/void_sim/recalibrate_fpga.py` بقياسات حقيقية، والقبول عند خطأ ≤ 20%).

**أول أمر يتنفذ لاستكمال الشغل:**

```
python3 tests/test_rtl_engine.py
```

ده خط الأساس. وبعده تبدأ A1 في `rtl/vz_vpu.sv` و `tools/vz_vpu.py`، حسب gate البند A1 في `docs/FINAL_ROADMAP.md`.

## ملحق: البنود A وطبقة OLMoE في الـ RTL (الجزء الأخير من الجلسة)

| البند | الحالة | الدليل |
|---|---|---|
| A1 SIMD VPU | **DONE** — attention بـ 0.16 cycle لكل n·D (L16) بدل 11.9، bit-exact | `results/a1a2/attn_cycles.json` |
| A2 attention n = 1024 | **PARTIAL** — bit-exact، بس الـ K/V لسه مقيمة في الذاكرة المحلية (مفيش streaming من الخارج) | نفس الملف |
| A3 top-k متوازي | **NOT DONE** (74,703 cycle عند حجم Kimi) | H5 |
| A4 DMA | **PARTIAL** — `vz_dma_mo` بأربع bursts معلّقة، PROVEN formally، أسرع 3.9× عند latency 100؛ بس عرضه 32-bit، والـ gate ≥ 32 B/cycle **ماتحققش** | `results/a_items/dma_mo_results.json` |
| A5 VZX-H v2 + طبقة OLMoE كاملة | **DONE** — طبقة 3، تلات positions، bit-exact مع الـ model، والفرق مع الـ C runtime ≤ 1.6e-7، والـ experts متطابقين | `docs/REPORT_RTL_INTEGRATION.md` |
| A6 NoC VCs | **PARTIAL** — الاختبارات العشوائية بتثبت عزل الـ classes؛ مفيش formal، ومش متوصّل في `vz_mesh` | `results/a_items/noc_vc_results.json` |
| A7 MXFP4/FP8/BF16 | **PARTIAL** — decoder اتفحص exhaustively (70,144 code، 0 اختلاف)؛ مش متوصّل في الـ datapath | `results/a_items/fmt_dec_results.json` |
| A8 ASIC | **BLOCKED (B7)** — مفيش PDK | `docs/REPORT_ASIC_READINESS.md` |

**Bugs حقيقية اتلقت واتصلحت:**
- `vz_qmv_unit`: الـ burst length بيلف عند 512 beat فاضلة، وده كان بيعمل hang. لقاه تشغيل طبقة OLMoE.
- `vz_vpu_simd`: `err_clr` تحت stall كان بيسيب `done_err` والـ code صفر. لقاه الـ formal.
- `vz_dma_mo`: كان بيبدأ burst جديد في نفس الـ cycle اللي جه فيه الـ error. لقاه الـ formal.

**Formal:**
- engine2 sequencer اتثبت (PROVEN) مهما كان سلوك الوحدات.
- `vz_dma_mo` و VPU control اتثبتوا (PROVEN).
- إثباتات H9 اتعادت على الـ RTL الحالي: 6 mesh + DMA، كلهم PROVEN.

**التقارير السبعة:** `docs/REPORT_ARCHITECTURE_COMPLETION.md`، `REPORT_RTL_INTEGRATION.md`، `REPORT_FORMAL_VERIFICATION.md`، `REPORT_KIMI_COMPATIBILITY.md`، `REPORT_FPGA_READINESS.md`، `REPORT_ASIC_READINESS.md`، `REPORT_FINAL_REGRESSION.md`.

**لسه زي ما هو:**
- Kimi ماشتغلش، لأن مفيش checkpoint على الجهاز (1.56 TB).
- مفيش FPGA ولا timing.

---

**الأرشيف:** `void-zero-<hash>.zip`، اتعمل بـ `scripts/package.sh` (`git archive` للملفات المتتبّعة بس: من غير موديلات، ولا build، ولا أسرار)

**المستويات LEVEL 1–12:** `docs/FINAL_PROJECT_STATUS.md` §7. كل مستوى متقيّم لوحده، ومفيش نسبة إنجاز مجمّعة.
