# المراجع العلمية

المراجع مصنّفة حسب استخدامها في المشروع. الأرقام بين [ ] في 01 تشير إلى ترقيم البحث المرفق.
الأعمال التي لم تُقرأ نصوصها الكاملة في هذا المشروع موسومة بـ (†): استُخدمت لفكرتها العامة المعروفة فقط، ويجب
الرجوع إليها قبل الاستشهاد بأي رقم منها.

## البحث الأساسي المرفق
- K. Asifuzzaman, Y. He, T. Zhang, E. Tang, N. R. Miniskar, K. Teranishi, J. S. Vetter, "A Survey on the Expanding
  Scope and Interdisciplinary Opportunities for Processing-in-Memory Techniques," *IEEE Access*, vol. 14,
  pp. 18408–18427, 2026. DOI: 10.1109/ACCESS.2026.3659051. **(مقروء بالكامل)**

## PIM والحوسبة في الذاكرة (من خلال البحث المرفق ومراجعه)
- J. H. Park et al. (AttAcc), ASPLOS 2024؛ G. Heo et al. (NeuPIMs), ASPLOS 2024؛ Y. He et al. (PAPI), 2025 — كما وصفها البحث المرفق.
- A. Shafiee et al., "ISAAC: A Convolutional Neural Network Accelerator with In-Situ Analog Arithmetic in Crossbars," ISCA 2016.
- S. Lee et al., "Hardware Architecture and Software Stack for PIM Based on Commercial DRAM Technology" (Samsung HBM-PIM), ISCA 2021. (†)
- J. Gómez-Luna et al., "Benchmarking a New Paradigm: Experimental Analysis and Characterization of a Real Processing-in-Memory System" (UPMEM / PrIM), IEEE Access 2022. (†)
- O. Mutlu et al., "A Modern Primer on Processing in Memory," 2020/2022. (†)
- V. Seshadri et al., "Ambit: In-Memory Accelerator for Bulk Bitwise Operations Using Commodity DRAM Technology," MICRO 2017. (†)
- F. Gao, G. Tziantzioulis, D. Wentzlaff, "ComputeDRAM: In-Memory Compute Using Off-the-Shelf DRAMs," MICRO 2019. (†)
- J. Park et al., "Flash-Cosmos: In-Flash Bulk Bitwise Operations Using Inherent Computation Capability of NAND Flash Memory," MICRO 2022. (†)
- SNIA, *Computational Storage Architecture and Programming Model* (معيار). (†)

## تشغيل النماذج الأكبر من الذاكرة
- Y. Sheng et al., "FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU," ICML 2023. (†)
- K. Alizadeh et al., "LLM in a flash: Efficient Large Language Model Inference with Limited Memory," 2023 (ACL 2024). (†)
- Y. Song et al., "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU," 2023 (SOSP 2024). (†)
- Z. Liu et al., "Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time," ICML 2023. (†)
- W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023. (†)
- DeepSeek-AI, "DeepSeek-V3 Technical Report," 2024 — مثال MoE (671B إجمالي، ~37B نشطة لكل رمز). (†)

## فك الترميز التخميني
- Y. Leviathan, M. Kalman, Y. Matias, "Fast Inference from Transformers via Speculative Decoding," ICML 2023. (†)
  — معادلة الرموز المتوقعة لكل تمرير (1−a^(k+1))/(1−a) المستخدمة في `tools/vz_project.py`.
- C. Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling," 2023. (†)
- R. Svirschevski et al., "SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices," 2024. (†)

## الحساب منخفض البت وجداول البحث
- G. Park et al., "LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models," 2022 (ICLR 2024). (†)
- J. Wei et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge," 2024 (EuroSys 2025). (†)
- Y. Park et al., "Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs," ICML 2024. (†)
- S. Ma et al., "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits" (BitNet b1.58), 2024. (†)

## الأسس
- M. Horowitz, "Computing's Energy Problem (and what we can do about it)," ISSCC 2014 — أرقام الطاقة في 02. (†)
- S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," CACM 2009 — أساس القانونين 1 و 2. (†)
