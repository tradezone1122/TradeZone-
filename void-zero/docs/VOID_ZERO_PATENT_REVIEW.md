# VOID ZERO — Patent Review (US 2023/0118662 A1)

## Status: **BLOCKED — the patent file was not provided**

The directive asks for an analysis of `US20230118662A1.pdf`. The files uploaded to this session were: the Blackwell
technical brief, the RTX PRO 6000 datasheet, the four CUDA-samples parts, and (from an earlier session) an unrelated
survey paper. **No patent PDF is among them**, and this environment did not fetch it from the Internet. Writing a
summary of the patent's claims from memory would risk stating claims the document does not contain, so **no analysis
of its content is given here.**

## What will be done once the file is supplied
1. Bibliographic data (applicant, filing / priority dates, status — an *A1* publication is an application, not a
   granted patent; its claims may have changed or been abandoned).
2. Each independent claim broken into elements; drawings mapped to elements.
3. A table of VOID components (sequencer, QMV / MAC, attention engine, MoE routing / top-k, DMA, NoC, memory
   residency / weight streaming from storage) against each claim element: *no overlap / possible overlap / unclear*.
4. Ideas usable as published research vs. elements to avoid reproducing literally.

## Standing limits (apply regardless of the file)
- This is an engineering reading, **not legal advice**. Freedom-to-operate requires a qualified patent attorney, a
  full search (not one document), and the granted claims in each jurisdiction of interest.
- No statement here or in other VOID documents claims that VOID ZERO is free of patent risk.
- VOID's designs are written from public, long-standing techniques (tiling, bitonic networks, AXI DMA, XY routing,
  micro-scaling as published by OCP), each cited in the code or docs; that lowers, but does not remove, the need for
  review.
