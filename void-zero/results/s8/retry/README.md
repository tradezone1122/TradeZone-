# TSan retry (master directive §12)

Retried in this session with no other large job using memory at the start (13 GB available of 15 GB), under
`scripts/tsan_check.sh` (library built with `-fsanitize=thread`, no OpenMP).

| Suite | Result |
|---|---|
| tests/test_cluster.py (S6: multi-process runtime, TCP, recovery, HTTP; new in this session) | **7/7 OK, 0 races** |
| tests/test_void_stream.py (real OLMoE, streaming I/O workers) | **KILLED by memory (exit 137), again**; 0 races reported before the kill |
| tests/test_void_prefetch.py (real OLMoE, prefetch workers) | **KILLED by memory (exit 137), again**; 0 races reported before the kill |

The first attempts are kept as `*_previous_killed.log`, the retries as `*_retry.log`.

**Not covered:** TSan on the two real-model suites. TSan's shadow memory plus the ~4 GB model exceeds this 15 GB VM.

**Alternative coverage (stated, not claimed as equivalent):**
* `tests/test_threads_tiny.py` runs the same stream I/O worker and prefetch worker code paths, with the threads
  asserted active, on a small synthetic MoE model. Under TSan: 0 races (results/s8/tsan_test_threads_tiny.log).
  This covers the thread code but not the real-model sizes and timing.
* To close the gap: run `sh scripts/tsan_check.sh tests/test_void_stream.py tests/test_void_prefetch.py` on a host
  with ≥ 64 GB RAM.
