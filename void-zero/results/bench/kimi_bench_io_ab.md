# Kimi benchmark `io_ab` (CPU; 4 layers; 2 rounds)

| config | prefill s (layer slice) | prefill tok/s | TPOT s | decode tok/s | TTFT s | peak RAM MB | bytes read GB | read MB/s (decode) | CPU util (decode) | expert wait s (decode) | identical | vs baseline (prefill / TPOT / bytes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s19 | 72.35 | 0.0829 | 42.729 | 0.0234 | None | 6546 | 22.84 | 146.2 | 0.28 | 22.86 | yes | baseline |
| s19_io | 60.26 | 0.0996 | 38.458 | 0.026 | None | 9415 | 22.84 | 171.6 | 0.35 | 4.45 | yes | -16.7 % / -10.0 % / +0.00 % |
| s19_io_admit | 61.03 | 0.0983 | 38.332 | 0.02609 | None | 9157 | 22.88 | 167.3 | 0.34 | 4.77 | yes | -15.6 % / -10.3 % / +0.15 % |
