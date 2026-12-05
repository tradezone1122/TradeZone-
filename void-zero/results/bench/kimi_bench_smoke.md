# Kimi benchmark `smoke` (CPU; 2 layers; 1 rounds)

| config | prefill s (layer slice) | prefill tok/s | TPOT s | decode tok/s | TTFT s | peak RAM MB | bytes read GB | read MB/s (decode) | CPU util (decode) | expert wait s (decode) | identical | vs baseline (prefill / TPOT / bytes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blocking | 40.51 | 0.1481 | 26.231 | 0.03812 | None | 6855 | 8.92 | 148.3 | 0.33 | 3.45 | yes | baseline |
| s19_admit | 38.56 | 0.1556 | 24.729 | 0.04044 | None | 6877 | 8.99 | 160.1 | 0.34 | 2.77 | yes | -4.8 % / -5.7 % / +0.79 % |
