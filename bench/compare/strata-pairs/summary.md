# Single-GPU crossover

A is Qwenstein. B is the named engine. Values are medians.
Time runs from the HTTP request to the first content or stream completion. Lower is better.
The cold stream rate is an estimate from the first to last visible delta. Higher is better.
See samples.csv for ranges and engine counters, calibration.csv for A/A, pairs.csv for order effects.

Passing turns including warmups and calibration: 270/270.

| Capacity | B | Turn | Engine | Passed | Visible s | Wall s | Stream t/s | RAM MiB | VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| 4096 | rustingstrata | cold | qwenstein | 6/6 | 2.0394 | 2.8321 | 80.474 | 34072 | 11067 |
| 4096 | rustingstrata | cold | rustingstrata | 6/6 | 1.9581 | 2.7992 | 76.08 | 23721 | 11899 |
| 4096 | strata | cold | qwenstein | 6/6 | 2.0403 | 2.8315 | 80.531 | 34089 | 11067 |
| 4096 | strata | cold | strata | 6/6 | 1.1196 | 1.5577 | 145.24 | 34414 | 11175 |
| 4096 | rustingstrata | warm | qwenstein | 6/6 | 0.38294 | 0.44257 | 116.54 | 34084 | 11067 |
| 4096 | rustingstrata | warm | rustingstrata | 6/6 | 0.39886 | 0.4526 | 53.097 | 23749 | 11899 |
| 4096 | strata | warm | qwenstein | 6/6 | 0.37686 | 0.4358 | 116.3 | 34112 | 11067 |
| 4096 | strata | warm | strata | 6/6 | 0.22031 | 0.25551 | 123.98 | 34484 | 11175 |
| 131072 | rustingstrata | cold | qwenstein | 6/6 | 64.61 | 65.504 | 71.434 | 36020 | 10853 |
| 131072 | rustingstrata | cold | rustingstrata | 6/6 | 56.76 | 57.717 | 69.051 | 26696 | 11899 |
| 131072 | strata | cold | qwenstein | 6/6 | 64.598 | 65.477 | 71.473 | 36010 | 10853 |
| 131072 | strata | cold | strata | 6/6 | 30.087 | 30.571 | 129.12 | 36067 | 11833 |
| 131072 | rustingstrata | warm | qwenstein | 6/6 | 0.43005 | 0.49597 | 103.41 | 36032 | 10853 |
| 131072 | rustingstrata | warm | rustingstrata | 6/6 | 0.69202 | 0.75093 | 47.528 | 27052 | 11899 |
| 131072 | strata | warm | qwenstein | 6/6 | 0.42608 | 0.49083 | 104.14 | 36034 | 10853 |
| 131072 | strata | warm | strata | 6/6 | 0.26938 | 0.31247 | 112.42 | 36252 | 11175 |
| 262144 | rustingstrata | cold | qwenstein | 6/6 | 132.86 | 133.86 | 62.732 | 37900 | 10853 |
| 262144 | rustingstrata | cold | rustingstrata | 6/6 | 127.38 | 128.41 | 61.964 | 29518 | 11899 |
| 262144 | strata | cold | qwenstein | 6/6 | 132.86 | 133.87 | 62.643 | 37898 | 10853 |
| 262144 | strata | cold | strata | 6/6 | 66.063 | 66.582 | 121.3 | 37439 | 11833 |
| 262144 | rustingstrata | warm | qwenstein | 6/6 | 0.48053 | 0.55526 | 90.333 | 37962 | 10865 |
| 262144 | rustingstrata | warm | rustingstrata | 6/6 | 0.98715 | 1.0522 | 43.192 | 30060 | 11899 |
| 262144 | strata | warm | qwenstein | 6/6 | 0.47599 | 0.54867 | 89.915 | 37962 | 10865 |
| 262144 | strata | warm | strata | 6/6 | 0.31263 | 0.35538 | 111.2 | 37626 | 11175 |

## Paired B/A

The interval spans all six ratios. The noise band uses both A/A series.
Comparisons are descriptive. No ratio is reported for a mismatched configuration.

| Capacity | B | Turn | Metric | Median | Interval | Noise | Result |
|---|---|---|---|---|---|---|---|
| 4096 | rustingstrata | cold | wall_s | 0.9948 | 0.9773–1.0008 | 6.96% | inconclusive |
| 4096 | rustingstrata | cold | visible_s | 0.9568 | 0.9431–0.9673 | 5.62% | inconclusive |
| 4096 | rustingstrata | cold | stream_tps | 0.9414 | 0.9210–0.9665 | 10.43% | inconclusive |
| 4096 | strata | cold | wall_s | n/a | n/a | n/a | unmatched KV and conversion |
| 4096 | strata | cold | visible_s | n/a | n/a | n/a | unmatched KV and conversion |
| 4096 | strata | cold | stream_tps | n/a | n/a | n/a | unmatched KV and conversion |
| 4096 | rustingstrata | warm | wall_s | n/a | n/a | n/a | unmatched stop and cache accounting |
| 4096 | rustingstrata | warm | visible_s | n/a | n/a | n/a | unmatched stop and cache accounting |
| 4096 | rustingstrata | warm | stream_tps | n/a | n/a | n/a | unmatched stop and cache accounting |
| 4096 | strata | warm | wall_s | n/a | n/a | n/a | unmatched KV and conversion |
| 4096 | strata | warm | visible_s | n/a | n/a | n/a | unmatched KV and conversion |
| 4096 | strata | warm | stream_tps | n/a | n/a | n/a | unmatched KV and conversion |
| 131072 | rustingstrata | cold | wall_s | 0.8805 | 0.8767–0.8821 | 0.20% | B lower |
| 131072 | rustingstrata | cold | visible_s | 0.8780 | 0.8743–0.8798 | 0.20% | B lower |
| 131072 | rustingstrata | cold | stream_tps | 0.9714 | 0.9412–0.9790 | 3.69% | inconclusive |
| 131072 | strata | cold | wall_s | n/a | n/a | n/a | unmatched KV and conversion |
| 131072 | strata | cold | visible_s | n/a | n/a | n/a | unmatched KV and conversion |
| 131072 | strata | cold | stream_tps | n/a | n/a | n/a | unmatched KV and conversion |
| 131072 | rustingstrata | warm | wall_s | n/a | n/a | n/a | unmatched stop and cache accounting |
| 131072 | rustingstrata | warm | visible_s | n/a | n/a | n/a | unmatched stop and cache accounting |
| 131072 | rustingstrata | warm | stream_tps | n/a | n/a | n/a | unmatched stop and cache accounting |
| 131072 | strata | warm | wall_s | n/a | n/a | n/a | unmatched KV and conversion |
| 131072 | strata | warm | visible_s | n/a | n/a | n/a | unmatched KV and conversion |
| 131072 | strata | warm | stream_tps | n/a | n/a | n/a | unmatched KV and conversion |
| 262144 | rustingstrata | cold | wall_s | 0.9592 | 0.9532–0.9628 | 0.20% | B lower |
| 262144 | rustingstrata | cold | visible_s | 0.9587 | 0.9527–0.9623 | 0.15% | B lower |
| 262144 | rustingstrata | cold | stream_tps | 0.9915 | 0.9620–1.0319 | 6.81% | inconclusive |
| 262144 | strata | cold | wall_s | n/a | n/a | n/a | unmatched KV and conversion |
| 262144 | strata | cold | visible_s | n/a | n/a | n/a | unmatched KV and conversion |
| 262144 | strata | cold | stream_tps | n/a | n/a | n/a | unmatched KV and conversion |
| 262144 | rustingstrata | warm | wall_s | n/a | n/a | n/a | unmatched stop and cache accounting |
| 262144 | rustingstrata | warm | visible_s | n/a | n/a | n/a | unmatched stop and cache accounting |
| 262144 | rustingstrata | warm | stream_tps | n/a | n/a | n/a | unmatched stop and cache accounting |
| 262144 | strata | warm | wall_s | n/a | n/a | n/a | unmatched KV and conversion |
| 262144 | strata | warm | visible_s | n/a | n/a | n/a | unmatched KV and conversion |
| 262144 | strata | warm | stream_tps | n/a | n/a | n/a | unmatched KV and conversion |
