# Manuscript tables

## Study sample

| Stage | Matches | Rallies | Shots |
|---|---:|---:|---:|
| Merged records | 91 | 5,888 | 63,410 |
| Train after winner check | 62 | 4,035 | 43,089 |
| Validation after winner check | 14 | 876 | 10,142 |
| Test after winner check | 15 | 966 | 10,033 |

Eleven rallies (146 shots) lacked a recorded winner. Fourth-shot candidates by split (train, validation, test): 3,392, 753, 816. The condition-specific analysis also requires positive remaining budgets and the applicable policy input range.

## Starting budgets (J/kg)

| Cost model | P25 | P50 | P75 | P90 |
|---|---:|---:|---:|---:|
| M0_v2 | 195.32 | 348.26 | 582.96 | 906.06 |
| M3_v2 | 197.53 | 353.97 | 591.27 | 923.47 |

## Held-out log loss

| Prediction target | Events | Shot frequency | Markov / intercept-only | With load |
|---|---:|---:|---:|---:|
| Rally ends | 6,967 | 0.3485 | 0.3425 | — |
| Next shot type | 6,149 | 1.9761 | 1.2707 | — |
| Next zone given a continuing shot | 5,420 | 2.0128 | 1.8641 | — |
| Hitter wins given rally end | 816 | 0.5514 | 0.5612 | M0 0.5653, M3 0.5660 |

## Model win value in environment C

| Cost model | Previous Bellman (%) | Bellman (%) | CQL (%) | Bellman minus CQL [95% MC interval] (pp) |
|---|---:|---:|---:|---:|
| M0_v2 | 68.06 | 69.28 | 56.17 | +13.11 [13.01, 13.20] |
| M3_v2 | 68.55 | 69.78 | 56.52 | +13.25 [13.16, 13.35] |

Values average 32 common-domain conditions. The paired interval measures simulation error.
