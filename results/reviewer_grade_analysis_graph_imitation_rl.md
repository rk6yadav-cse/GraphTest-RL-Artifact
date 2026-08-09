# Reviewer-Grade Analysis

Source CSV: `results/latest_sessions.csv`
Mutant manifest: `mutants/manifest.csv`

## Dataset Summary

- Sessions: 30300
- Agents: flat_rl, graph, graph_imitation_rl, graph_masked_rl, graph_rl, graph_temporal_rl, lap_matrix, random, scripted, structured
- Games: match3, maze, tile2048
- Unique faulty game-mutant pairs: 300
- Repetitions: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
- False-positive sessions on correct games: 0

## Mutation Corpus Summary

- Manifest records: 300
- By game: `match3`=100, `maze`=100, `tile2048`=100
- Equivalent status: `not_assessed`=300

| Operator | Count |
| --- | ---: |
| `arithmetic_operator_replacement` | 10 |
| `arithmetic_sign_replacement` | 30 |
| `boolean_assignment_replacement` | 20 |
| `boolean_condition_replacement` | 70 |
| `conditional_boundary_negation` | 10 |
| `conditional_collision_negation` | 10 |
| `conditional_guard_negation` | 30 |
| `conditional_threshold_replacement` | 50 |
| `numeric_constant_replacement` | 10 |
| `relational_operator_replacement` | 20 |
| `statement_replacement` | 30 |
| `string_assignment_replacement` | 10 |

## Agent Metrics

| Agent | Faulty Sessions | Detected | Session Kill Rate | 95% Bootstrap CI | Unique Mutants Killed | Invalid Action Rate | Median First Failure | State Cov. | Transition Cov. | JS Cov. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `graph` | 3000 | 2040 | 0.680 | [0.664, 0.696] | 204/300 | 0.142 | 3.0 | 18.23 | 4.64 | 7.52 |
| `graph_imitation_rl` | 3000 | 2000 | 0.667 | [0.650, 0.683] | 200/300 | 0.187 | 3.0 | 26.34 | 4.69 | 7.58 |
| `graph_masked_rl` | 3000 | 1970 | 0.657 | [0.641, 0.674] | 197/300 | 0.159 | 5.0 | 23.57 | 4.57 | 7.00 |
| `random` | 3000 | 1810 | 0.603 | [0.586, 0.620] | 190/300 | 0.439 | 5.0 | 13.67 | 3.91 | 7.02 |
| `graph_temporal_rl` | 3000 | 1800 | 0.600 | [0.583, 0.617] | 180/300 | 0.219 | 3.0 | 25.05 | 4.45 | 6.99 |
| `flat_rl` | 3000 | 1740 | 0.580 | [0.563, 0.598] | 174/300 | 0.430 | 3.0 | 13.28 | 3.89 | 6.74 |
| `graph_rl` | 3000 | 1700 | 0.567 | [0.549, 0.584] | 170/300 | 0.493 | 3.0 | 12.43 | 3.97 | 6.83 |
| `scripted` | 3000 | 1590 | 0.530 | [0.512, 0.547] | 159/300 | 0.477 | 2.0 | 22.25 | 4.34 | 6.94 |
| `lap_matrix` | 3000 | 1530 | 0.510 | [0.492, 0.528] | 153/300 | 0.361 | 3.0 | 12.02 | 3.39 | 5.02 |
| `structured` | 3000 | 1530 | 0.510 | [0.492, 0.528] | 153/300 | 0.541 | 4.0 | 11.02 | 3.69 | 5.35 |

## Game-Wise Session Kill Rate

| Agent | match3 | maze | tile2048 |
| --- | ---: | ---: | ---: |
| `flat_rl` | 0.460 | 0.580 | 0.700 |
| `graph` | 0.570 | 0.770 | 0.700 |
| `graph_imitation_rl` | 0.600 | 0.700 | 0.700 |
| `graph_masked_rl` | 0.500 | 0.770 | 0.700 |
| `graph_rl` | 0.450 | 0.570 | 0.680 |
| `graph_temporal_rl` | 0.500 | 0.700 | 0.600 |
| `lap_matrix` | 0.500 | 0.500 | 0.530 |
| `random` | 0.550 | 0.560 | 0.700 |
| `scripted` | 0.440 | 0.550 | 0.600 |
| `structured` | 0.500 | 0.500 | 0.530 |

## Statistical Tests

- Kruskal-Wallis omnibus test over session kill outcomes: H=321.6793, approximate p=0.000000.

| Comparison | Mann-Whitney U | Raw p | BH-adjusted p | Reject at alpha | Cliff's delta |
| --- | ---: | ---: | ---: | --- | ---: |
| `graph_imitation_rl` vs `flat_rl` | 4890000.00 | 0.000000 | 0.000000 | yes | 0.087 |
| `graph_imitation_rl` vs `graph` | 4440000.00 | 0.371133 | 0.417525 | no | -0.013 |
| `graph_imitation_rl` vs `graph_masked_rl` | 4545000.00 | 0.502371 | 0.502371 | no | 0.010 |
| `graph_imitation_rl` vs `graph_rl` | 4950000.00 | 0.000000 | 0.000000 | yes | 0.100 |
| `graph_imitation_rl` vs `graph_temporal_rl` | 4800000.00 | 0.000008 | 0.000012 | yes | 0.067 |
| `graph_imitation_rl` vs `lap_matrix` | 5205000.00 | 0.000000 | 0.000000 | yes | 0.157 |
| `graph_imitation_rl` vs `random` | 4785000.00 | 0.000022 | 0.000028 | yes | 0.063 |
| `graph_imitation_rl` vs `scripted` | 5115000.00 | 0.000000 | 0.000000 | yes | 0.137 |
| `graph_imitation_rl` vs `structured` | 5205000.00 | 0.000000 | 0.000000 | yes | 0.157 |

## Power Analysis Approximation

| Baseline | Primary Rate | Baseline Rate | Approx. Sessions/Group for 80% Power |
| --- | ---: | ---: | ---: |
| `graph` | 0.667 | 0.680 | 19399 |
| `graph_masked_rl` | 0.667 | 0.657 | 35101 |
| `random` | 0.667 | 0.603 | 905 |
| `graph_temporal_rl` | 0.667 | 0.600 | 819 |
| `flat_rl` | 0.667 | 0.580 | 489 |
| `graph_rl` | 0.667 | 0.567 | 370 |
| `scripted` | 0.667 | 0.530 | 201 |
| `lap_matrix` | 0.667 | 0.510 | 154 |
| `structured` | 0.667 | 0.510 | 154 |

## Reviewer Notes

- Session kill rate is computed over all faulty sessions.
- Unique mutation score is computed over game-mutant pairs killed at least once.
- Equivalent-mutant status is read from the manifest. Values marked `not_assessed` must be manually assessed before final submission.
- For binary kill outcomes, McNemar/Wilcoxon or mixed-effects logistic models should be preferred in the final paper when paired designs are emphasized.
