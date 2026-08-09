# GraphTest-RL

GraphTest-RL is a local browser-game testing framework for controlled experiments on graph-guided and reinforcement-learning-based test agents.

**GraphTest-RL**: reinforcement learning over object-relation browser-game state graphs, evaluated against flat-state RL, graph-constrained RL ablations, random/scripted baselines, structured-state testing, a literature-style Match-3 matrix baseline and a hand-engineered graph-guided reference agent.

## Final Result

The canonical completed experiment is in `results/`.

- Training: 4,500 rows, covering 5 RL agents, 3 games and 300 episodes per agent-game pair.
- Evaluation: 30,300 sessions, covering 3 games, 300 generated mutants, 10 agents and 10 repetitions.
- False-positive sessions on original games: 0.
- Primary learned agent: `graph_imitation_rl`.
- Expert non-learning reference: `graph`.

Final ranking by session kill rate:

| Agent | Session Kill Rate | Unique Mutants Killed |
| --- | ---: | ---: |
| `graph` | 0.680 | 204/300 |
| `graph_imitation_rl` | 0.667 | 200/300 |
| `graph_masked_rl` | 0.657 | 197/300 |
| `random` | 0.603 | 190/300 |
| `graph_temporal_rl` | 0.600 | 180/300 |
| `flat_rl` | 0.580 | 174/300 |
| `graph_rl` | 0.567 | 170/300 |
| `scripted` | 0.530 | 159/300 |
| `lap_matrix` | 0.510 | 153/300 |
| `structured` | 0.510 | 153/300 |

`graph_imitation_rl` is the strongest learned agent and closes most of the gap to the hand-engineered graph reference. It significantly outperforms `flat_rl`, `graph_rl`, `graph_temporal_rl`, random, scripted, lap-matrix and structured baselines. It is not significantly different from `graph` or `graph_masked_rl`, so do not claim it is the best method overall.

## What Is Included

- Three local browser games: Maze, 2048 and Match-3.
- A gray-box browser state API: `window.__gameTestApi.getState()`.
- Deterministic runtime, state-invariant and transition oracles.
- Generated 300-mutant reviewer-scale corpus, 100 mutants per game.
- Local no-API-cost RL agents:
  - `flat_rl`
  - `graph_rl`
  - `graph_masked_rl`
  - `graph_temporal_rl`
  - `graph_imitation_rl`
- Non-learning baselines/reference agents:
  - `random`
  - `scripted`
  - `structured`
  - `lap_matrix`
  - `graph`
- Reviewer-grade analysis script with confidence intervals, non-parametric tests, effect sizes, multiple-testing correction and power approximations.

## Reproduce Final Full Run

Use PowerShell from the repository root:

```powershell
.\.venv\Scripts\python.exe -m compileall src scripts

.\.venv\Scripts\python.exe -m graphtest.generate_mutants --per-game 100 --clean

$env:GRAPHTEST_QTABLES = (Resolve-Path results\rl_qtables.json).Path

.\.venv\Scripts\python.exe -m graphtest.train_rl --agents flat_rl graph_rl graph_masked_rl graph_temporal_rl graph_imitation_rl --episodes 300 --max-actions 50 --imitation-episodes 30 --imitation-weight 6.0 --results-dir results --output results\rl_qtables.json --label rl_training_final_full

.\.venv\Scripts\python.exe -m graphtest.runner --corpus generated --agents random scripted structured lap_matrix graph flat_rl graph_rl graph_masked_rl graph_temporal_rl graph_imitation_rl --repetitions 10 --max-actions 50 --timeout-seconds 120 --results-dir results --label reviewer_final_full

.\.venv\Scripts\python.exe -m graphtest.reviewer_analysis results\latest_sessions.csv --manifest mutants\manifest.csv --output results\reviewer_grade_analysis_graph_imitation_rl.md --primary-agent graph_imitation_rl

.\.venv\Scripts\python.exe scripts\verify_imitation_results.py --results-dir results --manifest mutants\manifest.csv --expected-agents 10 --expected-mutants 300 --expected-repetitions 10

Remove-Item Env:\GRAPHTEST_QTABLES
```

## Quick Smoke Run

```powershell
.\.venv\Scripts\python.exe -m compileall src scripts

$env:GRAPHTEST_QTABLES = (Join-Path (Resolve-Path .).Path 'results_smoke\rl_qtables.json')

.\.venv\Scripts\python.exe -m graphtest.train_rl --agents graph_imitation_rl --episodes 3 --max-actions 10 --imitation-episodes 2 --results-dir results_smoke --output results_smoke\rl_qtables.json --label smoke_training

.\.venv\Scripts\python.exe -m graphtest.runner --corpus generated --games match3 --agents graph_imitation_rl --mutants match3_m006_runtime_exception_trigger_generalization --repetitions 2 --max-actions 20 --timeout-seconds 60 --results-dir results_smoke --label smoke_eval

Remove-Item Env:\GRAPHTEST_QTABLES
```

## Seeds and Determinism

- Mutant generation is deterministic and uses recipe order rather than random sampling.
- RL training base seed: `2026`; episode seeds are `2026` through `2325`.
- Evaluation repetition seeds: `1000` through `1009`.
- Training uses only original, non-mutant games.
- Evaluation uses generated mutants plus original games for false-positive checks.

## Artifact Files

- `results/latest_sessions.csv`: canonical final evaluation table.
- `results/latest_sessions.json`: JSON copy of the final evaluation.
- `results/latest_rl_training_summary.csv`: canonical final RL training summary.
- `results/rl_qtables.json`: learned Q-tables and training metadata.
- `results/reviewer_grade_analysis_graph_imitation_rl.md`: final analysis report.
- `mutants/manifest.csv`: generated mutant metadata.
- `mutants/generated/`: physical mutant HTML files.
- `mutants/patches/`: patch files for generated mutants.
- `docs/gameTestApi.md`: browser test API schema.
- `config/experiment.yaml`: final experiment configuration.
"# GraphTest-RL-Artifact" 
"# GraphTest-RL-Artifact" 
"# GraphTest-RL-Artifact" 
