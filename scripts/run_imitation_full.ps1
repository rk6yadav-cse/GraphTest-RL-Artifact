param(
    [string]$Python = "python",
    [string]$ResultsDir = "results",
    [int]$Episodes = 300,
    [int]$MaxActions = 50,
    [int]$Repetitions = 10,
    [int]$TimeoutSeconds = 120,
    [int]$ImitationEpisodes = 30,
    [double]$ImitationWeight = 6.0,
    [switch]$SkipMutantGeneration
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $root

New-Item -ItemType Directory -Path $ResultsDir -Force | Out-Null
$resolvedResults = (Resolve-Path -LiteralPath $ResultsDir).Path
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logPath = Join-Path $resolvedResults "run_imitation_full_$stamp.log"

function Invoke-Step {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    "[$(Get-Date -Format s)] START $Name" | Tee-Object -FilePath $logPath -Append
    & $Python @Arguments 2>&1 | Tee-Object -FilePath $logPath -Append
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed: $Name with exit code $LASTEXITCODE"
    }
    "[$(Get-Date -Format s)] END $Name" | Tee-Object -FilePath $logPath -Append
}

Invoke-Step "compile" @("-m", "compileall", "src", "scripts")

if (-not $SkipMutantGeneration) {
    Invoke-Step "generate-mutants" @("-m", "graphtest.generate_mutants", "--per-game", "100", "--clean")
}

$env:GRAPHTEST_QTABLES = Join-Path $resolvedResults "rl_qtables.json"

try {
    Invoke-Step "train-rl" @(
        "-m", "graphtest.train_rl",
        "--agents", "flat_rl", "graph_rl", "graph_masked_rl", "graph_temporal_rl", "graph_imitation_rl",
        "--episodes", "$Episodes",
        "--max-actions", "$MaxActions",
        "--imitation-episodes", "$ImitationEpisodes",
        "--imitation-weight", "$ImitationWeight",
        "--results-dir", $resolvedResults,
        "--output", (Join-Path $resolvedResults "rl_qtables.json"),
        "--label", "rl_training_final_full"
    )

    Invoke-Step "run-evaluation" @(
        "-m", "graphtest.runner",
        "--corpus", "generated",
        "--agents", "random", "scripted", "structured", "lap_matrix", "graph", "flat_rl", "graph_rl", "graph_masked_rl", "graph_temporal_rl", "graph_imitation_rl",
        "--repetitions", "$Repetitions",
        "--max-actions", "$MaxActions",
        "--timeout-seconds", "$TimeoutSeconds",
        "--results-dir", $resolvedResults,
        "--label", "reviewer_final_full"
    )

    Invoke-Step "reviewer-analysis" @(
        "-m", "graphtest.reviewer_analysis",
        (Join-Path $resolvedResults "latest_sessions.csv"),
        "--manifest", "mutants\manifest.csv",
        "--output", (Join-Path $resolvedResults "reviewer_grade_analysis_graph_imitation_rl.md"),
        "--primary-agent", "graph_imitation_rl"
    )

    Invoke-Step "verify-results" @(
        "scripts\verify_imitation_results.py",
        "--results-dir", $resolvedResults,
        "--manifest", "mutants\manifest.csv",
        "--expected-agents", "10",
        "--expected-mutants", "300",
        "--expected-repetitions", "$Repetitions"
    )
}
finally {
    Remove-Item Env:\GRAPHTEST_QTABLES -ErrorAction SilentlyContinue
}

Write-Host "Completed. Log: $logPath"
