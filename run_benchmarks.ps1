$ErrorActionPreference = "Continue"
param(
    [int]$GamesPerSide = 1
)

$ErrorActionPreference = "Stop"

if ($GamesPerSide -lt 1) {
    throw "GamesPerSide must be at least 1."
}

# Run from the directory containing this script (the Hex project root).
Set-Location $PSScriptRoot

if (-not (Test-Path "Hex.py")) {
    throw "Hex.py not found. Save this script in the root of your Hex project."
}

$ourAgent = "agents.Group004.agent HexZeroAgent"
$opponents = @(
    @{ Name = "NaiveAgent";          Spec = "agents.DefaultAgents.NaiveAgent NaiveAgent";             File = "agents/DefaultAgents/NaiveAgent.py" },
    @{ Name = "PathAgent";           Spec = "agents.DefaultAgents.PathAgent PathAgent";                     File = "agents/DefaultAgents/PathAgent.py" },
    @{ Name = "StrongPathAgent";     Spec = "agents.DefaultAgents.StrongPathAgent StrongPathAgent";         File = "agents/DefaultAgents/StrongPathAgent.py" },
    @{ Name = "TacticalHexAgent";    Spec = "agents.DefaultAgents.TacticalHexAgent TacticalHexAgent";       File = "agents/DefaultAgents/TacticalHexAgent.py" },
    @{ Name = "HexMCTSAgent";        Spec = "agents.DefaultAgents.HexMCTSAgent HexMCTSAgent";               File = "agents/DefaultAgents/HexMCTSAgent.py" }
)

$logDir = Join-Path $PSScriptRoot "benchmark_logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

$gamesRun = 0
$gamesFailed = 0
$gamesSkipped = 0

foreach ($opponent in $opponents) {
    if (-not (Test-Path $opponent.File)) {
        Write-Warning "Skipping $($opponent.Name): missing $($opponent.File)"
        $gamesSkipped += 2 * $GamesPerSide
        continue
    }

    foreach ($side in @("Red", "Blue")) {
        for ($gameNumber = 1; $gameNumber -le $GamesPerSide; $gameNumber++) {
            if ($side -eq "Red") {
                $p1 = $ourAgent
                $p2 = $opponent.Spec
            } else {
                $p1 = $opponent.Spec
                $p2 = $ourAgent
            }

            $timestamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
            $log = Join-Path $logDir "$($opponent.Name)_AlphaZero-$side`_Game$gameNumber`_$timestamp.log"
            Write-Host "`n===== $($opponent.Name) | AlphaZero $side | Game $gameNumber/$GamesPerSide =====" -ForegroundColor Cyan

            # Capture the complete game output, while also showing it in the terminal.
            $logDir = Join-Path $PSScriptRoot "benchmark_logs"
            New-Item -ItemType Directory -Path $logDir -Force | Out-Null

            $logFile = Join-Path $logDir "$opponentName-$side-game$i.log"
            & cmd.exe /c "python Hex.py -p1 `"$p1`" -p2 `"$p2`" 2>&1" | Tee-Object -FilePath $logFile
            $exitCode = $LASTEXITCODE
            $gamesRun++

            if ($exitCode -ne 0) {
                $gamesFailed++
                Write-Warning "Game exited with code $exitCode. See $log"
            }
        }
    }
}

Write-Host "`n===== BENCHMARK COMPLETE =====" -ForegroundColor Green
Write-Host "Games run: $gamesRun | Failed exits: $gamesFailed | Skipped: $gamesSkipped"
Write-Host "Game logs: $logDir"
Write-Host "Agent performance CSV (if saved by agent.py): $(Join-Path $PSScriptRoot 'agents/Group004/performance_stats.csv')"
