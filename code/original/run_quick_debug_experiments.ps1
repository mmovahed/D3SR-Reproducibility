Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Run this script from the D3SR directory.
$Label = 'QuickDebug'
$Seed = '777'

$env:FP_EPOCHS = '1'
$env:FP_RL_EPISODES = '2'
$env:FP_MAX_STEPS = '2'
$env:MIGRATE_EVERY = '1'
$env:MIGRATE_PULL_EVERY = '1'

function Get-RunDirectoriesForLabel {
    param(
        [Parameter(Mandatory = $true)][string]$Label
    )

    $labelDirs = Get-ChildItem -Path (Join-Path 'Fokker_Plank' 'Case*') -Directory -ErrorAction SilentlyContinue |
        ForEach-Object { Join-Path $_.FullName $Label } |
        Where-Object { Test-Path -LiteralPath $_ }

    foreach ($labelDir in $labelDirs) {
        Get-ChildItem -LiteralPath $labelDir -Directory -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty FullName
    }
}

$before = @(Get-RunDirectoriesForLabel -Label $Label)
$beforeSet = @{}
foreach ($dir in $before) {
    $beforeSet[$dir] = $true
}

Write-Host 'Running quick debug experiment...'
& py Scheduler.py --cases 1 --processes 5 --label $Label --seed $Seed
if ($LASTEXITCODE -ne 0) {
    throw "Quick debug Scheduler.py run failed with exit code $LASTEXITCODE."
}

$after = @(Get-RunDirectoriesForLabel -Label $Label)
$produced = @($after | Where-Object { -not $beforeSet.ContainsKey($_) } | Sort-Object)
if ($produced.Count -eq 0) {
    throw "Quick debug run completed but produced no new run directories under Fokker_Plank\Case*\$Label\."
}

foreach ($runDir in $produced) {
    Write-Host "Validating: $runDir"
    & py validate_run.py $runDir
    if ($LASTEXITCODE -ne 0) {
        throw "Validation failed for '$runDir' with exit code $LASTEXITCODE."
    }
}

Write-Host 'Quick debug experiment completed successfully.'
