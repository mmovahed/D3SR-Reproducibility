param(
    [ValidateSet('All', 'ScaleCase2', 'AfterScaleCase2', 'ScaleCase5', 'AfterScaleCase5')]
    [string]$StartAt = 'All',
    [string[]]$ScalabilitySeeds = @('2026', '2027', '2028')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Run this script from the D3SR directory.
$MasterLogPath = Join-Path (Get-Location) 'experiment_master_log.csv'

function Set-CommonEnvironment {
    $env:FP_EPOCHS = '1000'
    $env:FP_RL_EPISODES = '2000'
    $env:FP_MAX_STEPS = '30'
    $env:NOVELTY_BETA = '0.9'
    $env:SOLVER_CACHE_MAX = '50000'
    $env:NUM_ISLANDS = '2'
    $env:MIGRATE_EVERY = '20000'
    $env:MIGRATE_PULL_EVERY = '20000'
}

function Clear-AblationFlags {
    Remove-Item Env:\DISABLE_CACHE -ErrorAction SilentlyContinue
    Remove-Item Env:\DISABLE_NOVELTY -ErrorAction SilentlyContinue
    Remove-Item Env:\DISABLE_MIGRATION -ErrorAction SilentlyContinue
    Remove-Item Env:\DISABLE_HASH_ROUTING -ErrorAction SilentlyContinue
}

function Get-ActiveFlags {
    $flags = New-Object System.Collections.Generic.List[string]
    foreach ($name in @('DISABLE_CACHE', 'DISABLE_NOVELTY', 'DISABLE_MIGRATION', 'DISABLE_HASH_ROUTING')) {
        $value = [Environment]::GetEnvironmentVariable($name, 'Process')
        if (-not [string]::IsNullOrWhiteSpace($value)) {
            $flags.Add("$name=$value")
        }
    }
    if ($env:MIGRATE_EVERY -ne '20000') {
        $flags.Add("MIGRATE_EVERY=$env:MIGRATE_EVERY")
    }
    if ($env:MIGRATE_PULL_EVERY -ne '20000') {
        $flags.Add("MIGRATE_PULL_EVERY=$env:MIGRATE_PULL_EVERY")
    }
    if ($flags.Count -eq 0) {
        return 'none'
    }
    return ($flags -join ';')
}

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

function Append-MasterLog {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$Cases,
        [Parameter(Mandatory = $true)][string]$Processes,
        [Parameter(Mandatory = $true)][string]$Seed,
        [Parameter(Mandatory = $true)][string]$Status,
        [Parameter(Mandatory = $true)][string[]]$ProducedRunDirectories,
        [Parameter(Mandatory = $true)][string]$ActiveFlags,
        [Parameter(Mandatory = $true)][double]$ElapsedSeconds
    )

    [pscustomobject]@{
        timestamp = (Get-Date).ToString('o')
        label = $Label
        cases = $Cases
        processes = $Processes
        seed = $Seed
        status = $Status
        produced_run_directories = ($ProducedRunDirectories -join ';')
        active_flags = $ActiveFlags
        elapsed_time_seconds = [math]::Round($ElapsedSeconds, 3)
    } | Export-Csv -Path $MasterLogPath -NoTypeInformation -Append
}

function Invoke-ValidationWithRetry {
    param(
        [Parameter(Mandatory = $true)][string]$RunDirectory,
        [int]$MaxAttempts = 3,
        [int]$DelaySeconds = 10
    )

    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        Write-Host "Validating attempt $attempt/$MaxAttempts`: $RunDirectory"
        & py validate_run.py $RunDirectory
        $validationExitCode = $LASTEXITCODE
        if ($validationExitCode -eq 0) {
            return
        }
        if ($attempt -lt $MaxAttempts) {
            Write-Host "Validation failed with exit code $validationExitCode. Retrying in $DelaySeconds seconds..."
            Start-Sleep -Seconds $DelaySeconds
        }
    }

    throw "Validation failed for '$RunDirectory' after $MaxAttempts attempts."
}

function Run-Experiment {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Cases,
        [Parameter(Mandatory = $true)][string]$Processes,
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$Seed
    )

    $activeFlags = Get-ActiveFlags
    Write-Host ''
    Write-Host '============================================================'
    Write-Host "Experiment : $Name"
    Write-Host "Cases      : $Cases"
    Write-Host "Processes  : $Processes"
    Write-Host "Label      : $Label"
    Write-Host "Seed       : $Seed"
    Write-Host "Flags      : $activeFlags"
    Write-Host '============================================================'

    $before = @(Get-RunDirectoriesForLabel -Label $Label)
    $beforeSet = @{}
    foreach ($dir in $before) {
        $beforeSet[$dir] = $true
    }

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & py Scheduler.py --cases $Cases --processes $Processes --label $Label --seed $Seed
    $exitCode = $LASTEXITCODE
    $sw.Stop()

    $after = @(Get-RunDirectoriesForLabel -Label $Label)
    $produced = @($after | Where-Object { -not $beforeSet.ContainsKey($_) } | Sort-Object)

    if ($exitCode -ne 0) {
        Append-MasterLog -Label $Label -Cases $Cases -Processes $Processes -Seed $Seed `
            -Status "scheduler_failed_exit_$exitCode" -ProducedRunDirectories $produced `
            -ActiveFlags $activeFlags -ElapsedSeconds $sw.Elapsed.TotalSeconds
        throw "Experiment '$Name' failed in Scheduler.py with exit code $exitCode."
    }

    if ($produced.Count -eq 0) {
        Append-MasterLog -Label $Label -Cases $Cases -Processes $Processes -Seed $Seed `
            -Status 'no_run_directories_found' -ProducedRunDirectories $produced `
            -ActiveFlags $activeFlags -ElapsedSeconds $sw.Elapsed.TotalSeconds
        throw "Experiment '$Name' completed but produced no new run directories under Fokker_Plank\Case*\$Label\."
    }

    foreach ($runDir in $produced) {
        try {
            Invoke-ValidationWithRetry -RunDirectory $runDir
        }
        catch {
            Append-MasterLog -Label $Label -Cases $Cases -Processes $Processes -Seed $Seed `
                -Status 'validation_failed' -ProducedRunDirectories $produced `
                -ActiveFlags $activeFlags -ElapsedSeconds $sw.Elapsed.TotalSeconds
            throw
        }
    }

    Append-MasterLog -Label $Label -Cases $Cases -Processes $Processes -Seed $Seed `
        -Status 'success' -ProducedRunDirectories $produced `
        -ActiveFlags $activeFlags -ElapsedSeconds $sw.Elapsed.TotalSeconds
}

Set-CommonEnvironment
Clear-AblationFlags

$PaperSeeds = @('2026', '2027', '2028')

if ($StartAt -eq 'All') {
    Run-Experiment -Name 'A. Accuracy on all cases' -Cases 'all' -Processes '5' -Label 'PaperAccuracy' -Seed '2026'

    foreach ($seed in $PaperSeeds) {
        Run-Experiment -Name "B. Seed robustness selected cases seed $seed" -Cases '1,2,5,6' -Processes '5' -Label 'PaperSeeds' -Seed $seed
    }
}

if ($StartAt -in @('All', 'ScaleCase2')) {
    foreach ($seed in $ScalabilitySeeds) {
        Run-Experiment -Name "C. Scalability Case2 full seed $seed" -Cases '2' -Processes '1,3,5,8,12' -Label 'PaperScale_Case3' -Seed $seed
    }
}
if ($StartAt -in @('All', 'ScaleCase2', 'AfterScaleCase2', 'ScaleCase5')) {
    foreach ($seed in $ScalabilitySeeds) {
        Run-Experiment -Name "C. Scalability Case5 limited seed $seed" -Cases '5' -Processes '3,5,8' -Label 'PaperScale_Case6' -Seed $seed
    }
}

Run-Experiment -Name 'D. Cache ablation ON' -Cases '2,4' -Processes '5' -Label 'PaperCacheOn' -Seed '2026'
$env:DISABLE_CACHE = '1'
Run-Experiment -Name 'D. Cache ablation OFF' -Cases '2,4' -Processes '5' -Label 'PaperCacheOff' -Seed '2026'
Remove-Item Env:\DISABLE_CACHE -ErrorAction SilentlyContinue

Run-Experiment -Name 'E. Novelty ablation ON' -Cases '2,4' -Processes '5' -Label 'PaperNoveltyOn' -Seed '2026'
$env:DISABLE_NOVELTY = '1'
Run-Experiment -Name 'E. Novelty ablation OFF' -Cases '2,4' -Processes '5' -Label 'PaperNoveltyOff' -Seed '2026'
Remove-Item Env:\DISABLE_NOVELTY -ErrorAction SilentlyContinue

Run-Experiment -Name 'F. Hash routing ablation ON' -Cases '2,4' -Processes '5' -Label 'PaperHashRoutingOn' -Seed '2026'
$env:DISABLE_HASH_ROUTING = '1'
Run-Experiment -Name 'F. Hash routing ablation OFF' -Cases '2,4' -Processes '5' -Label 'PaperHashRoutingOff' -Seed '2026'
Remove-Item Env:\DISABLE_HASH_ROUTING -ErrorAction SilentlyContinue

Clear-AblationFlags
Set-CommonEnvironment

Write-Host ''
Write-Host "Master log: $MasterLogPath"
Write-Host 'All paper experiments completed successfully.'
