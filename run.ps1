<#
.SYNOPSIS
    One-shot runner for the personality_llm project.

.DESCRIPTION
    Runs the pipeline in a fixed order and stops at the first failure:
      1. unit tests
      2. dataset-model scale calibration (offline, from cache)
      3. LLM calibration
      4. three-method comparison (offline, no API calls)
      5. plots
      6. web server

    Calibration and comparison read the saved scores cache, so no API quota is
    spent when rebuilding the reports.

.PARAMETER Test
    Run the unit tests only.

.PARAMETER Report
    Rebuild calibration files, the comparison report and the plots only.

.PARAMETER Server
    Start the web server only.

.PARAMETER All
    Tests, reports and server (default).

.PARAMETER Port
    Port for the web server. Defaults to 8000.

.EXAMPLE
    .\run.ps1

.EXAMPLE
    .\run.ps1 -Report

.EXAMPLE
    .\run.ps1 -Server -Port 8080
#>

[CmdletBinding(DefaultParameterSetName = 'All')]
param(
    [Parameter(ParameterSetName = 'All')]
    [switch]$All,

    [Parameter(ParameterSetName = 'Test')]
    [switch]$Test,

    [Parameter(ParameterSetName = 'Report')]
    [switch]$Report,

    [Parameter(ParameterSetName = 'Server')]
    [switch]$Server,

    [int]$Port = 8000
)

# 'Stop' turns any stderr line from python (progress bars, warnings, the
# intentional "Unhandled request error" test message) into a terminating
# NativeCommandError in Windows PowerShell 5.1, so failures are detected
# through $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$Root = $PSScriptRoot
$Python = Join-Path $Root 'venv/Scripts/python.exe'

if (-not (Test-Path -LiteralPath $Python)) {
    Write-Error "Python virtual environment not found at '$Python'. Create it with: python -m venv venv; .\venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

Push-Location $Root
try {
    function Invoke-Python {
        param([string[]]$Arguments)
        Write-Host "`n>> python $($Arguments -join ' ')" -ForegroundColor Cyan
        # Windows PowerShell 5.1 promotes every stderr line of a native command
        # to a NativeCommandError, which hides the real exit code. Starting the
        # child process without redirection keeps its output live in this console
        # and still reports the true exit code.
        $info = New-Object System.Diagnostics.ProcessStartInfo
        $info.FileName = $Python
        $info.Arguments = (@('-X', 'utf8') + $Arguments | ForEach-Object {
            if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
        }) -join ' '
        $info.WorkingDirectory = $Root
        $info.UseShellExecute = $false
        $info.RedirectStandardOutput = $false
        $info.RedirectStandardError = $false
        $info.EnvironmentVariables['PYTHONUTF8'] = '1'
        $info.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
        $process = New-Object System.Diagnostics.Process
        $process.StartInfo = $info
        try {
            $null = $process.Start()
            $process.WaitForExit()
            if ($process.ExitCode -ne 0) {
                throw "Command failed with exit code $($process.ExitCode)."
            }
        }
        finally {
            $process.Dispose()
        }
    }

    function Invoke-Tests {
        Invoke-Python -Arguments @('-m', 'unittest', 'discover', '-s', 'tests')
        Write-Host 'Tests passed.' -ForegroundColor Green
    }

    function Invoke-Reports {
        Invoke-Python -Arguments @('-m', 'personality_llm.training.dataset_calibration', '--offline')
        Invoke-Python -Arguments @('-m', 'personality_llm.training.llm_calibration')
        Invoke-Python -Arguments @('-m', 'personality_llm.evaluation.compare_methods', '--offline', '--repeats', '3')
        Invoke-Python -Arguments @('-m', 'personality_llm.evaluation.plots')
        Write-Host 'Reports rebuilt in models/comparison/.' -ForegroundColor Green
    }

    function Invoke-Server {
        Write-Host "`nStarting server on http://127.0.0.1:$Port/ (Ctrl+C to stop)" -ForegroundColor Green
        & $Python -X utf8 -m personality_llm.web.server --port $Port
        if ($LASTEXITCODE -ne 0) {
            throw "Server exited with code $LASTEXITCODE."
        }
    }

    if ($Test) {
        Invoke-Tests
    }
    elseif ($Report) {
        Invoke-Reports
    }
    elseif ($Server) {
        Invoke-Server
    }
    else {
        Invoke-Tests
        Invoke-Reports
        Invoke-Server
    }
}
catch {
    Write-Host "`nFAILED: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
finally {
    Pop-Location
}
