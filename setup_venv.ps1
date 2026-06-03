param(
    [string]$PythonLauncher = "py",
    [string]$PythonVersion = "3.12",
    [string]$TorchVersion = "2.4.1",
    [string]$TorchvisionVersion = "0.19.1",
    [ValidateSet("cpu", "cu118", "cu121", "cu124")]
    [string]$TorchVariant = "cpu",
    [switch]$CompileSnic,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$TorchIndexUrl = switch ($TorchVariant) {
    "cu118" { "https://download.pytorch.org/whl/cu118" }
    "cu121" { "https://download.pytorch.org/whl/cu121" }
    "cu124" { "https://download.pytorch.org/whl/cu124" }
    default { "https://download.pytorch.org/whl/cpu" }
}

function Assert-LastExitCode {
    param([string]$Step)

    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

function Test-Launcher {
    param(
        [string]$Launcher,
        [string]$Version
    )

    if ($Launcher -eq "py") {
        & $Launcher "-$Version" --version | Out-Null
    } else {
        & $Launcher --version | Out-Null
    }
    Assert-LastExitCode "Python launcher check"
}

function New-Venv {
    param(
        [string]$Launcher,
        [string]$Version,
        [string]$TargetDir
    )

    if ($Launcher -eq "py") {
        & $Launcher "-$Version" -m venv $TargetDir
    } else {
        & $Launcher -m venv $TargetDir
    }
    Assert-LastExitCode "Virtual environment creation"
}

function Assert-VenvHasPip {
    param([string]$PythonExe)

    & $PythonExe -m pip --version | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "The selected interpreter created a virtual environment without pip. Use a standard CPython install instead of an embedded runtime."
    }
}

Write-Host "Checking Python launcher..."
Test-Launcher -Launcher $PythonLauncher -Version $PythonVersion

if ((Test-Path $VenvDir) -and $Force) {
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment in $VenvDir"
    New-Venv -Launcher $PythonLauncher -Version $PythonVersion -TargetDir $VenvDir
} else {
    Write-Host "Reusing existing virtual environment in $VenvDir"
}

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment creation did not produce $VenvPython"
}

Write-Host "Validating pip inside the virtual environment"
Assert-VenvHasPip -PythonExe $VenvPython

Write-Host "Upgrading packaging tools"
& $VenvPython -m pip install --upgrade pip setuptools wheel
Assert-LastExitCode "Packaging tool upgrade"

Write-Host "Installing PyTorch $TorchVersion / torchvision $TorchvisionVersion ($TorchVariant)"
& $VenvPython -m pip install "torch==$TorchVersion" "torchvision==$TorchvisionVersion" --index-url $TorchIndexUrl
Assert-LastExitCode "PyTorch installation"

Write-Host "Installing project requirements"
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")
Assert-LastExitCode "Project dependency installation"

if ($CompileSnic) {
    Write-Host "Compiling SNIC extension"
    Push-Location (Join-Path $RepoRoot "SNIC-master\SNIC-master\snic_python_interface")
    try {
        & $VenvPython "compile_snic_lib.py"
        Assert-LastExitCode "SNIC compilation"
    }
    finally {
        Pop-Location
    }
}

Write-Host "Environment ready. Activate it with: .\.venv\Scripts\Activate.ps1"


