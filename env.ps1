# Put the project's portable toolchain on PATH for this PowerShell session: . .\env.ps1
$T = Join-Path $PSScriptRoot 'tools'
$env:PATH = "$T\python;$T\python\Scripts;$T\oss-cad-suite\bin;$T\oss-cad-suite\lib;$env:PATH"
# Keep every cache next to the project (A: HDD on the build PC), never on the OS SSD
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot 'build\cache\pip'
$env:HF_HOME = Join-Path $PSScriptRoot 'models\hf'
$env:TORCH_HOME = Join-Path $PSScriptRoot 'build\cache\torch'
