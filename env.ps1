# Put the project's portable toolchain on PATH for this PowerShell session: . .\env.ps1
$T = Join-Path $PSScriptRoot 'tools'
$env:PATH = "$T\python;$T\python\Scripts;$T\oss-cad-suite\bin;$T\oss-cad-suite\lib;$env:PATH"
