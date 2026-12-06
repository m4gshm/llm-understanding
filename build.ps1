# Builds inferzero from the submodule, after updating it to its remote tip.
# Usage: .\build.ps1
#        .\build.ps1 bench\bw_bench.cpp   -> the standard targets plus these extra sources
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Extra)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# (--remote: follow the submodule's branch remote head; plain update would only restore the pinned commit)
git -C $root submodule update --init --remote --recursive
if ($LASTEXITCODE -ne 0) { throw "git submodule update failed" }

$sources = @('zero\serverz.cpp', 'zero\runz.cpp', 'tools\clinfo.cpp', 'zero\transcribez.cpp', 'tools\zero_recorder.cpp')
if ($Extra) { $sources += $Extra }  # (@() + $null adds an empty source: it built the repo folder itself)
& (Join-Path $root 'inferzero\build.ps1') @sources
exit $LASTEXITCODE
