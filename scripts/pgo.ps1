# Profile-guided build of celv2enc (MSVC, T35): /GL + /LTCG, an instrumented link, short training encodes, then the
# optimized link from their profile. The .pgd and .pgc files stay in the build folder (not in git).
# Usage: scripts\pgo.ps1 [-B <build folder>] [-Src <folder with g_md.y4m and g_yo.y4m>] [-Frames 9]
# Training stays short on purpose: never the 33-frame measurement encodes.
param([string]$B = "$PSScriptRoot\..\build_pgo", [string]$Src = "$HOME\celv2-bench\sources", [int]$Frames = 9)
# No $ErrorActionPreference = 'Stop': under a caller's 2>&1 (r9/r10 build.ps1), Windows PowerShell 5.1 turns the
# training encode's first stderr line into a terminating error (11-29 04:08). Native exit codes are checked below.
. $PSScriptRoot\env.ps1 | Out-Null
$S = (Resolve-Path "$PSScriptRoot\..").Path
function Invoke-Stage($stage, $target) {
  cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCELV2_LTO=ON "-DCELV2_PGO=$stage"
  if ($LASTEXITCODE) { throw "configure ($stage) failed" }
  celv2-deps $B
  if ($target) { cmake --build $B --target $target } else { cmake --build $B }
  if ($LASTEXITCODE) { throw "build ($stage) failed" }
}
Invoke-Stage gen celv2enc
Remove-Item "$B\*.pgc" -ErrorAction SilentlyContinue
# One anime source (--tune animation) and one live source, the measurement's options otherwise (q130, --refs 7).
foreach ($t in @(@('g_md.y4m', '--tune', 'animation'), @('g_yo.y4m'))) {
  & "$B\celv2enc.exe" -i "$Src\$($t[0])" -o "$B\pgo_train.ivf" --frames $Frames --qindex 130 --refs 7 --workers auto @($t | Select-Object -Skip 1)
  if ($LASTEXITCODE) { throw "training encode $($t[0]) failed ($LASTEXITCODE)" }
}
Remove-Item "$B\pgo_train.ivf"
if (-not (Get-ChildItem "$B\celv2enc*.pgc")) { throw "no .pgc written in $B" }
Invoke-Stage use $null
