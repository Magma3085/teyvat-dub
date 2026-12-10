$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "Building Windows release binary (Rust)..."
cargo build --release

$Bin = Join-Path $Root "target\release\teyvat-dub.exe"
$DistDir = Join-Path $Root "dist"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

$OutExe = Join-Path $DistDir "提瓦特伴音.exe"
Copy-Item -Force $Bin $OutExe

Write-Host "Built: $OutExe"
