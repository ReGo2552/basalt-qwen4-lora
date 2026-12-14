param([string]$Destination = (Join-Path $PSScriptRoot 'basalt'))
$ErrorActionPreference = 'Stop'
function Invoke-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "Git exited with code $LASTEXITCODE" }
}
if (Test-Path -LiteralPath $Destination) { throw "Destination already exists: $Destination" }
$Patch = Join-Path $PSScriptRoot 'patches/qwen4-runtime-lora.patch'
Invoke-Git init $Destination
Invoke-Git -C $Destination remote add origin https://github.com/jesdga95/basalt.git
Invoke-Git -C $Destination fetch --no-tags --depth=1 origin 7e8de8d2789489b3d27710851edc809abe1d0547
Invoke-Git -C $Destination switch -c qwen4-runtime-lora FETCH_HEAD
Invoke-Git -C $Destination apply --index $Patch
Write-Output "Patched Basalt checkout: $Destination"
