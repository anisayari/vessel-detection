$ErrorActionPreference = "Stop"
$entryPoint = Join-Path $PSScriptRoot "run_local.py"
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 $entryPoint @args
} else {
    python $entryPoint @args
}
exit $LASTEXITCODE
