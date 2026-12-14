# Pass all arguments, including quoted prompts, to the local offline client.
$exe = Join-Path $PSScriptRoot '.venv-win\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $exe)) {
    throw 'Run .\scripts\build_desktop.ps1 first.'
}
& $exe -X utf8 (Join-Path $PSScriptRoot 'scripts\local.py') @args
exit $LASTEXITCODE
