param([int]$Port = 8501)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$twssPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $twssPython)) {
    throw 'Create .venv and install requirements.txt first. See the Acquisition workspace section in README.md.'
}
& $twssPython -m streamlit run ui/acquisition_app.py --server.address 127.0.0.1 --server.port $Port --server.maxUploadSize 25 --browser.gatherUsageStats false
