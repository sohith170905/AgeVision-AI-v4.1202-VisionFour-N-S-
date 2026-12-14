$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root "venv/Scripts/python.exe"
if (-not (Test-Path $Python)) { $Python = Join-Path $Root ".venv/Scripts/python.exe" }
if (-not (Test-Path $Python)) { throw "Create the project virtual environment (Python 3.11) and install requirements.txt first." }

& $Python -c "import sys, importlib; assert sys.version_info[:2] == (3, 11), f'Expected Python 3.11 inside project venv, found {sys.version.split()[0]}'; [importlib.import_module(m) for m in ('streamlit', 'cv2', 'onnxruntime', 'streamlit_webrtc', 'PIL', 'sqlalchemy')]"
if ($LASTEXITCODE -ne 0) {
    throw "Virtual environment dependency preflight failed. Recreate or repair venv with: pip install -r requirements.txt"
}

& $Python (Join-Path $Root "run_streamlit.py") --server.address 127.0.0.1 --server.port 8501
