param(
  [Parameter(Mandatory = $true)][int]$WriterIndex,
  [Parameter(Mandatory = $true)][int]$Line,
  [string]$OutDir = "outputs/line_official",
  [string]$PrefixLen = "0"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "scripts\inference\infer_line_official.py"

& $py -B $script `
  --writer_index $WriterIndex `
  --line $Line `
  --prefix_len $PrefixLen `
  --output_dir $OutDir
