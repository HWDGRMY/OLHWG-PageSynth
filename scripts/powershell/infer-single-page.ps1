param(
  [Parameter(Mandatory = $true)][string]$Wptt,
  [Parameter(Mandatory = $true)][int]$AuthorId,
  [string]$OutDir = "outputs/single_page",
  [string]$PrefixLen = "0",
  [int]$MaxLines = 0
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "scripts\inference\infer_writer_pages.py"

& $py -B $script `
  --author_ids $AuthorId `
  --page $Wptt `
  --prefix_len $PrefixLen `
  --max_lines $MaxLines `
  --output_dir $OutDir
