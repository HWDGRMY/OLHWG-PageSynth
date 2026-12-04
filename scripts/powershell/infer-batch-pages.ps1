param(
  [string]$AuthorIds = "",
  [int]$MaxPages = 5,
  [int]$MaxLines = 0,
  [string]$PrefixLen = "0",
  [string]$OutDir = "outputs/batch_pages"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "scripts\inference\infer_writer_pages.py"

$args = @(
  "-B", $script,
  "--max_pages", "$MaxPages",
  "--max_lines", "$MaxLines",
  "--prefix_len", $PrefixLen,
  "--output_dir", $OutDir
)
if ($AuthorIds -ne "") { $args += @("--author_ids", $AuthorIds) }

& $py @args
