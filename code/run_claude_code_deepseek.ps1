param(
    [Parameter(Mandatory = $true)][string]$TaskDir,
    [Parameter(Mandatory = $true)][string]$Prompt,
    [string]$LogFile = 'claude_code_stdout.json',
    [int]$MaxTurns = 80
)

$ErrorActionPreference = 'Continue'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$keyPath = Join-Path $project '.secrets\deepseek_key.txt'
$configDir = Join-Path $project '.secrets\claude_code_deepseek_home'
$claudeExe = Join-Path $env:APPDATA 'npm\node_modules\@anthropic-ai\claude-code\bin\claude.exe'

if (-not (Test-Path -LiteralPath $keyPath)) { throw "Missing DeepSeek key file: $keyPath" }
if (-not (Test-Path -LiteralPath $claudeExe)) { throw "Missing Claude Code executable: $claudeExe" }
if (-not (Test-Path -LiteralPath $TaskDir)) { throw "Missing task directory: $TaskDir" }

New-Item -ItemType Directory -Force -Path $configDir | Out-Null

# Official DeepSeek Claude Code configuration:
# https://api-docs.deepseek.com/quick_start/agent_integrations/claude_code
# Override the existing per-user ANTHROPIC_* variables only for this child process.
$env:CLAUDE_CONFIG_DIR = $configDir
$env:ANTHROPIC_BASE_URL = 'https://api.deepseek.com/anthropic'
$env:ANTHROPIC_AUTH_TOKEN = (Get-Content -LiteralPath $keyPath -Raw).Trim()
Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
$env:ANTHROPIC_MODEL = 'deepseek-flash[1m]'
$env:ANTHROPIC_DEFAULT_OPUS_MODEL = 'deepseek-flash[1m]'
$env:ANTHROPIC_DEFAULT_SONNET_MODEL = 'deepseek-flash[1m]'
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = 'deepseek-flash'
$env:CLAUDE_CODE_SUBAGENT_MODEL = 'deepseek-flash'
$env:CLAUDE_CODE_EFFORT_LEVEL = 'max'
$env:CLAUDE_CODE_AUTO_COMPACT_WINDOW = '786432'
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = '1'

$logPath = Join-Path $TaskDir $LogFile
if (Test-Path -LiteralPath $logPath) { Remove-Item -LiteralPath $logPath -Force }

Push-Location -LiteralPath $TaskDir
try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $claudeExe -p $Prompt --output-format json --strict-mcp-config `
        --permission-mode bypassPermissions --max-turns $MaxTurns `
        --disallowed-tools WebSearch WebFetch *> $logPath
    $rc = $LASTEXITCODE
    $sw.Stop()
    "exit=$rc elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds, 1)) log=$logPath"
    exit $rc
}
finally {
    Pop-Location
}
