param(
    [Parameter(Mandatory=$true)][string]$Lane,
    [Parameter(Mandatory=$true)][string]$Branch,
    [Parameter(Mandatory=$true)][string]$BriefFile,
    [string]$SessionId = "",
    [int]$MaxSteps = 80,
    [string]$Timeout = "60m",
    [string]$Effort = "max",
    [string]$Model = "custom_provider:dot/gpt-6.3-astra",
    [string]$SysPromptFile = "",
    [switch]$NoWorktree,
    [switch]$ResumeSavedSession
)

$ErrorActionPreference = "Stop"
$RepoRoot = "E:\dev\projects\hy4\hy4-infra"
$WtRoot = "E:\dev\projects\hy4\hy4-infra-wt"
$RunDir = Join-Path $RepoRoot "control\runs"
New-Item -ItemType Directory -Force -Path $WtRoot, $RunDir | Out-Null

if ($SysPromptFile -eq "") {
    $SysPromptFile = Join-Path $RepoRoot "control\worker_system_prompt.md"
}

if ($NoWorktree) {
    $WorkDir = $RepoRoot
} else {
    $WorkDir = Join-Path $WtRoot $Lane
    git -C $RepoRoot worktree prune 2>$null | Out-Null
    if (-not (Test-Path $WorkDir)) {
        $branchExists = git -C $RepoRoot rev-parse --verify $Branch 2>$null
        if ($LASTEXITCODE -eq 0) {
            git -C $RepoRoot worktree add $WorkDir $Branch | Out-Null
        } else {
            git -C $RepoRoot worktree add -b $Branch $WorkDir main | Out-Null
        }
    }
}

$SessionFile = Join-Path $RunDir "$Lane.session"
if ($SessionId -eq "" -and $ResumeSavedSession -and (Test-Path $SessionFile)) {
    $SessionId = (Get-Content -Raw -Encoding UTF8 $SessionFile).Trim()
}

$OutJson = Join-Path $RunDir "$Lane.last.json"
$OutMsg = Join-Path $RunDir "$Lane.last.md"
$PromptText = Get-Content -Raw -Encoding UTF8 $BriefFile

$argsList = @(
    "exec",
    "--cwd", $WorkDir,
    "--permission", "full",
    "--prompt-mode", "tui",
    "--model", $Model,
    "--effort", $Effort,
    "--max-steps", "$MaxSteps",
    "--timeout", $Timeout,
    "--output-format", "json",
    "-o", $OutMsg,
    "--append-system-prompt-file", $SysPromptFile
)

if ($SessionId -ne "") {
    $argsList += @("--session", $SessionId)
}

$argsList += @("--input", "-")

$result = $PromptText | & mcode @argsList
$exitCode = $LASTEXITCODE
$result | Set-Content -Encoding UTF8 $OutJson

try {
    $parsed = $result | ConvertFrom-Json
    if ($parsed.sessionId) {
        $parsed.sessionId | Set-Content -Encoding UTF8 $SessionFile
    }
} catch {}

Write-Output $result
exit $exitCode
