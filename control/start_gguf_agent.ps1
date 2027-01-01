# PowerShell 7. One foreground worker on oak, one local SSH forward. No profile edits.
[CmdletBinding()]
param(
    [ValidateRange(1024,65535)][int]$Port = 18941,
    [ValidateRange(0,86400)][int]$TimeoutSeconds = 0,
    [switch]$Canonical,
    [switch]$Baseline,
    [switch]$NoViiPace,
    [switch]$NoAgentPipe,
    [switch]$NoVerifyFusion,
    [switch]$UseHugePages,
    [switch]$Vision,
    [switch]$Lora,
    [switch]$NoLora,
    [ValidatePattern('\A(?:/[a-zA-Z0-9_.-]+)+\z')][string]$RemoteRoot
)
$ErrorActionPreference = "Stop"
$forward = "127.0.0.1:${Port}:127.0.0.1:${Port}"
$root = "/run/media/oak/10C65D94C65D7B44/hy4flashinfar"
if (-not $RemoteRoot) { $RemoteRoot = $root }
$python = "$root/.venv/bin/python"
# Optional LoRRR r3 adapter (off by default: untested on high-reasoning and degrades thinking).
$lora = "/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4-oMLX-g64-LORRR-PEFT"
$adapter = if ($Lora -and -not $NoLora) { "HY4_LORA=$lora" } else { "-u HY4_LORA" }
# Run a bounded smoke under the SSH session leader instead of detaching a timeout under flock.
if ($TimeoutSeconds) { $deadline = "timeout -k 5s $TimeoutSeconds " } else { $deadline = "" }
if ($Vision) {
    # Image-capable worker on main: 200K capacity, 1024-row prefill, laptop 2060 ViT (--vision auto).
    # HY4_RECLAIM=1 + explicit slot caps keep GPU0 above the 768 MiB READY floor; see docs/agent/L104.
    # The repo .venv has Pillow, NumPy, CPU torch, safetensors and the server deps.
    $visionPython = "$root/.venv/bin/python"
    $remote = @(
        "cd $RemoteRoot && exec ${deadline}env $adapter PYTHON=$visionPython HY4_TIMEOUT=0",
        "HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_BF16_PACK=0 HY4_RECLAIM=1 HY4_BASE_SLOTS=960,4300 HY4_CHUNK=1024",
        "HY4_SERVER_STATS=1 bash bin/hy4-server --model $root/var/Hy4.1-GSQ-RCO --vision",
        "--max-ctx 204800 --profile code --host 127.0.0.1 --port $Port"
    ) -join " "
    Write-Host "OpenAI Chat Completions: http://127.0.0.1:$Port/v1   model: hy4.1-flash-gsq-rco   (vision: auto -> RTX 2060)"
} else {
    $useFast = [int](-not $Baseline)
    $keepTail = [int](-not ($Canonical -or $Baseline))
    $paceVii = [int](-not ($NoViiPace -or $Baseline))
    $agentPipe = [int](-not ($NoAgentPipe -or $Baseline))
    $verifyFusion = [int](-not $NoVerifyFusion)
    $requestTHP = [int]$UseHugePages.IsPresent
    $remote = @(
        "cd $RemoteRoot && exec ${deadline}env $adapter PYTHON=$python HY4_TIMEOUT=0",
        "HY4_SAFE_CORES=12 HY4_KV=q8_0 HY4_BF16_PACK=0 HY4_AGENT=1",
        "HY4_AGENT_OPT=$useFast HY4_AGENT_CONTINUE=$keepTail HY4_AGENT_VII_PACE=$paceVii HY4_AGENT_PIPE=$agentPipe",
        "HY4_AGENT_VERIFY=$verifyFusion HY4_AGENT_THP=$requestTHP HY4_SERVER_STATS=1",
        "bash bin/hy4-server --model $root/var/Hy4.1-GSQ-RCO --text-only",
        "--max-ctx 204800 --profile code --host 127.0.0.1 --port $Port"
    ) -join " "
    Write-Host "OpenAI Chat Completions: http://127.0.0.1:$Port/v1   model: hy4.1-flash-gsq-rco"
}
Write-Host "Wait for hy_v4 ready. Keep this window open. Ctrl+C stops the worker."
# A remote PTY sends HUP to the worker group if the tunnel disappears.
& ssh.exe -tt -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -L $forward oak-direct $remote
if ($TimeoutSeconds -and $LASTEXITCODE -eq 124) { Write-Host "Smoke deadline reached."; return }
if ($LASTEXITCODE -ne 0) { throw "SSH or HY4 worker exited with code $LASTEXITCODE" }
