#requires -Version 7.2
<#
.SYNOPSIS
Verify the clean pre-staged L28 experiment. Never deploy, reboot or modify main.
.EXAMPLE
pwsh -NoProfile -File control/recover_and_verify.ps1 -PlanOnly
.EXAMPLE
pwsh -NoProfile -File control/recover_and_verify.ps1 -Manifest site.json -ExpectedOid <40-hex>
.DESCRIPTION
See docs/MORNING-QUICKSTART.md for approved T0, bundle and lock prerequisites.
No build, fetch or publication on Oak. -Publish is a separate opt-in for this
one exp/ ref only, AFTER the offline gate, all remote windows and H.
#>
[CmdletBinding()]
param(
    [string]$Manifest,
    [ValidateRange(0, 3600)] [int]$SiteWaitSeconds = 0,
    [ValidatePattern('\A[0-9a-f]{40}\z')] [string]$ExpectedOid,
    [ValidatePattern('\A/[A-Za-z0-9_./-]+\z')]
    [string]$Python = '/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/.small/bin/python',
    [switch]$DeviceGreedy,
    [switch]$WmmaEngram,
    [switch]$CodeProfile,
    [switch]$PrefixC2,
    [switch]$MixedBit,
    [switch]$Publish,
    [switch]$PlanOnly
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$lane = 'L28-final-unification-v3'
$ref = "refs/heads/exp/$lane"
$origin = 'oak-direct:/mnt/z/aiproject/hy4-infra/hy4-infra.git'
$sshOpts = @('-o','BatchMode=yes','-o','ConnectTimeout=5','-o','StrictHostKeyChecking=yes',
             '-o','ServerAliveInterval=10','-o','ServerAliveCountMax=3')

function GitChecked {
    $result = & git @args
    if ($LASTEXITCODE) { throw "git $args failed ($LASTEXITCODE)" }
    $result
}

function Assert-Candidate {
    if ((GitChecked symbolic-ref -q HEAD) -cne $ref) { throw 'Not in the L28 worktree' }
    foreach ($action in @('fetch','push')) {
        $opts = @('remote','get-url','--all')
        if ($action -eq 'push') { $opts += '--push' }
        $dest = @(GitChecked @opts origin)
        if ($dest.Count -ne 1 -or $dest[0] -cne $origin) { throw "Unexpected origin $action" }
    }
    if (GitChecked status --porcelain --untracked-files=all) { throw 'Dirty worktree' }
    foreach ($marker in 'MERGE_HEAD','CHERRY_PICK_HEAD','REVERT_HEAD','rebase-merge','rebase-apply') {
        $path = GitChecked rev-parse --path-format=absolute --git-path $marker
        if (Test-Path -LiteralPath $path) { throw "Unfinished $marker" }
    }
    if ((GitChecked rev-parse --verify HEAD) -cne $sha) { throw 'Candidate changed' }
}

function Invoke-LocalGate {
    $report = & python -B -m bench.offline_gate --no-write
    if ($LASTEXITCODE) { throw "Offline gate failed ($LASTEXITCODE)" }
    $gate = ($report -join [Environment]::NewLine) | ConvertFrom-Json -AsHashtable
    if ($gate.lane -cne $lane -or $gate.status -cne 'PASS') { throw 'No offline PASS' }
    $required = @(
        'cpu_canary','powershell','domain_profiles','memory_envelope',
        'cpp:affinity','cpp:loader','cpp:engram','cpp:decode','cpp:kv','cpp:hybrid','cpp:mixedbit',
        'cpp:prefill','cpp:hotset','cpp:greedy','cpp:overlap','cpp:profiles','cpp:morph',
        'build:hycb','build:vit_replay','python:bench.test_ab_runner','python:engine.kernels.test_a70r_pack',
        'python:bench.test_suite','python:bench.test_wire','python:bench.test_offline_gate',
        'python:engine.server.test_codec','python:engine.server.test_http',
        'python:engine/target/test_compare.py','python:engine.vision.test_vision',
        'python:engine.vision.test_hip','python:engine/kernels/cold_mixedbit.test.py',
        'python:control.test_recovery','python:control.test_recovery_guard'
    )
    foreach ($key in $required) {
        if (!$gate.checks.Contains($key) -or $gate.checks[$key].status -cne 'PASS') {
            throw "Missing offline proof: $key"
        }
    }
    if ($gate.checks.Count -ne $required.Count -or $gate.totals.checks_passed -ne $required.Count -or
        $gate.totals.powershell_passed -ne 26 -or $gate.checks.memory_envelope.cases -ne 64 -or
        $gate.checks.domain_profiles.orders -ne 8 -or $gate.checks['cpp:loader'].admission -ne 12 -or
        $gate.checks['cpp:profiles'].extra_owner_maps -ne 112) { throw 'Incomplete offline gate' }
    Write-Host "Offline gate passed: $sha"
}

if ($Manifest) { $Manifest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Manifest) }
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $sha = GitChecked rev-parse --verify HEAD
    if ($sha -cnotmatch '\A[0-9a-f]{40}\z' -or ($ExpectedOid -and $sha -cne $ExpectedOid)) {
        throw 'Wrong expected OID'
    }
    Assert-Candidate
    $extras = @(
        if ($DeviceGreedy) { 'L18' }
        if ($WmmaEngram) { 'L19' }
        if ($CodeProfile) { 'L21' }
        if ($PrefixC2) { 'L22' }
        if ($MixedBit) { 'L24' }
    )
    $stages = if ($extras.Count) { $extras -join ',' } else { 'none' }
    Write-Host "$ref @ $sha; extras=$stages; publish=$Publish"
    Write-Host 'Local offline gate -> G 0-120 A 120-230 B 230-330 C 330-455 D 455-580 E 580-695 F 695-840 H 840-900'
    if ($PlanOnly) { return }
    if (!$Manifest -or !$ExpectedOid) { throw 'Require -Manifest and -ExpectedOid' }

    if ($SiteWaitSeconds -and (Test-Path -LiteralPath $Manifest)) {
        throw 'Waiting requires a fresh, not-yet-present manifest path'
    }
    Invoke-LocalGate
    if ($SiteWaitSeconds) {
        Write-Host "Waiting up to $SiteWaitSeconds seconds for site handoff; no new T0 is granted"
        $wait = [Diagnostics.Stopwatch]::StartNew()
        while (!(Test-Path -LiteralPath $Manifest -PathType Leaf)) {
            if ($wait.Elapsed.TotalSeconds -ge $SiteWaitSeconds) { throw 'No site handoff' }
            Start-Sleep -Milliseconds 500
        }
    }
    Assert-Candidate
    $bytes = [IO.File]::ReadAllBytes($Manifest)
    if (!$bytes.Length -or $bytes.Length -gt 8192) { throw 'Bad manifest size' }
    $site = [Text.Encoding]::UTF8.GetString($bytes).TrimStart([char]0xFEFF) | ConvertFrom-Json -AsHashtable
    if ($site.oid -cne $sha) { throw 'Manifest OID mismatch' }
    $encoded = [Convert]::ToBase64String($bytes)
    $id = [guid]::NewGuid().ToString('N')
    $src = "/mnt/z/aiproject/hy4-infra/wt/$lane"
    Write-Host "Evidence: oak-direct:$src/build/recovery/$id"
    # Only fixed paths, validated tokens and base64 cross the shell boundary.
    # Check the checkout before executing anything in it.
    $remote = "cd '$src' && " + 'head=$(git rev-parse HEAD) && dirty=$(git status --porcelain --untracked-files=all) && ' +
              'test -z "$dirty" && test "$head" = ' + "'$sha' && " +
              "exec bash control/recover_oak.sh start '$sha' '$id' '$Python' '$stages' '$encoded'"
    $receipt = @(& ssh @sshOpts oak-direct $remote)
    if ($LASTEXITCODE -or $receipt.Count -ne 1 -or $receipt[0] -cne "RECOVERY-PASS $sha $id GABCDEFH") {
        throw "No valid remote PASS including H ($LASTEXITCODE); inspect evidence and latch"
    }
    Assert-Candidate
    if ($Publish) {
        $spec = "$sha" + ':' + $ref
        GitChecked push --atomic --dry-run origin $spec
        Assert-Candidate
        GitChecked push --atomic origin $spec
        $result = @(GitChecked ls-remote --heads origin $ref)
        if ($result.Count -ne 1 -or $result[0] -cne ($sha + [char]9 + $ref)) {
            throw 'Published SHA mismatch'
        }
    }
    Write-Host "L28 smoke passed: $sha; published=$Publish (not a service certification)"
} finally {
    Pop-Location
}
