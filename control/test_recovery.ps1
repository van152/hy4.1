#requires -Version 7.2
# Real orchestrator and W16 verdicts; no native Git, SSH, GPU or publication.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$expectedLane = 'L28-final-unification-v3'
$oid = 'a' * 40
$expectedRef = "refs/heads/exp/$expectedLane"
$steps = [Collections.Generic.List[string]]::new()
$testPython = if ($env:HY4_OFFLINE_PYTHON) { $env:HY4_OFFLINE_PYTHON } else {
    (Get-Command python -CommandType Application | Select-Object -First 1).Source
}

function git {
    $global:LASTEXITCODE = 0
    switch ($args[0]) {
        'symbolic-ref' { if ($case -eq 'branch') { 'refs/heads/main' } else { $expectedRef } }
        'remote' {
            if ($case -eq 'origin' -and $args -contains '--push') { 'other' }
            'oak-direct:/mnt/z/aiproject/hy4-infra/hy4-infra.git'
        }
        'rev-parse' {
            if ($args -contains '--git-path') {
                Join-Path $PWD 'build/recovery/missing-merge-marker'
            } elseif ($case -eq 'moved' -and $steps.Contains('ssh')) {
                'c' * 40
            } else { $oid }
        }
        'status' {
            if ($case -in 'dirty','dirty-plan' -or ($case -eq 'dirty-late' -and $steps.Contains('dry'))) {
                ' M engine/target/main.cpp'
            }
        }
        'ls-remote' {
            $steps.Add('read')
            if ($case -ne 'missing') { $oid + [char]9 + $expectedRef }
        }
        'push' {
            if ($args -notcontains '--atomic' -or $args[-1] -cne ($oid + ':' + $expectedRef) -or
                $args -contains '--force' -or !$steps.Contains('ssh')) { throw 'unexpected push' }
            $dry = $args -contains '--dry-run'
            $steps.Add($(if ($dry) { 'dry' } else { 'push' }))
            if (($dry -and $case -eq 'dry') -or (!$dry -and $case -eq 'push')) { $global:LASTEXITCODE = 1 }
        }
        default { throw "unmocked git $args" }
    }
}

function python {
    if (($args -join ' ') -cne '-B -m bench.offline_gate --no-write') { throw 'wrong gate' }
    $steps.Add('gate')
    $global:LASTEXITCODE = [int]($case -eq 'gate')
    $checks = @{}
    if ($case -ne 'partial') {
        foreach ($name in 'cpu_canary','powershell','domain_profiles','memory_envelope',
                         'cpp:affinity','cpp:loader','cpp:engram','cpp:decode','cpp:kv','cpp:hybrid','cpp:mixedbit',
                         'cpp:prefill','cpp:hotset','cpp:greedy','cpp:overlap','cpp:profiles','cpp:morph',
                         'build:hycb','build:vit_replay','python:bench.test_ab_runner','python:engine.kernels.test_a70r_pack',
                         'python:bench.test_suite','python:bench.test_wire','python:bench.test_offline_gate',
                         'python:engine.server.test_codec','python:engine.server.test_http',
                         'python:engine/target/test_compare.py','python:engine.vision.test_vision',
                         'python:engine.vision.test_hip','python:engine/kernels/cold_mixedbit.test.py',
                         'python:control.test_recovery','python:control.test_recovery_guard') {
            $checks[$name] = @{status='PASS'}
        }
        $checks['memory_envelope'].cases = 64
        $checks['domain_profiles'].orders = 8
        $checks['cpp:loader'].admission = 12
        $checks['cpp:profiles'].extra_owner_maps = 112
    }
    if ($case -eq 'verify') { [IO.File]::WriteAllText($fixture, $body) }
    @{lane=$expectedLane; status=$(if ($case -eq 'red') {'FAIL'} else {'PASS'}); checks=$checks
      totals=@{checks_passed=$checks.Count; powershell_passed=26}} |
        ConvertTo-Json -Depth 4
}

function ssh {
    $steps.Add('ssh')
    if ($args -notcontains 'oak-direct' -or !$args[-1].Contains("/wt/$expectedLane'") -or
        $args[-1] -cnotmatch "control/recover_oak.sh start '$oid' '([0-9a-f]{32})' '[^']+' '([^']+)' '([a-zA-Z0-9+/=]+)'$") {
        throw 'bad SSH payload'
    }
    $payload = $Matches[0]
    $nonce = $Matches[1]
    $expectedStages = if ($case -eq 'extras') { 'L18,L19,L21,L22,L24' } else { 'none' }
    if ($Matches[2] -cne $expectedStages -or
        [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($Matches[3])) -cne $body) {
        throw 'wrong stage or bundle'
    }
    if ($case -like 'w16-*') {
        $invoke = 'import sys; from control.test_recovery_guard import offline_start; offline_start(*sys.argv[1:])'
        $out = @(& $testPython -B -c $invoke $case $payload)
        $rc = $LASTEXITCODE
        $verdict = switch ($case) {
            'w16-split' { 'missing single main DFly K8 append' }
            'w16-miss'  { 'leaf swap requires an eligible miss' }
            'w16-ok'    { "RECOVERY-PASS $oid $nonce GABCDEFH" }
        }
        if ($rc -ne [int]($case -ne 'w16-ok') -or $out.Count -ne 1 -or $out[0] -cne $verdict) {
            throw "Unexpected W16 result ($rc): $out"
        }
        $global:LASTEXITCODE = $rc
        return $out
    }
    $global:LASTEXITCODE = if ($case -eq 'ssh') { 75 } else { 0 }
    if ($case -eq 'empty') { return }
    if ($case -eq 'stale') { $nonce = '0' * 32 }
    if ($case -eq 'extra') { 'unexpected output' }
    if ($case -eq 'no-H') { "RECOVERY-PASS $oid $nonce GABCDEF" }
    else { "RECOVERY-PASS $oid $nonce GABCDEFH" }
}

$dir = Join-Path $PSScriptRoot '../build'
[void][IO.Directory]::CreateDirectory($dir)
$fixture = Join-Path $dir ([guid]::NewGuid().ToString('N') + '.json')
try {
    $buildSite = 'import json,sys; from control.test_recovery_guard import fake_site; print(json.dumps(fake_site(sys.argv[1])))'
    $site = & $testPython -B -c $buildSite $oid
    if ($LASTEXITCODE) { throw 'Failed to prepare offline site fixture' }
    foreach ($case in 'plan','dirty-plan','branch','origin','wrong','dirty','gate','red','partial','manifest',
                       'ssh','empty','no-H','extra','stale','moved','dry','dirty-late','push','missing','verify','extras','success',
                       'w16-split','w16-miss','w16-ok') {
        $steps.Clear()
        $options = @{Manifest=$fixture; ExpectedOid=$oid; Publish=($case -ne 'verify')}
        $body = @{oid=$(if ($case -eq 'manifest') {'b'*40} else {$oid})} | ConvertTo-Json -Compress
        if ($case -like 'w16-*') {
            $body = $site
            $options.Python = '/bin/bash' # existing executable; systemd boundary intercepted in test
        }
        if ($case -eq 'verify') {
            [IO.File]::Delete($fixture)
            $options.SiteWaitSeconds = 2
        } else {
            [IO.File]::WriteAllText($fixture, $body)
        }
        if ($case -in 'plan','dirty-plan') { $options = @{PlanOnly=$true} }
        if ($case -eq 'wrong') { $options.ExpectedOid = 'c'*40 }
        if ($case -eq 'extras') {
            foreach ($s in 'DeviceGreedy','WmmaEngram','CodeProfile','PrefixC2','MixedBit') { $options[$s] = $true }
        }
        $err = $null
        try { & "$PSScriptRoot/recover_and_verify.ps1" @options *> $null }
        catch { $err = $_.Exception.Message }
        $expected, $reason = switch ($case) {
            'plan'       { '', '' }
            'branch'     { '', 'Not in the L28 worktree' }
            'origin'     { '', 'Unexpected origin' }
            'wrong'      { '', 'Wrong expected OID' }
            'dirty-plan' { '', 'Dirty worktree' }
            'dirty'      { '', 'Dirty worktree' }
            'gate'       { 'gate', 'Offline gate failed' }
            'red'        { 'gate', 'No offline PASS' }
            'partial'    { 'gate', 'Missing offline proof' }
            'manifest'   { 'gate', 'Manifest OID mismatch' }
            'moved'      { 'gate,ssh', 'Candidate changed' }
            'dry'        { 'gate,ssh,dry', 'git push' }
            'dirty-late' { 'gate,ssh,dry', 'Dirty worktree' }
            'push'       { 'gate,ssh,dry,push', 'git push' }
            'missing'    { 'gate,ssh,dry,push,read', 'Published SHA mismatch' }
            'verify'     { 'gate,ssh', '' }
            'success'    { 'gate,ssh,dry,push,read', '' }
            'extras'     { 'gate,ssh,dry,push,read', '' }
            'w16-ok'     { 'gate,ssh,dry,push,read', '' }
            default      { 'gate,ssh', 'No valid remote PASS' }
        }
        if (($steps -join ',') -cne $expected -or (!$reason -and $err) -or
            ($reason -and (!$err -or !$err.Contains($reason)))) {
            throw "$($case): unexpected steps [$steps] or error [$err]"
        }
        Write-Host "PASS $case"
    }
} finally {
    [IO.File]::Delete($fixture)
}
