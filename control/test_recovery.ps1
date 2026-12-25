#requires -Version 7.2
# Exercise the real PowerShell orchestrator. No native Git/SSH calls.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$branch = 'exp/L23-l18-merge-and-packaging'
$oid = 'a' * 40
$ref = "refs/heads/$branch"
$steps = [Collections.Generic.List[string]]::new()

function git {
    $global:LASTEXITCODE = 0
    switch ($args[0]) {
        'branch' { if ($case -eq 'branch') { 'main' } else { $branch } }
        'remote' { 'oak-direct:/mnt/z/aiproject/hy4-infra/hy4-infra.git' }
        'rev-parse' { $oid }
        'worktree' { "worktree $PWD"; "branch $ref" }
        '-C' {
            if ($args[2] -eq 'status') {
                if ($case -eq 'dirty') { ' M engine/target/main.cpp' }
            } else { Join-Path $PWD 'build/recovery/missing-merge-marker' }
        }
        'show' { "# frozen $($args[1])" }
        'ls-remote' {
            if ($case -ne 'missing') { "$oid`t$ref" }
        }
        'push' {
            if ($args -notcontains '--atomic' -or $args[-1] -cne ("${oid}:" + $ref)) {
                throw 'unexpected push'
            }
            $dry = $args -contains '--dry-run'
            $steps.Add($(if ($dry) { 'dry' } else { 'push' }))
            if ($dry -and $case -eq 'dry') { $global:LASTEXITCODE = 1 }
        }
        default { throw "unmocked git $args" }
    }
}

function ssh {
    $body = $input -join "`n"
    if ($args -notcontains 'oak-direct' -or !$body.Contains("sha='$oid'") -or
        !$body.Contains("/wt/$branchName/build/recovery/") -or
        !$body.Contains("# frozen ${oid}:control/oak_scope.sh") -or
        !$body.Contains("# frozen ${oid}:control/recover_oak.sh")) { throw 'bad SSH payload' }
    if ($body -match '(?m)^health$') { $stage = 'health' }
    elseif ($body -match '(?m)^suite$') { $stage = 'suite' }
    else { throw 'unknown SSH stage' }
    $steps.Add($stage)
    $global:LASTEXITCODE = [int]($case -eq $stage)
}

$branchName = $branch.Split('/')[1]
foreach ($case in 'plan','main','duplicate','branch','dirty','health','dry','missing','suite','success') {
    $steps.Clear()
    $options = @{}
    if ($case -eq 'plan') { $options.PlanOnly = $true }
    if ($case -eq 'main') { $options.AlsoPublish = @('main') }
    if ($case -eq 'duplicate') { $options.AlsoPublish = @($branch) }
    $err = $null
    try { & "$PSScriptRoot/recover_and_verify.ps1" @options *> $null }
    catch { $err = $_.Exception.Message }
    $expected, $reason = switch ($case) {
        'plan'      { '', '' }
        'main'      { '', 'Only reviewed exp/' }
        'duplicate' { '', 'Duplicate ref' }
        'branch'    { '', 'Not in the L23 worktree' }
        'dirty'     { '', 'Dirty worktree' }
        'health'    { 'health', 'collect logs and verify CPU isolation failed' }
        'dry'       { 'health,dry', 'git push --atomic --dry-run' }
        'missing'   { 'health,dry,push', 'Published SHA mismatch' }
        'suite'     { 'health,dry,push,suite', 'pinned build and gated smoke suite failed' }
        'success'   { 'health,dry,push,suite', '' }
    }
    if (($steps -join ',') -cne $expected -or (!$reason -and $err) -or
        ($reason -and (!$err -or !$err.Contains($reason)))) {
        throw "${case}: unexpected steps [$steps] or error [$err]"
    }
    Write-Host "PASS $case"
}
