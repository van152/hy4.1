#requires -Version 7.2
<#
  pwsh -File control/recover_and_verify.ps1 [-Cores 9|10] [-Python /path/to/venv/bin/python]
  Use -PlanOnly to review frozen OIDs offline. Only publishes the current
  L23 branch by default; opt in to additional reviewed exp/ refs explicitly.
  Does not merge, modify main, reboot, install software or start a server.
#>
[CmdletBinding()]
param(
    [ValidateSet(9,10)] [int]$Cores = 9,
    [string[]]$AlsoPublish = @(),
    [ValidatePattern('^/[A-Za-z0-9_./-]+$')]
    [string]$Python = '/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/.small/bin/python',
    [switch]$ReviewedPreviousBoot,
    [switch]$PlanOnly
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$lane = 'L23-l18-merge-and-packaging'
$origin = 'oak-direct:/mnt/z/aiproject/hy4-infra/hy4-infra.git'
$sshOpts = @('-o','BatchMode=yes','-o','ConnectTimeout=5','-o','StrictHostKeyChecking=yes')

function GitChecked {
    $output = & git @args
    if ($LASTEXITCODE) { throw "git $args failed ($LASTEXITCODE)" }
    $output
}

function Remote([string]$Stage, [string]$Script) {
    Write-Host "== $Stage =="
    $OutputEncoding = [Text.UTF8Encoding]::new($false)
    ($Script.Replace([string][char]13,'') + "`n# end") | & ssh @sshOpts oak-direct "bash -seu -o pipefail"
    if ($LASTEXITCODE) { throw "$Stage failed ($LASTEXITCODE); stopped without retries" }
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    if ((GitChecked branch --show-current) -cne "exp/$lane") { throw 'Not in the L23 worktree' }
    $dest = @(GitChecked remote get-url --push --all origin)
    if ($dest.Count -ne 1 -or $dest[0] -cne $origin -or (GitChecked remote get-url origin) -cne $origin) {
        throw 'Unexpected origin; check push and fetch URLs'
    }
    $refs = [ordered]@{}
    $specs = @(foreach ($name in (@("exp/$lane") + $AlsoPublish)) {
        if ($name -cnotmatch '^exp/[A-Za-z0-9_.-]+$') { throw "Only reviewed exp/ refs: $name" }
        $ref = "refs/heads/$name"
        if ($refs.Contains($ref)) { throw "Duplicate ref: $ref" }
        $oid = GitChecked rev-parse --verify "$ref^{commit}"
        if ($oid -cnotmatch '^[a-f0-9]{40}$') { throw "Bad OID for $name" }
        $refs[$ref] = $oid
        "$oid" + ':' + $ref
    })
    $sha = $refs["refs/heads/exp/$lane"]
    $specs | ForEach-Object { Write-Host $_ }
    Write-Host "oak-direct: RAS -> $Cores cores + 57 GiB scope -> atomic publish -> CPU/loader/L9-L10 -> OpenAI/Anthropic/Vision -> dual greedy -> A0+B25 ordered parity (check, overlap) -> LC control -> audit -> B1/2/4 + swap -> adaptive -> handoff x cascade off/on -> speed"
    if ($PlanOnly) { return }

    # Inspect only the worktrees to be published. Never stage/stash or
    # terminate an in-progress integration in a different session.
    foreach ($line in (GitChecked worktree list --porcelain)) {
        if ($line.StartsWith('worktree ')) { $tree = $line.Substring(9) }
        if (!$line.StartsWith('branch ') -or !$refs.Contains($line.Substring(7))) { continue }
        if (GitChecked -C $tree status --porcelain) { throw "Dirty worktree: $tree" }
        foreach ($marker in 'MERGE_HEAD','CHERRY_PICK_HEAD','REVERT_HEAD','rebase-merge','rebase-apply') {
            $path = GitChecked -C $tree rev-parse --path-format=absolute --git-path $marker
            if (Test-Path -LiteralPath $path) { throw "Unfinished $marker in $tree" }
        }
    }
    $run = "/mnt/z/aiproject/hy4-infra/wt/$lane/build/recovery/" + [guid]::NewGuid().ToString('N')
    Write-Host "Evidence: oak-direct:$run"
    $envBlock = "run='$run'; sha='$sha'; cores=$Cores; py='$Python'; reviewed=$([int]$ReviewedPreviousBoot.IsPresent)" + [Environment]::NewLine
    $script = @(
        GitChecked show ($sha + ':control/oak_scope.sh')
        GitChecked show ($sha + ':control/recover_oak.sh')
    ) -join [Environment]::NewLine
    # Bootstrap the CPU gate from the frozen commit, before publishing any ref.
    $probe = foreach ($name in 'cpu_affinity.hpp','cpu_affinity.launch.cc','cpu_affinity.test.cc') {
        "cat > '$name' <<'HY4_SOURCE'"
        GitChecked show ($sha + ':engine/core/' + $name)
        'HY4_SOURCE'
    }
    Remote 'collect logs and verify CPU isolation' (($envBlock,$script,'collect',($probe -join "`n"),'health') -join [Environment]::NewLine)

    $names = @($refs.Keys)
    GitChecked ls-remote --heads origin @names
    GitChecked push --atomic --dry-run origin @specs
    GitChecked push --atomic origin @specs
    $remote = @{}
    foreach ($pair in (GitChecked ls-remote --heads origin @names)) {
        $oid,$name = $pair -split '\s+',2
        $remote[$name] = $oid
    }
    foreach ($name in $names) {
        if ($remote[$name] -cne $refs[$name]) { throw "Published SHA mismatch for $name" }
    }
    Remote 'pinned build and gated smoke suite' (($envBlock,$script,'suite') -join [Environment]::NewLine)
    Write-Host "L23 smoke passed: $sha, oak-direct:$run (not a long-context or service certification)"
} finally {
    Pop-Location
}
