param(
    [ValidateSet("register", "unregister", "status")]
    [string]$Mode = "status"
)
# Manage the per-user logon task that starts the RTX 2060 vision tower
# (docs/agent/L103-vision-rtx2060.md). Run from an ordinary PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\install_vision2060_task.ps1 register
$ErrorActionPreference = "Stop"
$TaskName = "Hy4Vision2060"
$Launcher = "E:\hy4-vision\vision2060.bat"

switch ($Mode) {
    "register" {
        if (-not (Test-Path $Launcher)) { Write-Error "missing $Launcher"; exit 1 }
        $taskAction = New-ScheduledTaskAction -Execute "cmd.exe" -Argument ('/c start "" /min "' + $Launcher + '"')
        $taskTrigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
        $taskSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
        Register-ScheduledTask -TaskName $TaskName -Action $taskAction -Trigger $taskTrigger -Settings $taskSettings -Force | Out-Null
        Write-Output "registered logon task $TaskName -> $Launcher"
    }
    "unregister" {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
        Write-Output "removed task $TaskName (if present)"
    }
    "status" {
        $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($task) {
            $task | Select-Object TaskName, State, @{n = "Action"; e = { $_.Actions[0].Execute + " " + $_.Actions[0].Arguments } } | Format-List
        } else {
            Write-Output "task $TaskName is not registered"
        }
    }
}
