param(
    [string]$TargetPath = "",
    [string]$ShortcutName = "Time Pattern Lab"
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($TargetPath)) {
    $root = Split-Path -Parent $PSScriptRoot
    $candidates = @(
        (Join-Path $root "x64\Release\TimePatern.exe"),
        (Join-Path $root "x64\Debug\TimePatern.exe"),
        (Join-Path $root "Release\TimePatern.exe"),
        (Join-Path $root "Debug\TimePatern.exe")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            $TargetPath = $candidate
            break
        }
    }
}

if (-not (Test-Path $TargetPath)) {
    throw "Executable not found: $TargetPath"
}

$desktop = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "$ShortcutName.lnk"
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = (Resolve-Path $TargetPath).Path
$shortcut.WorkingDirectory = Split-Path -Parent (Resolve-Path $TargetPath).Path
$shortcut.IconLocation = "$((Resolve-Path $TargetPath).Path),0"
$shortcut.Description = "Time Pattern Lab"
$shortcut.Save()

Write-Host "Shortcut created: $shortcutPath"
