param(
    [switch]$SkipHyperV
)

$ErrorActionPreference = 'Stop'

function Test-IsAdmin {
    $currentIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($currentIdentity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-IsAdmin)) {
    Write-Error "Script harus dijalankan sebagai Administrator. Klik kanan PowerShell > Run as Administrator."
    exit 1
}

$features = @(
    'VirtualMachinePlatform',
    'Microsoft-Windows-Subsystem-Linux',
    'HypervisorPlatform'
)

if (-not $SkipHyperV) {
    $features += 'Microsoft-Hyper-V-All'
}

Write-Host "[1/3] Mengaktifkan Windows Features untuk Docker..." -ForegroundColor Cyan
foreach ($feature in $features) {
    try {
        Write-Host " - Enable feature: $feature"
        & "C:\Windows\System32\dism.exe" /online /Enable-Feature /FeatureName:$feature /All /NoRestart | Out-Host
    }
    catch {
        Write-Warning "Gagal enable $feature: $($_.Exception.Message)"
    }
}

Write-Host "[2/3] Set hypervisorlaunchtype=auto..." -ForegroundColor Cyan
try {
    & "C:\Windows\System32\bcdedit.exe" /set hypervisorlaunchtype auto | Out-Host
}
catch {
    Write-Warning "Gagal set bcdedit: $($_.Exception.Message)"
}

Write-Host "[3/3] Ringkasan status virtualisasi..." -ForegroundColor Cyan
try {
    Get-ComputerInfo |
        Select-Object HyperVisorPresent,HyperVRequirementVirtualizationFirmwareEnabled,HyperVRequirementSecondLevelAddressTranslation,HyperVRequirementVMMonitorModeExtensions |
        Format-List
}
catch {
    Write-Warning "Tidak bisa membaca Get-ComputerInfo: $($_.Exception.Message)"
}

Write-Host "Selesai. Silakan RESTART Windows sekarang, lalu buka Docker Desktop lagi." -ForegroundColor Green
