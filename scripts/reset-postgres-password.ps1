param(
    [string]$PgVersion = "18",
    [string]$ServiceName = "postgresql-x64-18",
    [string]$DbUser = "postgres",
    [string]$NewPassword = "postgres",
    [string]$AppDbName = "virtual_receptionist"
)

$ErrorActionPreference = "Stop"

$base = "C:\Program Files\PostgreSQL\$PgVersion"
$pgHba = Join-Path $base "data\pg_hba.conf"
$psql = Join-Path $base "bin\psql.exe"

if (-not (Test-Path $pgHba)) {
    throw "pg_hba.conf tidak ditemukan: $pgHba"
}
if (-not (Test-Path $psql)) {
    throw "psql.exe tidak ditemukan: $psql"
}

$original = Get-Content $pgHba -Raw
$backup = "$pgHba.bak.$([DateTime]::Now.ToString('yyyyMMddHHmmss'))"
[System.IO.File]::WriteAllText($backup, $original, [System.Text.UTF8Encoding]::new($false))

$patched = $original
$patched = $patched -replace '(?m)^host\s+all\s+all\s+127\.0\.0\.1/32\s+scram-sha-256\s*$', 'host    all             all             127.0.0.1/32            trust'
$patched = $patched -replace '(?m)^host\s+all\s+all\s+::1/128\s+scram-sha-256\s*$', 'host    all             all             ::1/128                 trust'

if ($patched -eq $original) {
    throw "Gagal patch pg_hba.conf. Pola localhost tidak ditemukan."
}

$restoreNeeded = $true
try {
    [System.IO.File]::WriteAllText($pgHba, $patched, [System.Text.UTF8Encoding]::new($false))
    Restart-Service -Name $ServiceName -Force

    & $psql -h 127.0.0.1 -U $DbUser -d postgres -v ON_ERROR_STOP=1 -c "ALTER USER $DbUser WITH PASSWORD '$NewPassword';"
    if ($LASTEXITCODE -ne 0) {
        throw "ALTER USER gagal."
    }

    $dbExists = & $psql -h 127.0.0.1 -U $DbUser -d postgres -tA -v ON_ERROR_STOP=1 -c "SELECT 1 FROM pg_database WHERE datname='$AppDbName';"
    if ($LASTEXITCODE -ne 0) {
        throw "Gagal verifikasi database list."
    }
    $dbExists = ($dbExists | Out-String).Trim()

    if ($dbExists -ne "1") {
        & $psql -h 127.0.0.1 -U $DbUser -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE $AppDbName;" | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "CREATE DATABASE gagal."
        }
    }

    [System.IO.File]::WriteAllText($pgHba, $original, [System.Text.UTF8Encoding]::new($false))
    Restart-Service -Name $ServiceName -Force
    $restoreNeeded = $false

    Write-Host "Password user '$DbUser' berhasil di-reset."
    if ($dbExists -eq "1") {
        Write-Host "Database '$AppDbName' sudah ada."
    }
    else {
        Write-Host "Database '$AppDbName' berhasil dibuat."
    }
    Write-Host "Backup pg_hba.conf: $backup"
}
finally {
    if ($restoreNeeded) {
        [System.IO.File]::WriteAllText($pgHba, $original, [System.Text.UTF8Encoding]::new($false))
        Restart-Service -Name $ServiceName -Force
    }
}
