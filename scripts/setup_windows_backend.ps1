param(
    [string]$RuntimeDirectory = '.runtime/llama-b8185'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $base = 'https://github.com/ggml-org/llama.cpp/releases/download/b8185'
    $runtime = [IO.Path]::GetFullPath($RuntimeDirectory)
    $server = Join-Path $runtime 'llama-server.exe'
    $expectedServer = 'a41e1f09439d7ccdd5f43acd53aa410eedadf17961765fb11a145242759a8167'
    if (!(Test-Path -LiteralPath $server -PathType Leaf)) {
        $downloads = Join-Path (Split-Path -Parent $runtime) 'download-b8185'
        New-Item -ItemType Directory -Path $downloads,$runtime -Force | Out-Null
        $archives = [ordered]@{
            'llama-b8185-bin-win-cuda-12.4-x64.zip' = 'da31e42afd92d0730c81b59136f92a2c6d10c0bc114b293c6c36f59125133556'
            'cudart-llama-bin-win-cuda-12.4-x64.zip' = '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
        }
        foreach ($entry in $archives.GetEnumerator()) {
            $archive = Join-Path $downloads $entry.Key
            if (!(Test-Path -LiteralPath $archive)) {
                $partial = "$archive.partial"
                if (Test-Path -LiteralPath $partial) { throw "A partial archive exists: $partial" }
                & curl.exe --fail --location --retry 2 --connect-timeout 20 --output $partial "$base/$($entry.Key)"
                if ($LASTEXITCODE -ne 0) { throw "Download failed: $($entry.Key)" }
                if ((Get-FileHash -LiteralPath $partial).Hash -ine $entry.Value) { throw "Archive checksum differs: $partial" }
                Move-Item -LiteralPath $partial -Destination $archive
            }
            if ((Get-FileHash -LiteralPath $archive).Hash -ine $entry.Value) { throw "Archive checksum differs: $archive" }
        }
        foreach ($name in $archives.Keys) {
            Expand-Archive -LiteralPath (Join-Path $downloads $name) -DestinationPath $runtime -Force
        }
    }
    if ((Get-FileHash -LiteralPath $server).Hash -ine $expectedServer) { throw 'The llama-server.exe SHA-256 differs from the original run.' }
    $previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $version = (& $server --version 2>&1 | Out-String)
        $backendExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($backendExit -ne 0 -or $version -notmatch '8185 \(2afcdb977\)') { throw 'The backend did not report version b8185 (2afcdb977).' }
    Write-Output 'Verified llama.cpp b8185 Windows CUDA 12.4 backend.'
} finally {
    Pop-Location
}
