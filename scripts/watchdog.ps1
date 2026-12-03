# watchdog.ps1 - keep the book recorders and the live paper-trading run alive.
# Run by the "PolyM watchdog" scheduled task (at logon and every 10 minutes).
# Each job is identified by a unique tag in its command line; a missing job is restarted hidden.
# A restarted paper run gets a new run folder (live_alt200_<time>) because it restarts flat.

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)   # repository root (this file is in scripts/)
Set-Location $root
$log = Join-Path $root "watchdog.log"

$jobs = @(
    @{ tag = "--out data/lowvol"; dir = "data\lowvol";
       args = "DataPipeline/FetchData.py --vol-band 100 1000 --sample 100 --interval 10 --out data/lowvol" },
    @{ tag = "--out data/midvol"; dir = "data\midvol";
       args = "DataPipeline/FetchData.py --vol-band 5000 50000 --sample 100 --interval 10 --out data/midvol" },
    @{ tag = "paper.py live --name live_alt200"; dir = "PaperTrades\runs";
       args = $null }   # built below with the slug list and a fresh run name
)

$running = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='py.exe'" |
    ForEach-Object { $_.CommandLine } | Where-Object { $_ }

foreach ($j in $jobs) {
    if ($running | Where-Object { $_ -like "*$($j.tag)*" }) { continue }
    $stamp = Get-Date -Format "yyyyMMdd_HHmm"
    if ($j.args) {
        $a = $j.args
        $name = Split-Path $j.dir -Leaf
        $out = Join-Path $j.dir "run_$stamp.log"; $err = Join-Path $j.dir "err_$stamp.log"
    } else {
        $slugs = Get-Content (Join-Path $root "PaperTrades\markets\alt200_slugs.txt")
        $name = "live_alt200_$stamp"
        $a = "PaperTrades/paper.py live --name $name --slug $slugs"
        $out = "PaperTrades\runs\$name.log"; $err = "PaperTrades\runs\$name.err"
    }
    $p = Start-Process py -ArgumentList $a -WindowStyle Hidden -RedirectStandardOutput $out `
        -RedirectStandardError $err -PassThru
    Add-Content $log "$(Get-Date -Format s)  restarted $name  (pid $($p.Id))"
}
