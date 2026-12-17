# 一键启动康复训练页：后端 + 静态服务 + 浏览器
# 用法（仓库根目录）：
#   powershell -ExecutionPolicy Bypass -File .\start_rehab.ps1
# 结束：在窗口里按回车，两个后台进程会一起关掉。

$ErrorActionPreference = 'Stop'

$root    = Split-Path -Parent $MyInvocation.MyCommand.Path
$py      = Join-Path $root '.venv\Scripts\python.exe'
$backend = Join-Path $root 'backend'
$app     = Join-Path $root 'app'
$apiPort = 8000
$webPort = 5500

if (-not (Test-Path $py)) {
    Write-Host "找不到虚拟环境：$py" -ForegroundColor Red
    Write-Host "先按 README 建好 .venv，或在脚本里改 `$py 的路径。" -ForegroundColor Yellow
    Read-Host "回车退出"; exit 1
}

# 端口占用检查
foreach ($p in @($apiPort, $webPort)) {
    $busy = Test-NetConnection -ComputerName 127.0.0.1 -Port $p -InformationLevel Quiet -WarningAction SilentlyContinue
    if ($busy) {
        Write-Host "端口 $p 已被占用，请先关掉占用进程，或改脚本里的端口。" -ForegroundColor Red
        Read-Host "回车退出"; exit 1
    }
}

Write-Host "启动后端 (:$apiPort) ..." -ForegroundColor Cyan
$api = Start-Process -FilePath $py -WorkingDirectory $backend `
       -ArgumentList '-m', 'uvicorn', 'main:app', '--port', "$apiPort" `
       -PassThru -WindowStyle Hidden

Write-Host "启动网页服务 (:$webPort) ..." -ForegroundColor Cyan
$web = Start-Process -FilePath $py -WorkingDirectory $app `
       -ArgumentList '-m', 'http.server', "$webPort" `
       -PassThru -WindowStyle Hidden

# 等后端就绪（首次要加载模型，最多等 40 秒）
$ready = $false
for ($i = 0; $i -lt 80; $i++) {
    try {
        Invoke-WebRequest "http://127.0.0.1:$apiPort/api/rehab/actions" -UseBasicParsing -TimeoutSec 2 | Out-Null
        $ready = $true; break
    } catch { Start-Sleep -Milliseconds 500 }
}

if (-not $ready) {
    Write-Host "后端没起来，看看有没有报错（可以手动跑：cd backend; ..\.venv\Scripts\python -m uvicorn main:app）" -ForegroundColor Red
} else {
    Write-Host "就绪，打开浏览器 → http://127.0.0.1:$webPort/rehab.html" -ForegroundColor Green
    Start-Process ("http://127.0.0.1:$webPort/rehab.html?v=" + (Get-Date -Format "HHmmss"))
}

Write-Host ""
Write-Host "后端  http://127.0.0.1:$apiPort" -ForegroundColor DarkGray
Write-Host "网页  http://127.0.0.1:$webPort/rehab.html" -ForegroundColor DarkGray
Write-Host "按回车关闭全部进程..." -ForegroundColor Yellow
Read-Host | Out-Null

foreach ($proc in @($api, $web)) {
    if ($proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "已关闭。" -ForegroundColor Cyan
