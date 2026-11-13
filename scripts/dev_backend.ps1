# Поднимает бэкенд в Docker для локальной разработки.
#
#   .\scripts\dev_backend.ps1            с настоящей моделью, ключ берется из .env
#   .\scripts\dev_backend.ps1 -Mock      без ключей, вместо модели заглушка
#   .\scripts\dev_backend.ps1 -Pull      сначала git pull
#   .\scripts\dev_backend.ps1 -Logs      показать логи бэкенда
#   .\scripts\dev_backend.ps1 -Stop      остановить
#
# Код из submission/ и backend/ монтируется в контейнер, после git pull пересборка не нужна.

param(
    [switch]$Mock,
    [switch]$Pull,
    [switch]$Logs,
    [switch]$Stop
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$files = @("-f", "compose.yaml", "-f", "compose.dev.yaml")
if ($Mock) { $files += @("-f", "compose.mock.yaml") }

docker info 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker не запущен. Откройте Docker Desktop и повторите." -ForegroundColor Red
    exit 1
}

if ($Stop) {
    # файл с заглушкой подключаем всегда, иначе ее контейнер останется висеть
    docker compose -f compose.yaml -f compose.dev.yaml -f compose.mock.yaml down
    exit $LASTEXITCODE
}

if ($Logs) {
    docker compose @files logs -f --tail 50 app
    exit $LASTEXITCODE
}

if ($Pull) {
    git pull --ff-only
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    if (-not $Mock) {
        Write-Host "Создан .env из шаблона. Впишите в него LLM_BASE_URL и LLM_API_KEY" -ForegroundColor Yellow
        Write-Host "или запустите с ключом -Mock, чтобы работать без модели." -ForegroundColor Yellow
    }
}

docker compose @files up --build -d --remove-orphans
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Жду запуска бэкенда..."
$health = $null
foreach ($i in 1..30) {
    try {
        $health = Invoke-RestMethod "http://localhost:8000/api/health" -TimeoutSec 3
        break
    } catch {
        Start-Sleep -Seconds 2
    }
}

if (-not $health) {
    Write-Host "Бэкенд не ответил за минуту. Логи: .\scripts\dev_backend.ps1 -Logs" -ForegroundColor Red
    exit 1
}

$model = if ($health.llm) { $health.model } else { "не подключена, работает только поиск" }
Write-Host "Бэкенд готов: http://localhost:8000" -ForegroundColor Green
Write-Host "Документов: $($health.documents), модель: $model"
Write-Host "Фронтенд: npm --prefix frontend run dev  ->  http://localhost:5173"
