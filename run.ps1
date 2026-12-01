# Chạy backend FastAPI và giao diện Streamlit cùng lúc (Windows PowerShell)
# Cách dùng:  .\run.ps1
$ErrorActionPreference = "Stop"
$ollama = if ($env:OLLAMA_URL) { $env:OLLAMA_URL } else { "http://localhost:11434" }
try {
    $tags = Invoke-RestMethod "$ollama/api/tags" -TimeoutSec 3
    if (-not ($tags.models.name -contains "qwen2.5:3b")) {
        Write-Warning "Ollama chưa có model qwen2.5:3b. Hãy chạy: ollama pull qwen2.5:3b"
    }
} catch {
    Write-Warning "Không kết nối được Ollama tại $ollama. Hãy mở Ollama hoặc chạy: ollama serve"
}

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "Khởi động backend FastAPI tại http://localhost:8000 (lần đầu có thể mất 1 phút)..."
$backend = Start-Process -FilePath $py -ArgumentList "-m","uvicorn","api:app","--port","8000" -PassThru -NoNewWindow

# Chờ backend sẵn sàng (lần đầu phải tải mô hình embedding)
for ($i = 0; $i -lt 300; $i++) {
    try { Invoke-RestMethod http://localhost:8000/health | Out-Null; break } catch { Start-Sleep -Seconds 2 }
}

Write-Host "Backend sẵn sàng. Mở giao diện tại http://localhost:8501 - tài liệu API: http://localhost:8000/docs"
try {
    & $py -m streamlit run app.py --server.headless true
} finally {
    Write-Host "Dừng backend..."
    Stop-Process -Id $backend.Id -ErrorAction SilentlyContinue
}