@echo off
REM ============================================================================
REM  voiceid - Instalador para Windows
REM  Crea el entorno, instala dependencias y arranca el servidor.
REM ============================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo.
echo ============================================================
echo   voiceid - Verificacion de voz  ^|  instalacion
echo ============================================================
echo.

REM --- 1. Comprobar Python ---------------------------------------------------
echo [1/5] Buscando Python...
set "PY="

py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    set "PY=py -3.12"
    goto :python_ok
)

py --version >nul 2>&1
if not errorlevel 1 (
    for /f "tokens=2 delims= " %%v in ('py --version 2^>^&1') do (
        echo %%v | findstr /b /c:"3.12" >nul
        if not errorlevel 1 (
            set "PY=py"
            goto :python_ok
        )
    )
)

python --version >nul 2>&1
if not errorlevel 1 (
    for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do (
        echo %%v | findstr /b /c:"3.12" >nul
        if not errorlevel 1 (
            set "PY=python"
            goto :python_ok
        )
    )
)

echo.
echo   ERROR: no se encontro Python 3.12.
echo.
echo   Este proyecto necesita Python 3.12 (no 3.13 ni superior).
echo   Descargalo en:  https://www.python.org/downloads/release/python-3129/
echo.
echo   IMPORTANTE al instalarlo: marca la casilla "Add python.exe to PATH".
echo.
pause
exit /b 1

:python_ok
echo   Encontrado: !PY!
!PY! --version

REM --- 1b. Comprobar requisitos (disco, internet, version) --------------------
!PY! scripts\verificar_requisitos.py
if errorlevel 1 (
    echo.
    echo   Corrige lo anterior y vuelve a ejecutar este archivo.
    pause
    exit /b 1
)

REM --- 2. Entorno virtual -----------------------------------------------------
echo.
echo [2/5] Creando entorno virtual (.venv)...
if exist ".venv" (
    echo   Ya existe, se reutiliza.
) else (
    !PY! -m venv .venv
    if errorlevel 1 (
        echo   ERROR: no se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
)

REM --- 3. Dependencias --------------------------------------------------------
echo.
echo [3/5] Instalando dependencias (solo CPU, ~1.5 GB la primera vez)...
echo        Esto puede tardar varios minutos.
.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
REM Se fija primero el torch de CPU. Sin esto, speechbrain arrastra la version
REM con CUDA y el paquete pasa de 1.5 GB a 5.8 GB sin ninguna ventaja.
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
if errorlevel 1 (
    echo   ERROR: no se pudo instalar torch.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt --quiet
if errorlevel 1 (
    echo   ERROR: no se pudieron instalar las dependencias.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m pip install -e . --no-deps --quiet
if errorlevel 1 (
    echo   ERROR: no se pudo instalar el proyecto.
    pause
    exit /b 1
)

REM --- 4. Pesos de los modelos -----------------------------------------------
echo.
echo [4/5] Comprobando pesos de los modelos...
if exist "pretrained_models\spkrec-xvect-voxceleb" (
    echo   x-vector ya descargado.
) else (
    echo   Descargando x-vector (~90 MB) y Whisper (~150 MB)...
    .venv\Scripts\python.exe scripts\descargar_modelos.py
    if errorlevel 1 (
        echo   ERROR: no se pudieron descargar los modelos.
        echo   Comprueba tu conexion a internet.
        pause
        exit /b 1
    )
)

REM --- 5. Arrancar ------------------------------------------------------------
echo.
echo [5/5] Arrancando el servidor...
echo.
echo ------------------------------------------------------------
echo   Abre tu navegador en:  http://127.0.0.1:8000
echo.
echo   Para detenerlo: pulsa Ctrl+C en esta ventana.
echo ------------------------------------------------------------
echo.

start "" http://127.0.0.1:8000
.venv\Scripts\python.exe scripts\serve.py

echo.
echo Servidor detenido.
pause
