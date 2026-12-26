@echo off
setlocal
set "PROJECT_DIR=%~dp0"
set "MLFLOW_PYTHON=%PROJECT_DIR%.venv-mlflow\Scripts\python.exe"

if not exist "%MLFLOW_PYTHON%" (
    echo Creating the local MLflow environment...
    py -3 -m venv "%PROJECT_DIR%.venv-mlflow"
    if errorlevel 1 exit /b 1
)

"%MLFLOW_PYTHON%" -c "import mlflow, dotenv, importlib.util; assert importlib.util.find_spec('kaggle')" >nul 2>&1
if errorlevel 1 (
    echo Installing MLflow and Kaggle CLI. This may take a few minutes...
    "%MLFLOW_PYTHON%" -m pip install "mlflow>=2.21,<4" "kaggle>=1.7,<2" "python-dotenv>=1,<2"
    if errorlevel 1 exit /b 1
)

pushd "%PROJECT_DIR%" || exit /b 1
"%MLFLOW_PYTHON%" -m src.mlflow_local %*
set "MLFLOW_EXIT=%errorlevel%"
popd
exit /b %MLFLOW_EXIT%
