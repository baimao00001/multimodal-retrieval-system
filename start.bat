@echo off
echo ============================================
echo 智能信息检索系统 - 快速启动
echo ============================================
echo.

echo [1/3] 检查Python环境...
python --version
if errorlevel 1 (
    echo 错误: 未找到Python，请先安装Python 3.9+
    pause
    exit /b 1
)

echo.
echo [2/3] 安装依赖...
pip install -r requirements.txt -q

echo.
echo [3/3] 初始化数据与索引...
python init_system.py

echo.
echo ============================================
echo 初始化完成！
echo ============================================
echo.
echo 启动Web界面...
streamlit run app.py
