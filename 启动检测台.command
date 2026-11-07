#!/bin/zsh
# 交易守望 · 检测台启动脚本（本机 / 局域网演示两用）
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo '未找到项目虚拟环境，请先按 README 安装依赖。'
  read '?按回车退出'
  exit 1
fi

LAN_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo '')

echo '════════════════════════════════════════════════'
echo '  交易守望 · 信用卡异常检测台'
echo '════════════════════════════════════════════════'
echo '  本机访问:   http://localhost:8501'
if [[ -n "$LAN_IP" ]]; then
  echo "  局域网访问: http://${LAN_IP}:8501  （同一 WiFi 的手机/电脑可直接打开）"
fi
echo '  停止服务: 在本窗口按 Ctrl+C'
echo '════════════════════════════════════════════════'
echo '正在启动…浏览器将打开本机页面。'
exec .venv/bin/python -B -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless false
