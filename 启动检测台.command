#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo '未找到项目虚拟环境，请先按 README 安装依赖。'
  read '?按回车退出'
  exit 1
fi
echo '正在启动交易守望。浏览器将打开本地检测台；结束时在此窗口按 Ctrl+C。'
exec .venv/bin/python -B -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
