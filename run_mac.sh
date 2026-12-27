#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3.11 -m venv .venv; fi
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export TF_USE_LEGACY_KERAS=1
streamlit run app.py
