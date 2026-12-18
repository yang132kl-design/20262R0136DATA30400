#!/usr/bin/env bash
set -e

echo "[1/2] Installing dependencies..."
pip install -r requirements.txt

echo "[2/2] Running training and hybrid retrieval pipeline..."
python main.py

echo "Submission file saved to project_release/2022340032_final.csv"