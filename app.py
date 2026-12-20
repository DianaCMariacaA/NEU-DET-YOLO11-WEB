
import json
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw


# ==================================================
# 1. CONFIGURACIÓN
# ==================================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models/yolo11n/best.pt"

METRICS_FILE = (
    BASE_DIR / "data/results/test_metrics_comparison.json"
)

CLASS_FILE = (
    BASE_DIR / "data/results/YOLO11n_test_per_class.csv"
)

CONFUSION_FILE = (
    BASE_DIR / "assets/YOLO11n_confusion_matrix.png"
)

TRAINING_FILE = (
    BASE_DIR / "data/results/training_summary.json"
)