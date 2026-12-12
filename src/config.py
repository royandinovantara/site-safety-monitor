import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://safety:safety@localhost:5432/safety")
API_URL = os.getenv("API_URL", "http://localhost:8000")
SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", "snapshots")
CAMERA_ID = os.getenv("CAMERA_ID", "cam-01")
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "0")
MODEL_PATH = os.getenv("MODEL_PATH", "models/best.pt")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.4"))
VIOLATION_COOLDOWN_SEC = int(os.getenv("VIOLATION_COOLDOWN_SEC", "10"))
MATERIAL_LOG_INTERVAL_SEC = int(os.getenv("MATERIAL_LOG_INTERVAL_SEC", "30"))
