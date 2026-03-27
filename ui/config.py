from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

class UISettings:
    API_URL = os.getenv("API_URL", "http://localhost:8000")
    API_KEY = os.getenv("API_KEY", "")
    METRICS_CACHE_TTL = 30
    EVAL_CACHE_TTL = 300
    PROJECT_ROOT = Path(__file__).parent.parent

settings = UISettings()
