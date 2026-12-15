"""Write a compressed copy of the trained models for deployment.

The original uber_models.joblib is not changed.
"""
import time
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent
source = BASE_DIR / "uber_models.joblib"
target = BASE_DIR / "uber_models_compressed.joblib"

start = time.time()
data = joblib.load(source)
load_seconds = time.time() - start

start = time.time()
joblib.dump(data, target, compress=3)
dump_seconds = time.time() - start

size_mb = target.stat().st_size / (1024 * 1024)
print(f"keys: {list(data.keys())}")
print(f"original load: {load_seconds:.1f}s")
print(f"compressed write: {dump_seconds:.1f}s, size: {size_mb:.1f} MB")
