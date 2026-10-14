"""Core modules for Atratus."""
from core.win_qos import full_speed

# every process that imports the package (the web UI, the radar, the scans and their
# workers) runs on the performance cores: see core/win_qos.py
FULL_SPEED = full_speed()
