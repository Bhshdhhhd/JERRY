"""DUMe: an expressive desk-lamp companion robot trained with reinforcement learning in MuJoCo.

Layers (each adds to the one before):
  1. Gaze tracking          envs.gaze_env       (this release)
  2. Moods / personalities  envs.mood_env       (planned)
  3. Reacting to the user   perception, behavior, runtime   (planned)
  4. Functional lamp task   envs.lamp_task_env  (planned)
"""
from pathlib import Path

__version__ = "0.1.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_XML = REPO_ROOT / "assets" / "mjcf" / "dume.xml"
