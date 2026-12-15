"""JERRY (Just Evolving, Rewiring and Recognising You): an expressive desk-lamp companion robot
whose motor control is learned with reinforcement learning in MuJoCo.

Layers (each adds to the one before):
  1. Gaze tracking            envs.gaze_env                    done
  2. Moods                    envs.mood_env, envs.rewards.style done for awake, curious, sleepy
  3. Reacting to the user     behavior, runtime, perception     started (sleep/wake, scan + workspace map)
  4. Functional lamp task     envs.lamp_task_env               planned
Baseline: controllers.jacobian (a non-learned look-at controller) for comparison with the policies.
"""
from pathlib import Path

__version__ = "0.5.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_XML = REPO_ROOT / "assets" / "mjcf" / "jerry.xml"
MODELS_DIR = REPO_ROOT / "models"
