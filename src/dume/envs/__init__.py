"""Gymnasium environments. Registered ids:
  DumeGaze-v0   Layer 1: track a moving target with the head, smoothly and efficiently.
"""
from gymnasium.envs.registration import register

register(id="DumeGaze-v0", entry_point="dume.envs.gaze_env:DumeGazeEnv")
