"""Gymnasium environments. Registered ids:
  DumeGaze-v0   Layer 1: track a moving target with the head, smoothly and efficiently.
  DumeMood-v0   Layer 2: the same task in a chosen personality (curious, shy, excited, sleepy).
"""
from gymnasium.envs.registration import register

register(id="DumeGaze-v0", entry_point="dume.envs.gaze_env:DumeGazeEnv")
register(id="DumeMood-v0", entry_point="dume.envs.mood_env:DumeMoodEnv")
