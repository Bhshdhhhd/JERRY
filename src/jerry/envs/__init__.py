"""Gymnasium environments. Registered ids:
  JerryGaze-v0   Layer 1: track a moving target with the head, smoothly and efficiently.
  JerryMood-v0   Layer 2: the same task in a chosen mood (awake, curious, sleepy; shy and excited defined).
The old ids DumeGaze-v0 / DumeMood-v0 (from before the project was renamed) are kept as aliases,
so configs of older training runs still load.
"""
from gymnasium.envs.registration import register

register(id="JerryGaze-v0", entry_point="jerry.envs.gaze_env:JerryGazeEnv")
register(id="JerryMood-v0", entry_point="jerry.envs.mood_env:JerryMoodEnv")
register(id="DumeGaze-v0", entry_point="jerry.envs.gaze_env:JerryGazeEnv")
register(id="DumeMood-v0", entry_point="jerry.envs.mood_env:JerryMoodEnv")
