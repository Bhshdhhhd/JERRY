"""Layer 2 (planned): DumeMoodEnv.

Extends DumeGazeEnv with a mood input (one-hot: curious, shy, excited, sleepy) appended to the
observation, and a per-mood style reward (dume.envs.rewards.style) added to the Layer 1 reward,
so a single policy tracks the user in visibly different styles.
"""
