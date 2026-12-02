"""Wrappers de entrenamiento: repetir la accion, limite de fotogramas, gris 84x84, pila de 4 y escala de recompensa.

El puente al emulador (LegacyNESToGymnasium) esta en agent/mario_agent/emulator.py y el preprocesado
(preprocess_frame) en agent/mario_agent/preprocess.py: se comparten con el agente para que el
preprocesamiento sea identico en entrenamiento y en ejecucion.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mario_agent.preprocess import preprocess_frame


class SkipFrame(gym.Wrapper):
    """Repite la acción 'skip' fotogramas y suma recompensas. Cuenta fotogramas reales."""

    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip
        self._emu_frames = 0

    def reset(self, **kwargs):
        self._emu_frames = 0
        obs, info = self.env.reset(**kwargs)
        info["frames"] = 0
        return obs, info

    def step(self, action):
        total = 0.0
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += reward
            self._emu_frames += 1
            if terminated or truncated:
                break
        info["frames"] = self._emu_frames
        return obs, total, terminated, truncated, info


class MaxFrames(gym.Wrapper):
    """Trunca el episodio al llegar a 'max_frames' fotogramas (PROVISIONAL: lo fija el anexo)."""

    def __init__(self, env, max_frames=8000):
        super().__init__(env)
        self.max_frames = max_frames

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not terminated and info.get("frames", 0) >= self.max_frames:
            truncated = True
        return obs, reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """Escala de grises + reducción a size x size. Salida: (size, size, 1) uint8."""

    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = spaces.Box(0, 255, (size, size, 1), np.uint8)

    def observation(self, obs):
        return preprocess_frame(obs, self.size)[:, :, None]


class FrameStack(gym.Wrapper):
    """Apila los últimos n fotogramas en el último eje. Salida: (H, W, n) uint8.

    Al reiniciar se rellena repitiendo el primer fotograma.
    """

    def __init__(self, env, n=4):
        super().__init__(env)
        self.n = n
        self._buffer = deque(maxlen=n)
        h, w, c = env.observation_space.shape
        self.observation_space = spaces.Box(0, 255, (h, w, c * n), np.uint8)

    def _stacked(self):
        return np.concatenate(list(self._buffer), axis=-1)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n):
            self._buffer.append(obs)
        return self._stacked(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._buffer.append(obs)
        return self._stacked(), reward, terminated, truncated, info


class RewardScale(gym.RewardWrapper):
    """Multiplica la recompensa por una constante. SOLO entrenamiento (el agente no usa la recompensa)."""

    def __init__(self, env, scale=1.0):
        super().__init__(env)
        self.scale = float(scale)

    def reward(self, reward):
        return reward * self.scale
