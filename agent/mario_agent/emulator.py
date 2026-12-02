"""Puente al emulador: adapta el entorno antiguo (gym / nes-py) a la API de gymnasium.

Solo se necesita para JUGAR con el emulador; agent.py no depende de gym ni de nes-py.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gym_super_mario_bros import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace


class LegacyNESToGymnasium(gym.Env):
    """Puente: adapta el entorno antiguo (API gym/nes-py) a la API de gymnasium.

    Antigua: reset() -> obs ; step() -> (obs, reward, done, info)
    Nueva:   reset() -> (obs, info) ; step() -> (obs, reward, terminated, truncated, info)
    """

    metadata = {"render_modes": [], "render_fps": 60}

    def __init__(self, actions=SIMPLE_MOVEMENT, rom_mode="vanilla", target=(1, 1)):
        super().__init__()
        # Se crea directo (sin gym.make) para evitar el TimeLimit de gym 0.26.
        raw = SuperMarioBrosEnv(rom_mode=rom_mode, lost_levels=False, target=target)
        self._env = JoypadSpace(raw, actions)
        self.action_space = spaces.Discrete(len(actions))
        self.observation_space = spaces.Box(0, 255, (240, 256, 3), np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self._env.reset()
        return np.array(obs, copy=True), {}

    def step(self, action):
        obs, reward, done, info = self._env.step(int(action))
        # copy: por seguridad, para no depender de un buffer interno reutilizado.
        # 'done' del juego = fin de episodio natural (muerte o bandera) -> terminated.
        return np.array(obs, copy=True), float(reward), bool(done), False, info

    def close(self):
        self._env.close()
