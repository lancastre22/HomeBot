from typing import Any, Dict, Tuple, Union
from types import ModuleType
import numpy as np
import jax.numpy as jnp
from loco_mujoco.core.reward.base import Reward
from mujoco import MjData, MjModel
from mujoco.mjx import Data, Model

class SurvivalReward(Reward):
    """
    Reward function that gives a positive reward for surviving and a penalty for falling.
    """
    def __init__(self, env: Any, survival_reward: float = 1.0, failure_penalty: float = -100.0, **kwargs):
        """
        Initialize the reward function.

        Args:
            env (Any): The environment instance.
            survival_reward (float): Reward for surviving (not falling).
            failure_penalty (float): Penalty for falling (absorbing state).
            **kwargs (Any): Additional keyword arguments.
        """
        super().__init__(env, **kwargs)
        self.survival_reward = survival_reward
        self.failure_penalty = failure_penalty

    def __call__(self,
                 state: Union[np.ndarray, jnp.ndarray],
                 action: Union[np.ndarray, jnp.ndarray],
                 next_state: Union[np.ndarray, jnp.ndarray],
                 absorbing: bool,
                 info: Dict[str, Any],
                 env: Any,
                 model: Union[MjModel, Model],
                 data: Union[MjData, Data],
                 carry: Any,
                 backend: ModuleType) -> Tuple[float, Any]:
        """
        Compute the reward.

        Args:
            state (Union[np.ndarray, jnp.ndarray]): Last state.
            action (Union[np.ndarray, jnp.ndarray]): Applied action.
            next_state (Union[np.ndarray, jnp.ndarray]): Current state.
            absorbing (bool): Whether the state is absorbing.
            info (Dict[str, Any]): Additional information.
            env (Any): The environment instance.
            model (Union[MjModel, Model]): The simulation model.
            data (Union[MjData, Data]): The simulation data.
            carry (Any): Additional carry.
            backend (ModuleType): Backend module used for computation (either numpy or jax.numpy).

        Returns:
            Tuple[float, Any]: The reward for the current transition and the updated carry.
        """
        if absorbing:
            return self.failure_penalty, carry
        else:
            return self.survival_reward, carry
