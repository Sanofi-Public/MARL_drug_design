"""Environment wrappers that shape molecule-environment observations.

:class:`MoleculeObservationWrapper` flattens the raw molecule encoding and
appends, in this order:

1. optional molecule context (MolCLR before/after delta or a GNN embedding),
2. one closeness-to-target signal per property (1 inside its bounds, falling
   linearly to 0 one half-width outside),
3. a repeat flag (molecule seen before in this episode) and a target flag,
4. the agent index and action of the previous turn, both scaled to [0, 1];
   the values describe the turn before the one that produced the observation,
5. optional goal bounds scaled to plausible property ranges.

It also attaches episode summaries to the info dict when an episode ends.
"""

from time import perf_counter

import gymnasium as gym
import numpy as np


# Plausible value range per property, used to scale goal bounds into [0, 1].
PROPERTY_RANGES = {
    "logp": (-3.0, 7.0),
    "molweight": (100.0, 800.0),
    "tpsa": (0.0, 250.0),
    "qed": (0.0, 1.0),
    "num_rotatable_bonds": (0.0, 15.0),
    "num_aromatic_rings": (0.0, 6.0),
    "fluorine_count": (0.0, 10.0),
    "sa_score": (1.0, 10.0),
    "num_h_donors": (0.0, 10.0),
    "num_h_acceptors": (0.0, 15.0),
    "hERG_pIC50": (0.0, 10.0),
    "logD_74": (-3.0, 7.0),
    "caco2_permeability": (-2.0, 3.0),
    "cyp3a4_pIC50": (0.0, 10.0),
    "hlm_clearance": (0.0, 100.0),
}

# Bounds beyond these magnitudes mean "unconstrained"; they map to sentinels.
_OPEN_BOUND = 1e5
_OPEN_LOWER_FEATURE = -1.0
_OPEN_UPPER_FEATURE = 2.0


def target_closeness(score, lower, upper):
    """1 inside ``[lower, upper]``, linearly down to 0 one half-width outside."""
    if lower <= score <= upper:
        return 1.0
    half_width = (upper - lower) / 2
    overshoot = abs(score - (lower + upper) / 2) - half_width
    scale = half_width if half_width > 0 else 1.0
    return max(0.0, 1.0 - overshoot / scale)


def scaled_goal_bound(value, prop_name, configured_bounds):
    """Map a goal bound into the property's plausible range (sentinels if open).

    Unknown properties use the configured bounds widened by their width on
    each side as the plausible range.
    """
    if value <= -_OPEN_BOUND:
        return _OPEN_LOWER_FEATURE
    if value >= _OPEN_BOUND:
        return _OPEN_UPPER_FEATURE
    if prop_name in PROPERTY_RANGES:
        low, high = PROPERTY_RANGES[prop_name]
    else:
        width = configured_bounds[1] - configured_bounds[0]
        low, high = configured_bounds[0] - width, configured_bounds[1] + width
    span = high - low
    if span <= 0:
        return 0.5
    return (value - low) / span


def _scaled_index(index, count):
    return index / max(1, count - 1) if count > 1 else 0.0


def _wrapped_attr(env, name, default=None):
    try:
        return env.get_wrapper_attr(name)
    except AttributeError:
        return default


class EpisodeStepCap(gym.Wrapper):
    """Ends every episode after exactly ``max_episode_steps`` steps.

    The inner environment's termination flag is ignored; truncation passes
    through unchanged.
    """

    def __init__(self, env, max_episode_steps):
        super().__init__(env)
        if not isinstance(max_episode_steps, (int, np.integer)) or max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be a positive integer, got {max_episode_steps!r}")
        self.max_episode_steps = int(max_episode_steps)
        self.elapsed_steps = None

    def reset(self, **kwargs):
        self.elapsed_steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        if self.elapsed_steps is None:
            raise RuntimeError("Call reset() before step()")
        observation, reward, _, truncated, info = self.env.step(action)
        self.elapsed_steps += 1
        return observation, reward, self.elapsed_steps >= self.max_episode_steps, truncated, info


class MoleculeObservationWrapper(gym.Wrapper):
    """Adds score, flag, previous-turn and context features (see module doc)."""

    def __init__(self, env, use_gnn=False, gnn_model=None, encoder_type="shared_gnn",
                 gnn_checkpoint="", goal_conditioned=False):
        super().__init__(env)
        self.n_agents = _wrapped_attr(env, "n_agents")
        self.prop_bounds = _wrapped_attr(env, "prop_score_bounds")
        self.prop_names = _wrapped_attr(env, "prop_list", [])
        self.goal_conditioned = goal_conditioned
        n_actions = _wrapped_attr(env, "n_actions")
        self.n_actions = n_actions if n_actions is not None else env.action_space.n
        self.encoder_type = encoder_type
        self.context_model = None
        self.context_device = None
        if use_gnn:
            self.context_model = self._load_context_model(gnn_model, gnn_checkpoint)
        self.reset_info = None
        self._previous_turn = (0.0, 0.0)
        self._episode_rewards = np.zeros(self.n_agents)
        self._episode_steps = 0
        self._episode_start = perf_counter()

    def _load_context_model(self, gnn_model, gnn_checkpoint):
        import torch

        self.context_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.encoder_type == "molclr":
            from encoders.molclr_encoder import MolCLREncoder

            model = MolCLREncoder.load(gnn_checkpoint, device=str(self.context_device))
            model.requires_grad_(False)
            return model.eval()
        if gnn_model:
            from encoders.gnn_encoder import SharedGNNEncoder
            from utils.train_utils import load_model

            encoder = SharedGNNEncoder(10, 128, 10).to(self.context_device)
            return load_model(encoder, gnn_model, self.context_device)
        return None

    def _context(self, before_smiles, after_smiles, removed, added):
        if self.encoder_type == "molclr":
            from encoders.molclr_utils import molclr_delta

            return molclr_delta(
                before_smiles, after_smiles, self.context_model, device=str(self.context_device),
            )
        from utils.train_utils import get_outputs

        return get_outputs(
            before_smiles, after_smiles, removed, added, self.context_model, self.context_device,
        )

    def _goal_features(self):
        if not self.goal_conditioned:
            return np.array([], dtype=np.float32)
        active = self.env.get_active_bounds()
        configured = self.prop_bounds if self.prop_bounds is not None else active
        features = []
        for index, bounds in enumerate(active):
            name = self.prop_names[index] if index < len(self.prop_names) else ""
            reference = configured[index] if index < len(configured) else bounds
            features += [
                scaled_goal_bound(bounds[0], name, reference),
                scaled_goal_bound(bounds[1], name, reference),
            ]
        return np.array(features, dtype=np.float32)

    def _observation(self, raw, info, context_args):
        scores = info.get("scores", [0.0] * self.n_agents)
        if self.prop_bounds is not None and scores is not None:
            signals = [
                target_closeness(score, bounds[0], bounds[1])
                for score, bounds in zip(scores, self.prop_bounds)
            ]
        else:
            signals = info["indicators"]
        parts = [np.asarray(raw).flatten()]
        if self.context_model is not None:
            parts.append(np.asarray(self._context(*context_args)).reshape(-1))
        parts += [
            np.array(signals, dtype=np.float32).flatten(),
            np.array([1 if info["current_molecule_count"] > 1 else 0], dtype=np.float32),
            np.array([info["target"]], dtype=np.float32),
            np.array(self._previous_turn, dtype=np.float32),
            self._goal_features(),
        ]
        return np.concatenate(parts)

    def reset(self, **kwargs):
        raw, info = self.env.reset(**kwargs)
        self.reset_info = info["agent_ordering"]
        self._previous_turn = (0.0, 0.0)
        self._episode_rewards = np.zeros(self.n_agents)
        self._episode_steps = 0
        self._episode_start = perf_counter()
        start = info.get("og_smiles")
        no_fragments = [0] * 10
        return self._observation(raw, info, (start, start, no_fragments, no_fragments)), info

    def step(self, action):
        raw, reward, terminated, truncated, info = self.env.step(action)
        agent = info["agent_id"]
        self._episode_rewards[agent] += reward
        self._episode_steps += 1
        if terminated or truncated:
            info["episode_reward"] = self._episode_rewards.copy()
            for index, total in enumerate(self._episode_rewards):
                info[f"agent{index}/episode_reward"] = total
            info["episode_length"] = self._episode_steps
            info["episode_time"] = perf_counter() - self._episode_start
        observation = self._observation(raw, info, (
            info.get("start smiles"), info.get("end smiles"),
            info.get("frag_removed"), info.get("frag_added"),
        ))
        self._previous_turn = (
            _scaled_index(agent, self.n_agents), _scaled_index(info["actions"], self.n_actions),
        )
        return observation, reward, terminated, truncated, info
