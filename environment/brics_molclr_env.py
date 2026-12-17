"""BRICS + MolCLR environment.

An alternative to :class:`FragmentMoleculeEnv` that operates directly on SMILES
strings using BRICS fragment surgery (see :mod:`environment.swap_ops`) and
encodes both molecules and vocabulary fragments with a frozen MolCLR encoder.

State
-----
``self.curr_mol`` is a canonical SMILES string (not a fragment-code array).

Action space
------------
``Discrete(1 + max_positions * V)`` where ``V`` is the fragment vocabulary size
and ``max_positions`` is the padded number of BRICS bonds per molecule.

Observation
-----------
MolCLR-pooled molecule context vector, 300-dim by default. The wrapper
(:class:`independent_marl.env_wrappers.MoleculeObservationWrapper`) appends the standard
privileged features (scores, is_repeat, target, prev_action, goal bounds).

This is the "borrow the pipeline from mpo_plan" path — the swap semantics
mirror :mod:`environment.hybrid_vec_env` from mpo_plan (which we ported as
:mod:`environment.swap_ops`), but the action space is swap-only.
"""
from __future__ import annotations

import random
import numpy as np
import gymnasium as gym
from rdkit import Chem

from environment.base_mol_env import BaseMoleculeEnv
from environment.swap_ops import (
    exact_swap, find_brics_bonds, position_info, fragment_envs,
    frag_key, n_attachment_points,
)
from environment.motif_swap import (
    MAX_MOTIF_DEGREE, assignments, frag_dummies, motif_sites, motif_site_keys,
    motif_swap, nostereo_key,
)
from environment.brics_compat import BRICS_COMPAT
from utils.reward_functions import target_check, differentiable_prop_improvement_reward
from utils.sampling import MoleculeBuffer

# Torch import is deferred to __init__ so import-time cost stays low.


class BricsMolCLREnv(BaseMoleculeEnv):
    """SMILES-native BRICS-swap env with a MolCLR observation.

    Two module-level pieces the config must supply:

    * ``vocab_smiles``: list of BRICS fragment SMILES (from ``brics_vocab.build_brics_vocab``).
    * ``seed_smiles``:  list of starting molecule SMILES (from a ZINC-like corpus).
    """

    def __init__(
        self,
        env_index=None,
        vocab_smiles=None,
        seed_smiles=None,
        max_positions: int = 8,
        molclr_checkpoint: str = "",
        molclr_device: str = "cpu",
        molclr_embed_dim: int = 300,
        exclude_self_swap: bool = True,
        two_point_swap: bool = True,
        max_swap_degree: int = 2,
        # base kwargs (mirrors FragmentMoleculeEnv signature)
        n_agents=1,
        prop_list=['logp'],
        prop_bounds=[[-2, 5]],
        small_reward=-0.1,
        big_reward=0.5,
        repeat_penalty=0.25,
        novelty_reward=0.25,
        multiplier=2.0,
        ep_length=30,
        use_scorer=False,
        scorer=None,
        session=None,
        render_mode='human',
        credit_window=3,
        shared_credit_bonus=0.5,
        shared_credit_mode="deferred",
        shared_credit_scheme="split",
        reward_types=None,
        reward_args=None,
        novelty_mode="local",
        buffer_size=500,
        sampling_type="diversity",
        addition_strategy="stratified",
        min_props_satisfied=1,
        prop_types=None,
        invalid_penalty_mult=1.0,
        terminate_on_invalid=False,
    ):
        if not vocab_smiles:
            raise ValueError("BricsMolCLREnv requires non-empty vocab_smiles")
        if not seed_smiles:
            raise ValueError("BricsMolCLREnv requires non-empty seed_smiles")

        super().__init__(
            env_index=env_index,
            n_agents=n_agents,
            prop_list=prop_list,
            prop_bounds=prop_bounds,
            small_reward=small_reward,
            big_reward=big_reward,
            repeat_penalty=repeat_penalty,
            novelty_reward=novelty_reward,
            multiplier=multiplier,
            ep_length=ep_length,
            use_scorer=use_scorer,
            scorer=scorer,
            session=session,
            render_mode=render_mode,
            credit_window=credit_window,
            shared_credit_bonus=shared_credit_bonus,
            shared_credit_mode=shared_credit_mode,
            shared_credit_scheme=shared_credit_scheme,
            reward_types=reward_types,
            reward_args=reward_args,
            novelty_mode=novelty_mode,
            buffer_size=buffer_size,
            sampling_type=sampling_type,
            addition_strategy=addition_strategy,
            min_props_satisfied=min_props_satisfied,
            prop_types=prop_types,
            invalid_penalty_mult=invalid_penalty_mult,
            terminate_on_invalid=terminate_on_invalid,
        )

        self.vocab = list(vocab_smiles)
        self.V = len(self.vocab)
        self.MAXP = int(max_positions)
        self.n_actions = 1 + self.MAXP * self.V  # 0 = no-op, then (pos, frag) grid
        self.exclude_self_swap = bool(exclude_self_swap)

        # Precompute per-fragment attachment envs and single-vs-multi count.
        # Used by the action mask to reject BRICS-incompatible pairings up front.
        self._frag_envs = [fragment_envs(f) for f in self.vocab]
        self._frag_single_attach = np.array(
            [n_attachment_points(f) == 1 for f in self.vocab], dtype=bool
        )
        # Two-point (linker/core) swaps. Without these, every multi-attachment fragment is
        # legal in zero states and the scaffold can never be touched — only the periphery.
        self.two_point = bool(two_point_swap)
        self.max_swap_degree = max(1, min(int(max_swap_degree), MAX_MOTIF_DEGREE))
        natt = np.array([n_attachment_points(f) for f in self.vocab])
        self._frag_multi = (natt >= 2) & (natt <= self.max_swap_degree)
        if self.two_point:
            self._frag_dummies = [
                frag_dummies(Chem.MolFromSmiles(f)) if self._frag_multi[i] else None
                for i, f in enumerate(self.vocab)
            ]
            self._frag_strip = [
                frag_key(f) if self._frag_multi[i] else None
                for i, f in enumerate(self.vocab)
            ]
            self._frag_strip_ns = [nostereo_key(k) for k in self._frag_strip]
            self._compatd_cache: dict = {}
            self._motif_excl_cache: dict = {}
        # Identity-swap exclusion: group fragments by canonical structure key.
        self._frag_by_key: dict[str, list[int]] = {}
        for i, f in enumerate(self.vocab):
            k = frag_key(f)
            if k is not None:
                self._frag_by_key.setdefault(k, []).append(i)
        # Cache: attachment env label -> (V,) bool mask of compatible vocab entries.
        # Very cheap once populated and reused across all envs / macros in this process.
        self._compat_cache: dict = {}

        # MolCLR encoder (frozen). Loaded once per env instance. Kept CPU by default
        # since the current sweep configs use CPU inference; can be switched via cfg.
        import torch
        from encoders.molclr_encoder import MolCLREncoder
        self._torch = torch
        self._molclr_device = molclr_device
        self._molclr_embed_dim = int(molclr_embed_dim)
        self._encoder = MolCLREncoder.load(molclr_checkpoint, device=molclr_device)
        for p in self._encoder.parameters():
            p.requires_grad_(False)
        self._encoder.eval()

        # Spaces
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._molclr_embed_dim,), dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(self.n_actions)

        # State
        self.frag_removed = None
        self.frag_added = None

        # Buffer of starting SMILES for episode reset.
        self._initialize_buffer(seed_smiles)

    # ────────────────────────────────────────────────────────────────────
    # Abstract-method implementations
    # ────────────────────────────────────────────────────────────────────

    def _initialize_buffer(self, seed_smiles):
        """Buffer holds SMILES strings, not numpy arrays."""
        seed_smiles = list(seed_smiles)
        array_length = min(len(seed_smiles), 20)
        rng = random.Random(self.env_index if self.env_index is not None else None)
        sampled = rng.sample(seed_smiles, array_length)

        # MoleculeBuffer treats items opaquely; fine to store strings.
        self.buffer = MoleculeBuffer(
            np.array(sampled, dtype=object),
            max_size=self.buffer_size,
            sampling_type=self.sampling_type,
        )

    def _get_observation_space(self):
        return self.observation_space

    def _get_action_space(self):
        return self.action_space

    def decode_molecule(self, representation):
        """SMILES → RDKit Mol (or None)."""
        if not representation:
            return None
        return Chem.MolFromSmiles(representation)

    def encode_molecule(self, mol):
        """RDKit Mol → canonical SMILES (the internal representation)."""
        if mol is None:
            return ""
        try:
            return Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return ""

    def _encode_smiles_to_vec(self, smiles: str) -> np.ndarray:
        """MolCLR-pooled molecule context (300-dim) for a single SMILES."""
        import numpy as _np
        from encoders.molclr_utils import smiles_to_batch
        if not smiles:
            return _np.zeros(self._molclr_embed_dim, dtype=_np.float32)
        with self._torch.no_grad():
            batch = smiles_to_batch([smiles], device=self._molclr_device)
            mol, _atom_x, _atom_batch = self._encoder.encode_full(batch)
        return mol[0].detach().cpu().numpy().astype(_np.float32)

    def _make_obs(self, curr_mol):
        """Observation = MolCLR pooled mol embedding."""
        return self._encode_smiles_to_vec(curr_mol or "")

    # ────────────────────────────────────────────────────────────────────
    # Learn-from-failure hook (opt out — mask is exact for BRICS + attach compat)
    # ────────────────────────────────────────────────────────────────────

    def _pre_state_key(self):
        return ()

    def _record_invalid_action(self, pre_state_key, action):
        return

    # ────────────────────────────────────────────────────────────────────
    # Action mask
    # ────────────────────────────────────────────────────────────────────

    def _compat_vec(self, env_label) -> np.ndarray:
        """Boolean (V,) mask of single-attachment vocab entries whose dummy label is compatible."""
        v = self._compat_cache.get(env_label)
        if v is not None:
            return v
        compat = BRICS_COMPAT.get(int(env_label), set())
        out = np.zeros(self.V, dtype=bool)
        for i, envs in enumerate(self._frag_envs):
            # Single-attachment fragments only; motif swaps not supported here.
            if self._frag_single_attach[i] and any(int(e) in compat for e in envs):
                out[i] = True
        self._compat_cache[env_label] = out
        return out

    def _compatd_vec(self, sockets) -> np.ndarray:
        """(V,) mask of multi-attachment fragments that are label-legal at this motif site.

        Keyed on the socket label multiset only, so it caches across molecules. A fragment must
        match the site's degree exactly, so degree-2 and degree-3 sets never compete for a site.
        """
        key = tuple(sorted(int(l) for _a, l in sockets))
        v = self._compatd_cache.get(key)
        if v is None:
            probe = tuple((0, l) for l in key)
            v = np.array(
                [bool(self._frag_multi[i] and assignments(probe, self._frag_dummies[i]))
                 for i in range(self.V)],
                dtype=bool,
            )
            self._compatd_cache[key] = v
        return v

    def _motif_self_excl(self, smiles):
        """Per motif site, a (V,) mask that is False for every identity graft.

        Re-grafting what was just removed returns the parent unchanged, which is a mask-legal
        free no-op a greedy policy collapses onto. Stereo-only key mismatches are settled by
        actually running the graft.
        """
        hit = self._motif_excl_cache.get(smiles)
        if hit is not None:
            return hit
        try:
            canon = Chem.CanonSmiles(smiles)
        except Exception:
            return ()
        out = []
        for p, k in enumerate(motif_site_keys(smiles)):
            if k is None:
                out.append(None)
                continue
            v = np.array([fs != k for fs in self._frag_strip], dtype=bool)
            nk = nostereo_key(k)
            for f in np.nonzero(v)[0]:
                if self._frag_strip_ns[f] == nk and motif_swap(smiles, p, self.vocab[f]) == canon:
                    v[f] = False
            out.append(v)
        out = tuple(out)
        if len(self._motif_excl_cache) < 200_000:
            self._motif_excl_cache[smiles] = out
        return out

    def get_valid_actions(self) -> np.ndarray:
        """Return boolean mask over ``n_actions``. Layout: [no_op, (pos, frag) grid]."""
        M = np.zeros(self.n_actions, dtype=bool)
        M[0] = True  # no-op always legal
        smiles = self.curr_mol or ""
        if not smiles:
            return M
        info = position_info(smiles)[:self.MAXP]
        # Swap block: for each position, admit only fragments compatible with the kept-side env
        # AND (optionally) exclude identity swaps (re-graft the same fragment we would drop).
        for p, (env_label, drop_key) in enumerate(info):
            if env_label is None:
                continue
            base = self._compat_vec(env_label)
            if self.exclude_self_swap:
                base = base.copy()
                for f in self._frag_by_key.get(drop_key, ()):
                    base[f] = False
            # Fill the p-th row of the (MAXP, V) grid; action index = 1 + p*V + f.
            start = 1 + p * self.V
            M[start:start + self.V] = base

        if self.two_point:
            # Motif sites reuse the same (pos, frag) grid; `apply_action` disambiguates on
            # fragment arity, and the single/multi fragment sets are disjoint.
            sites = motif_sites(smiles)[:self.MAXP]
            excl = self._motif_self_excl(smiles) if self.exclude_self_swap else ()
            for p, (_atoms, socks) in enumerate(sites):
                if not (2 <= len(socks) <= self.max_swap_degree):
                    continue
                ok = self._compatd_vec(socks)
                e = excl[p] if p < len(excl) else None
                if e is not None:
                    ok = ok & e
                start = 1 + p * self.V
                M[start:start + self.V] |= ok

        return M

    # ────────────────────────────────────────────────────────────────────
    # Action application
    # ────────────────────────────────────────────────────────────────────

    def apply_action(self, action: int, agent_id: int) -> tuple:
        """Apply a BRICS swap. Returns ``(success, infostr, is_noop)``."""
        # No-op
        if action == 0:
            self.frag_removed = None
            self.frag_added = None
            if self.mol_made:
                return True, "No-op after mol is made", True
            if self.prop_indicator[self.agents[agent_id].number] == 1.0:
                return True, "No-op waiting", True
            return True, "No-op in wrong state", True

        # Decode action → (position, fragment)
        pos = (action - 1) // self.V
        frag_idx = (action - 1) % self.V
        if not (0 <= pos < self.MAXP) or not (0 <= frag_idx < self.V):
            return False, "action out of range", False

        smiles = self.curr_mol or ""
        if not smiles:
            return False, "no current molecule", False

        # Try the swap. A multi-attachment fragment means `pos` indexes a motif site;
        # a single-attachment one means it indexes a BRICS bond.
        try:
            if self.two_point and self._frag_multi[frag_idx]:
                new_smi = motif_swap(smiles, pos, self.vocab[frag_idx])
            else:
                new_smi = exact_swap(smiles, pos, self.vocab[frag_idx])
        except Exception:
            new_smi = None
        if not new_smi:
            self.frag_removed = None
            self.frag_added = None
            return False, "invalid joining", False

        # Track what changed (used by GNN wrappers if any)
        self.frag_removed = None  # BRICS doesn't cleanly extract "the removed frag SMILES"
        self.frag_added = self.vocab[frag_idx]

        self.prev_mol = self.curr_mol
        self.curr_mol = new_smi
        return True, f"Agent {agent_id} swapped pos {pos} → frag {frag_idx}", False

    # ────────────────────────────────────────────────────────────────────
    # Reward evaluation (mirrors FragmentMoleculeEnv path)
    # ────────────────────────────────────────────────────────────────────

    def _evaluate_property_rewards(self, agent_id):
        """Score prev vs. current molecule for the acting agent's property."""
        bounds = self.agents[agent_id].score_bounds
        if bounds[0] <= -1e5 and bounds[1] >= 1e5:
            return 0.0, True  # trivialized
        prev = self.decode_molecule(self.prev_mol)
        curr = self.decode_molecule(self.curr_mol)
        if prev is None or curr is None:
            return -10, False
        prop_index = self.prop_list.index(self.agents[agent_id].eval_prop)
        current_agent = self.agents[agent_id]
        ds_kwargs = {}
        if current_agent.reward_type == "double_sigmoid" and current_agent.reward_args:
            ds_kwargs = {
                "ds_k": current_agent.reward_args.get("k", 0.0),
                "ds_k_left": current_agent.reward_args.get("k_left", 1.0),
                "ds_k_right": current_agent.reward_args.get("k_right", 1.0),
            }
        prop_reward, improved = differentiable_prop_improvement_reward(
            self.rest_session, self.scorer, self.prop_list, prop_index,
            bounds, [prev, curr], self.frag_removed, self.frag_added,
            reward_type=current_agent.reward_type, prop_types=self.prop_types,
            **ds_kwargs,
        )
        return prop_reward, improved

    # ────────────────────────────────────────────────────────────────────
    # Episode reset
    # ────────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_number += 1
        if seed is not None:
            self._rng = random.Random(seed)
        idx = self.buffer.sample_index(self._rng)
        # buffer holds numpy object array; item is a python str
        raw = self.buffer.get(idx)
        self.curr_mol = str(raw) if not isinstance(raw, str) else raw
        self.prev_mol = None
        self.current_step = 0
        self.frag_removed = None
        self.frag_added = None
        self.mol_made = False
        self.target_dict = {}
        self.non_target_dict = {}
        self.target_count = {}
        self.non_target_count = {}
        self.local_target_smiles = {}
        self.local_non_target_smiles = {}
        # Episode-level per-agent rewards / trackers reset
        for a in self.agents:
            a.rewards = 0.0
            a.deferred_bonus = 0.0
        self.improvement_history = []
        self.participation_history = []
        self.starting_agent = self.episode_number % self.n_agents
        self.agent_ordering = list(range(self.starting_agent, self.n_agents)) + \
                              list(range(self.starting_agent))
        # First target check on the seed
        _, scores, _ = target_check(
            self.rest_session, self.scorer, self.prop_list,
            self.get_active_bounds(), self.decode_molecule(self.curr_mol),
            prop_types=self.prop_types,
        )
        self.prop_indicator = [
            float(self._in_bounds(scores[i], self.agents[i].score_bounds))
            for i in range(self.n_agents)
        ]
        obs = self._make_obs(self.curr_mol)
        info = {
            "env_index": self.env_index,
            "agent_id": self.starting_agent,
            "agent_ordering": self.agent_ordering,
            "og_smiles": self.curr_mol,
            "current_molecule_count": 1,
            "scores": scores,
            "indicators": self.prop_indicator,
            "target": self.mol_made,
        }
        return obs, info

    def _build_info_dict(
        self, current_agent, action, start_smiles, end_smiles, count,
        no_op_reward, base_reward, invalid_penalty, target_bonus,
        repeat_penalty, novelty_reward, deferred_bonus_collected,
        shared_credit_info, total_reward, is_noop, is_invalid,
        is_prop_improved, scores, mpo_score, infostr
    ):
        """Build info dict with BRICS-specific fields."""
        info = super()._build_info_dict(
            current_agent, action, start_smiles, end_smiles, count,
            no_op_reward, base_reward, invalid_penalty, target_bonus,
            repeat_penalty, novelty_reward, deferred_bonus_collected,
            shared_credit_info, total_reward, is_noop, is_invalid,
            is_prop_improved, scores, mpo_score, infostr
        )
        info['frag_added'] = self.frag_added
        info['frag_removed'] = self.frag_removed
        return info

    @staticmethod
    def _in_bounds(score, bounds):
        lo, hi = bounds
        return (score is not None) and (lo <= score <= hi)
