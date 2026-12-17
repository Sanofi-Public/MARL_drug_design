"""Advantage actor-critic learners for turn-based multi-agent molecule editing.

Each agent owns a policy that sees only its own observation. Values come from

* :class:`IndependentActorCritic` - one value network per agent on that
  agent's observation, or
* :class:`CentralCriticActorCritic` - value networks on the concatenation of
  all agents' observations, either one per agent (``"per_agent"``) or a
  single network shared by all agents (``"shared"``).

Per agent the minimised objective is

    mean(-log pi(a|s) * stopgrad(G - V)) + c_v * mean((G - V)^2) - c_e * H(pi)

summed over agents and optimised jointly with Adam. ``G`` are n-step returns
bootstrapped from slowly tracking copies of the value networks.

Batch layout (lists hold one tensor per agent):
    obs          (steps + 1, envs, obs_dim)
    act, rew     (steps, envs, 1)
    done_mask    (steps + 1, envs, 1), 0 after a finished episode, else 1
    hiddens      (steps + 1, envs, memory) or None
    action_masks (steps, envs, n_actions), True where legal
"""

import os

import torch
from torch import nn

from independent_marl.checkpoints import (
    CHECKPOINT_FILE, read_checkpoint, read_pretrained_indices, write_checkpoint,
)
from independent_marl.networks import (
    FragmentTokenEmbedding, PolicyNetwork, ValueNetwork, action_distribution,
)


torch.set_num_threads(1)


def blend_into(target, source, weight):
    """Move ``target`` parameters towards ``source`` by ``weight`` (1 = copy)."""
    with torch.no_grad():
        for slow, fast in zip(target.parameters(), source.parameters()):
            slow.copy_(slow * (1.0 - weight) + fast * weight)


class _ActorCriticLearner:
    """Shared machinery; subclasses decide how value networks see the agents."""

    def __init__(self, settings, **_unused):
        self.settings = settings
        self.n_agents = settings["n_agents"]
        self.device = settings["model_device"]
        self.lr = settings["lr"]
        self.gamma = settings["gamma"]
        self.tau = settings["tau"]
        self.entropy_coef = settings["entropy_coef"]
        self.value_loss_coef = settings["value_loss_coef"]
        self.max_grad_norm = settings.get("max_grad_norm")
        self.standardise_rewards = settings.get("standardise_rewards", False)
        self.recurrent = settings["recurrent"]
        self.train_with_memory = settings.get("model_recurrent", self.recurrent)
        self.greedy_evaluation = settings.get("greedy_evaluation", False)
        # Trailing observation features that only value networks may see.
        self.privileged_dim = settings.get("privileged_dim", 0)

        embedding = settings.get("fragment_embedding") or {}
        if embedding.get("use", False):
            self.embedding = FragmentTokenEmbedding(
                embedding["max_frags"], embedding["enc_bits"], embedding["embed_dim"],
            ).to(self.device)
        else:
            self.embedding = None

        self.policies = [
            PolicyNetwork(
                settings["actor_dim"], space.n, settings["actor"],
                settings["activation"], self.recurrent,
            ).to(self.device)
            for space in settings["action_space"]
        ]
        self.value_nets = self._build_value_nets()
        # Built (not copied) so that seeding consumes the same random draws as before.
        self.value_targets = self._build_value_nets()
        for slow, fast in zip(self.value_targets, self.value_nets):
            blend_into(slow, fast, 1.0)
            slow.requires_grad_(False)
        self.optimiser = torch.optim.Adam(self.parameters, self.lr)

    # ── structure ───────────────────────────────────────────────────

    def _build_value_nets(self):
        return [
            ValueNetwork(
                self.settings["critic_dim"], self.settings["critic"], self.settings["activation"],
            ).to(self.device)
            for _ in range(self._value_net_count())
        ]

    def _value_net_count(self):
        raise NotImplementedError

    def _parameter_blocks(self):
        """``(owner, module)`` pairs in optimiser order; owner None = shared."""
        raise NotImplementedError

    def _network_names(self):
        names = {f"policy_{k + 1}": policy for k, policy in enumerate(self.policies)}
        names.update(self._value_names())
        if self.embedding is not None:
            names["embedding"] = self.embedding
        return names

    def _value_names(self):
        return {f"value_{k + 1}": net for k, net in enumerate(self.value_nets)}

    @property
    def parameters(self):
        return [p for _, module in self._parameter_blocks() for p in module.parameters()]

    def hidden_dims(self):
        return [policy.memory_size for policy in self.policies]

    # ── observations ───────────────────────────────────────────────

    def _embed(self, observations):
        if self.embedding is None:
            return observations
        split = self.embedding.input_size
        return torch.cat(
            [self.embedding(observations[..., :split]), observations[..., split:]], dim=-1,
        )

    def _policy_view(self, embedded):
        return embedded[..., :-self.privileged_dim] if self.privileged_dim > 0 else embedded

    def _value_inputs(self, embedded):
        """Per-agent value-network inputs from per-agent embedded observations."""
        raise NotImplementedError

    def _value_for(self, agent, networks, inputs):
        raise NotImplementedError

    # ── acting ─────────────────────────────────────────────────────

    def act(self, obss, hiddenss, agent_id, evaluation=False, action_mask=None):
        """Sample actions ``(envs, 1)`` for ``agent_id``; returns new memory too."""
        inputs = self._policy_view(self._embed(obss))
        with torch.no_grad():
            logits, memory = self.policies[agent_id](inputs, hiddenss)
            policy = action_distribution(logits, action_mask)
            if evaluation and self.greedy_evaluation:
                chosen = policy.probs.argmax(dim=-1)
            else:
                chosen = policy.sample()
        return chosen.unsqueeze(-1), memory

    def act_tuple(self, obss, hiddenss, agent_id_tuple, evaluation=False):
        chosen = [
            self.act(obss[k], hiddenss[k], agent, evaluation)
            for k, agent in enumerate(agent_id_tuple)
        ]
        return [c[0] for c in chosen], [c[1] for c in chosen]

    # ── learning ───────────────────────────────────────────────────

    def _n_step_returns(self, final_obs, rewards, continues):
        """Discounted returns ``(agents, steps, envs, 1)``.

        The continuation flag applied at step ``t`` is ``continues[t]``, i.e.
        the flag recorded before that step was taken.
        """
        with torch.no_grad():
            inputs = self._value_inputs([self._embed(obs) for obs in final_obs])
            bootstrap = torch.stack([
                self._value_for(agent, self.value_targets, inputs)
                for agent in range(self.n_agents)
            ])
        rewards = torch.stack(list(rewards))
        continues = torch.stack(list(continues))
        horizon = rewards.shape[1]
        running = bootstrap
        returns = [None] * horizon
        for step in reversed(range(horizon)):
            running = rewards[:, step] + self.gamma * running * continues[:, step]
            returns[step] = running
        return torch.stack(returns, dim=1)

    def _policy_terms(self, agent, observations, memory, actions, legal):
        logits, _ = self.policies[agent](observations, memory)
        policy = action_distribution(logits, legal)
        log_probs = policy.log_prob(actions.squeeze(-1)).unsqueeze(-1)
        return log_probs, policy.entropy().mean()

    def update(self, obs, act, rew, done_mask, hiddens, action_masks=None):
        """One gradient step on a rollout; returns per-agent loss statistics."""
        if self.standardise_rewards:
            rew = [(r - r.mean()) / (r.std() + 1e-5) for r in rew]
        returns = self._n_step_returns([o[-1] for o in obs], rew, done_mask)

        self.optimiser.zero_grad()
        embedded = [self._embed(o[:-1]) for o in obs]
        value_inputs = self._value_inputs(embedded)
        shared_values = self._shared_rollout_values(value_inputs)
        objective = 0
        statistics = {}
        for agent in range(self.n_agents):
            if shared_values is None:
                values = self._value_for(agent, self.value_nets, value_inputs)
            else:
                values = shared_values
            log_probs, entropy = self._policy_terms(
                agent,
                self._policy_view(embedded[agent]),
                hiddens[agent][:-1] if self.train_with_memory else None,
                act[agent],
                action_masks[agent] if action_masks is not None else None,
            )
            advantage = returns[agent] - values
            value_loss = advantage.pow(2).mean()
            policy_loss = -(advantage.detach() * log_probs).mean()
            objective += (
                policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            )
            statistics[f"agent_{agent + 1}/actor_loss"] = policy_loss.item()
            statistics[f"agent_{agent + 1}/value_loss"] = value_loss.item()
            statistics[f"agent_{agent + 1}/entropy"] = entropy.item()

        objective.backward()
        if self.max_grad_norm:
            nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm)
        self.optimiser.step()
        for slow, fast in zip(self.value_targets, self.value_nets):
            blend_into(slow, fast, self.tau)
        return statistics

    def _shared_rollout_values(self, value_inputs):
        return None

    # ── optimiser and persistence ──────────────────────────────────

    def reinitialize_optimizer(self, lr=None, pretrained_indices=None,
                               new_agent_lr_multiplier=5.0):
        """Fresh Adam state; agents absent from ``pretrained_indices`` learn faster."""
        if lr is not None:
            self.lr = lr
        if pretrained_indices is not None and len(pretrained_indices) < len(self.policies):
            pretrained, fresh = [], []
            for owner, module in self._parameter_blocks():
                group = pretrained if owner is None or owner in pretrained_indices else fresh
                group.extend(module.parameters())
            self.optimiser = torch.optim.Adam([
                {"params": pretrained, "lr": self.lr},
                {"params": fresh, "lr": self.lr * new_agent_lr_multiplier},
            ])
            print(f"  Pretrained agents {pretrained_indices}: lr={self.lr}")
            print(f"  New agents: lr={self.lr * new_agent_lr_multiplier}")
        else:
            self.optimiser = torch.optim.Adam(self.parameters, self.lr)

    def save(self, path):
        write_checkpoint(
            os.path.join(path, CHECKPOINT_FILE),
            {name: module.state_dict() for name, module in self._network_names().items()},
            self.optimiser.state_dict(),
        )

    def restore(self, path, reset_optimizer=True, new_agent_lr_multiplier=5.0):
        """Load weights from ``path/models.pt`` (current or legacy layout).

        With ``reset_optimizer`` the Adam state is rebuilt, using a composite
        checkpoint's pretrained-agent list for differential learning rates.
        """
        networks, optimiser_state = read_checkpoint(
            os.path.join(path, CHECKPOINT_FILE), map_location=self.device,
        )
        for name, module in self._network_names().items():
            if name not in networks:
                print(f"{name} not found in {path}")
                continue
            module.load_state_dict(networks[name])
        if not reset_optimizer and optimiser_state is not None:
            self.optimiser.load_state_dict(optimiser_state)
        for slow, fast in zip(self.value_targets, self.value_nets):
            blend_into(slow, fast, 1.0)

        pretrained_indices = read_pretrained_indices(path)
        if pretrained_indices:
            print(f"Loaded composite model metadata: pretrained agents = {pretrained_indices}")
        if reset_optimizer:
            self.reinitialize_optimizer(
                pretrained_indices=pretrained_indices,
                new_agent_lr_multiplier=new_agent_lr_multiplier,
            )
            print(f"Optimizer reinitialized with base lr={self.lr}")


class IndependentActorCritic(_ActorCriticLearner):
    """Each agent has its own value network on its own observation."""

    def _value_net_count(self):
        return len(self.settings["observation_space"])

    def _parameter_blocks(self):
        blocks = []
        for agent, (policy, value) in enumerate(zip(self.policies, self.value_nets)):
            blocks += [(agent, policy), (agent, value)]
        if self.embedding is not None:
            blocks.append((None, self.embedding))
        return blocks

    def _value_inputs(self, embedded):
        return embedded

    def _value_for(self, agent, networks, inputs):
        return networks[agent](inputs[agent])


class CentralCriticActorCritic(_ActorCriticLearner):
    """Value networks see all agents' observations concatenated."""

    def __init__(self, settings, **unused):
        self.critic_mode = settings.get("centralized_critic_mode", "per_agent")
        if self.critic_mode not in ("per_agent", "shared"):
            raise ValueError(
                "centralized_critic_mode must be 'per_agent' or 'shared'; "
                f"got {self.critic_mode!r}"
            )
        super().__init__(settings, **unused)

    @property
    def shares_value(self):
        return self.critic_mode == "shared"

    def _value_net_count(self):
        return 1 if self.shares_value else self.n_agents

    def _parameter_blocks(self):
        blocks = [(agent, policy) for agent, policy in enumerate(self.policies)]
        if self.shares_value:
            blocks.append((None, self.value_nets[0]))
        else:
            blocks += [(agent, value) for agent, value in enumerate(self.value_nets)]
        if self.embedding is not None:
            blocks.append((None, self.embedding))
        return blocks

    def _value_names(self):
        if self.shares_value:
            return {"value": self.value_nets[0]}
        return super()._value_names()

    def _value_inputs(self, embedded):
        return torch.cat(embedded, dim=-1)

    def _value_for(self, agent, networks, inputs):
        return networks[0 if self.shares_value else agent](inputs)

    def _shared_rollout_values(self, value_inputs):
        return self.value_nets[0](value_inputs) if self.shares_value else None


def build_learner(settings):
    """Learner selected by ``settings['centralized_critic']``."""
    if settings.get("centralized_critic", False):
        return CentralCriticActorCritic(settings)
    return IndependentActorCritic(settings)
