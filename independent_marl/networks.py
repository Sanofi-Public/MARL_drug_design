"""Policy and value networks used by the actor-critic learners.

Every linear layer receives an orthogonal weight matrix (gain sqrt(2)) and a
zero bias as soon as it is created. Layers are created in forward order, so a
fixed torch seed always yields the same parameters.
"""

import math

import torch
from torch import nn
from torch.distributions import Categorical


_NONLINEARITIES = {"relu": nn.ReLU, "tanh": nn.Tanh}


def nonlinearity(name):
    if name not in _NONLINEARITIES:
        raise ValueError(f"Unknown activation option {name}!")
    return _NONLINEARITIES[name]


def orthogonal_linear(fan_in, fan_out):
    layer = nn.Linear(fan_in, fan_out)
    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
    nn.init.zeros_(layer.bias)
    return layer


def feedforward(sizes, activation, activate_output=False):
    """Linear layers through ``sizes`` with a nonlinearity between each pair."""
    if len(sizes) < 2:
        raise ValueError("A feedforward block needs an input and at least one output size")
    act = nonlinearity(activation)
    blocks = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        if blocks:
            blocks.append(act())
        blocks.append(orthogonal_linear(fan_in, fan_out))
    if activate_output:
        blocks.append(act())
    return nn.Sequential(*blocks)


def action_distribution(logits, legal=None):
    """Categorical policy; illegal actions get zero probability.

    A row whose mask has no legal entry is left unmasked so sampling stays
    defined (the environment then handles the invalid choice itself).
    """
    if legal is None:
        return Categorical(logits=logits)
    legal = legal.to(device=logits.device, dtype=torch.bool).reshape(logits.shape)
    legal = legal | ~legal.any(dim=-1, keepdim=True)
    return Categorical(logits=logits.masked_fill(~legal, float("-inf")))


def _widths(hidden_sizes):
    widths = [hidden_sizes] if isinstance(hidden_sizes, int) else list(hidden_sizes)
    if not widths or min(widths) < 1:
        raise ValueError(f"Hidden sizes must be positive, got {hidden_sizes!r}")
    return widths


class PolicyNetwork(nn.Module):
    """Maps an observation (and optional GRU memory) to action logits.

    Recurrent with several widths: dense(w0) -> GRUCell(w0) -> dense(w1..) -> logits.
    Recurrent with one width:      GRUCell(w0) -> dense(w0) -> logits.
    Feedforward:                   dense(widths) -> logits.
    """

    def __init__(self, input_size, n_actions, hidden_sizes, activation, recurrent):
        super().__init__()
        widths = _widths(hidden_sizes)
        self.n_actions = n_actions
        self.recurrent = bool(recurrent)
        self.features = None
        self.memory = None
        if not self.recurrent:
            self.memory_size = 1
            self.logits = feedforward([input_size, *widths, n_actions], activation)
            return
        self.memory_size = widths[0]
        if len(widths) > 1:
            self.features = feedforward([input_size, widths[0]], activation, activate_output=True)
            self.memory = nn.GRUCell(widths[0], widths[0])
            self.logits = feedforward([widths[0], *widths[1:], n_actions], activation)
        else:
            self.memory = nn.GRUCell(input_size, widths[0])
            self.logits = feedforward([widths[0], widths[0], n_actions], activation)

    def initial_memory(self, batch_size=1):
        return torch.zeros(batch_size, self.memory_size) if self.recurrent else None

    def forward(self, observations, memory=None):
        if self.memory is None:
            return self.logits(observations), memory
        encoded = observations if self.features is None else self.features(observations)
        if memory.dim() > 2:
            # Rollout batches are (steps, envs, width); GRUCell needs a 2-D batch.
            updated = self.memory(
                encoded.reshape(-1, encoded.shape[-1]),
                memory.reshape(-1, self.memory_size),
            ).view(memory.shape)
        else:
            updated = self.memory(encoded, memory)
        return self.logits(updated), updated


class ValueNetwork(nn.Module):
    def __init__(self, input_size, hidden_sizes, activation):
        super().__init__()
        self.layers = feedforward([input_size, *_widths(hidden_sizes), 1], activation)

    def forward(self, observations):
        return self.layers(observations)


class FragmentTokenEmbedding(nn.Module):
    """Learned embedding for the binary fragment block of an observation.

    The block holds ``slots`` groups of ``1 + bits`` values: a presence flag and
    the fragment code in big-endian binary. Each code is looked up in a table;
    absent slots use a dedicated token and are zeroed by their presence flag.
    """

    def __init__(self, slots, bits, size):
        super().__init__()
        self.slots = slots
        self.bits = bits
        self.size = size
        self.slot_width = bits + 1
        self.input_size = slots * self.slot_width
        self.output_size = slots * size
        self.absent_token = 2 ** bits
        self.table = nn.Embedding(2 ** bits + 1, size)
        self.register_buffer(
            "place_values", 2 ** torch.arange(bits - 1, -1, -1, dtype=torch.long),
        )

    def forward(self, encoded):
        lead = encoded.shape[:-1]
        grouped = encoded.reshape(*lead, self.slots, self.slot_width)
        present = grouped[..., :1]
        tokens = (grouped[..., 1:].long() * self.place_values).sum(dim=-1)
        tokens = torch.where(
            present.squeeze(-1) > 0.5, tokens, torch.full_like(tokens, self.absent_token),
        )
        return (self.table(tokens) * present).reshape(*lead, self.output_size)
