"""Checkpoint storage for the actor-critic learners.

New checkpoints are plain tensors/state dicts and load with
``torch.load(weights_only=True)``. Older ``models.pt`` files pickled whole
network objects of the previous implementation; :func:`read_checkpoint` reads
them through an allow-listed unpickler that substitutes a neutral container
for the old network classes, so only their tensors are recovered and the old
modules are never imported. Parameter names are then translated to the
current layout.
"""

from collections import OrderedDict
import json
import os
import pickle
import types

import torch
from torch import nn


FORMAT = "independent_marl.actor_critic/1"
CHECKPOINT_FILE = "models.pt"
COMPOSITE_METADATA_FILE = "composite_metadata.json"


class _PickledNetwork(nn.Module):
    """Stands in for a network class from an older checkpoint; holds its tensors."""


_PREVIOUS_NETWORK_MODULE = "utils.models_new"
_PREVIOUS_NETWORK_CLASSES = {"Actor", "RecurrentActor", "Critic", "FragmentEmbedding"}

_TRUSTED_GLOBALS = {
    ("builtins", "dict"), ("builtins", "set"), ("builtins", "list"), ("builtins", "tuple"),
    # Protocol-2 pickles name the builtins module by its Python 2 spelling.
    ("__builtin__", "dict"), ("__builtin__", "set"),
    ("__builtin__", "list"), ("__builtin__", "tuple"),
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("_codecs", "encode"),
    ("numpy", "dtype"),
    ("numpy._core.multiarray", "scalar"), ("numpy.core.multiarray", "scalar"),
    ("torch._utils", "_rebuild_parameter"), ("torch._utils", "_rebuild_tensor_v2"),
    ("torch.nn.modules.activation", "ReLU"), ("torch.nn.modules.activation", "Tanh"),
    ("torch.nn.modules.container", "Sequential"),
    ("torch.nn.modules.linear", "Linear"),
    ("torch.nn.modules.rnn", "GRUCell"),
    ("torch.nn.modules.sparse", "Embedding"),
    ("torch.optim.adam", "Adam"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == _PREVIOUS_NETWORK_MODULE and name in _PREVIOUS_NETWORK_CLASSES:
            return _PickledNetwork
        if (module, name) in _TRUSTED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Refusing to load {module}.{name} from a legacy checkpoint"
        )


_restricted_pickle = types.ModuleType("independent_marl_restricted_pickle")
_restricted_pickle.Unpickler = _RestrictedUnpickler
_restricted_pickle.UnpicklingError = pickle.UnpicklingError
_restricted_pickle.load = lambda file, **kwargs: _RestrictedUnpickler(file, **kwargs).load()


# Previous top-level entry names -> current names.
def _network_name(previous):
    if previous == "frag_embed":
        return "embedding"
    if previous == "critic":
        return "value"
    kind, _, index = previous.rpartition("_")
    if kind == "actor" and index.isdigit():
        return f"policy_{index}"
    if kind == "critic" and index.isdigit():
        return f"value_{index}"
    raise KeyError(f"Unrecognised checkpoint entry {previous!r}")


# Previous parameter-name prefixes -> current prefixes, by network kind.
_PARAMETER_PREFIXES = {
    "policy": (("input_fc.", "features."), ("rnn.", "memory."),
               ("output_fc.", "logits."), ("actor.", "logits.")),
    "value": (("critic.", "layers."),),
    "embedding": (("embedding.", "table."), ("powers", "place_values")),
}


def _translate_parameters(network, state):
    rules = _PARAMETER_PREFIXES[network.split("_")[0]]
    translated = OrderedDict()
    for key, tensor in state.items():
        for old, new in rules:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        translated[key] = tensor
    return translated


def _from_previous_layout(entries):
    networks = OrderedDict()
    optimiser = None
    for key, entry in entries.items():
        state = entry.state_dict() if hasattr(entry, "state_dict") else entry
        if key == "optimiser":
            optimiser = state
            continue
        name = _network_name(key)
        networks[name] = _translate_parameters(name, state)
    return networks, optimiser


def read_checkpoint(path, map_location="cpu"):
    """Return ``(networks, optimiser_state)`` from a current or legacy file.

    ``networks`` maps ``policy_<k>``, ``value_<k>``/``value`` and ``embedding``
    (1-based ``k``) to state dicts using current parameter names.
    """
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError:
        payload = torch.load(
            path, map_location=map_location, weights_only=False,
            pickle_module=_restricted_pickle,
        )
    if isinstance(payload, dict) and payload.get("format") == FORMAT:
        return OrderedDict(payload["networks"]), payload.get("optimiser")
    if not isinstance(payload, dict):
        raise ValueError(f"Unrecognised checkpoint layout in {path}")
    return _from_previous_layout(payload)


def write_checkpoint(path, networks, optimiser_state):
    torch.save(
        {"format": FORMAT, "networks": OrderedDict(networks), "optimiser": optimiser_state},
        path,
    )


def read_pretrained_indices(directory):
    """Agent indices that a composite checkpoint marks as pretrained, if any."""
    location = os.path.join(directory, COMPOSITE_METADATA_FILE)
    if not os.path.exists(location):
        return None
    with open(location) as stream:
        return json.load(stream).get("pretrained_agent_indices")
