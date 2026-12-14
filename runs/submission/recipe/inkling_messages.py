"""Inkling-2-Mini's loop messages and final block residual moved inside gradient checkpoints, to cut training memory.

Upstream builds each looped layer's messages in the decoder loop, outside that layer's checkpoint, so autograd keeps
every call's fp32 stack, its norm and the [T, 4, hidden] messages until the backward: 24 calls (two later passes of 12
layers), about 2 MB a token, most of a long row's memory. Here the loop hands each looped layer the previous pass's
states instead (one bf16 stack per pass, shared by its 12 layers) and the layer builds its own messages inside its
checkpoint, where they live only for that layer's recompute. The gradient is the same: it reaches the previous pass's
states through the stack. The model's last block residual is checkpointed for the same reason.

  install(model)              once, after the model is loaded (Halo's own Inkling patches are already applied)
  set_deferred(model, False)  back to upstream's order (used by the probe's gradient check)
"""

from __future__ import annotations

import weakref

import torch
import torch.nn as nn
import torch.utils.checkpoint
import transformers.models.inkling2_loop.modeling_inkling2_loop as modeling

from halo.models.gradient_checkpointing import patch_layer_forward

LOOP_LAYER_CLASSES = ("Inkling2LoopSlidingLoopDecoderLayer", "Inkling2LoopFullLoopDecoderLayer")
_PATCHED = "_builds_own_messages"
_module_call = nn.Module.__call__


def _deferred_messages_call(self, block_states, partial_block_states, loop_layer_idx):
    """In a training forward, the previous pass's states as ``[1, batch, T, blocks + 1, hidden]`` in place of the
    messages: five dimensions mark it for the looped layer, which builds the messages itself."""
    if not (self.__dict__.get("_defers_messages") and self.training and torch.is_grad_enabled()):
        return _module_call(self, block_states, partial_block_states, loop_layer_idx)
    cached = self.__dict__.get("_pass_stack")
    if cached is not None:
        blocks, partial, stack = (ref() for ref in cached)
        if blocks is block_states and partial is partial_block_states and stack is not None:
            return stack
    stack = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).unsqueeze(0)
    # Weak: a strong reference would keep the step's whole graph alive until the next forward.
    self.__dict__["_pass_stack"] = (weakref.ref(block_states), weakref.ref(partial_block_states), weakref.ref(stack))
    return stack


def _builds_own_messages(inner):
    def forward(self, hidden_states, block_states, messages=None, *args, **kwargs):
        if messages is not None and messages.dim() == 5:
            module, loop_layer_idx = self._loop_messages
            stack = messages[0]
            messages = _module_call(module, stack[..., :-1, :], stack[..., -1, :], loop_layer_idx)
        return inner(self, hidden_states, block_states, messages, *args, **kwargs)

    return forward


def _checkpointed(forward):
    def call(block_states, partial_block_states):
        if torch.is_grad_enabled() and (block_states.requires_grad or partial_block_states.requires_grad):
            return torch.utils.checkpoint.checkpoint(forward, block_states, partial_block_states, use_reentrant=True)
        return forward(block_states, partial_block_states)

    return call


def text_model(model: nn.Module) -> nn.Module:
    for module in model.modules():
        if isinstance(module, modeling.Inkling2LoopTextModel):
            return module
    raise ValueError(f"{type(model).__name__} holds no Inkling2LoopTextModel")


def install(model: nn.Module) -> None:
    residual = modeling.Inkling2LoopMessageAttentionResidual
    if not residual.__dict__.get(_PATCHED):
        residual.__call__ = _deferred_messages_call
        for name in LOOP_LAYER_CLASSES:
            layer = getattr(modeling, name)
            patch_layer_forward(layer, _builds_own_messages(layer.forward))
        setattr(residual, _PATCHED, True)
    text = text_model(model)
    start, end = text.config.loop_layer_index_start, text.config.loop_layer_index_end
    for loop_layer_idx, layer in enumerate(text.layers[start:end]):
        if type(layer).__name__ not in LOOP_LAYER_CLASSES:
            raise ValueError(f"loop layer {start + loop_layer_idx} is a {type(layer).__name__}, which this patch does not know")
        layer._loop_messages = (text.message_input, loop_layer_idx)  # in a tuple: not a registered submodule
    if "forward" not in text.final_input.__dict__:
        text.final_input.forward = _checkpointed(text.final_input.forward)
    set_deferred(model, True)


def set_deferred(model: nn.Module, deferred: bool) -> None:
    text_model(model).message_input.__dict__["_defers_messages"] = deferred
