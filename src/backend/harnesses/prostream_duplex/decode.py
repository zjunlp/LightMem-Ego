"""Qwen3-VL streaming decoder for one worker, with isolated per-lane caches.

FlashAttention chooses its reduction based on the *actual* prefix length. Passing
a padded capacity, or forcing a fixed split count, can change the model's next
word in BF16. Keep attention dynamic and only graph the operations between calls.
"""

import torch
from flash_attn import flash_attn_func
from transformers.cache_utils import DynamicLayer
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb


class PrefixLayer(DynamicLayer):
    """Grow the contiguous FA2 prefix on demand, without copying it every tick."""

    def __init__(self, attn, capacity):
        super().__init__()
        weight = attn.k_proj.weight
        self.dtype, self.device = weight.dtype, weight.device
        self.limit = capacity
        shape = (1, min(capacity, 4096), weight.shape[0] // attn.head_dim, attn.head_dim)
        self.k, self.v = weight.new_empty(shape), weight.new_empty(shape)
        self.is_initialized = True
        self.view_prefix(0)

    def view_prefix(self, n):
        self.keys = self.k[:, :n].transpose(1, 2)
        self.values = self.v[:, :n].transpose(1, 2)

    def append(self, k, v, start):
        end = start + k.shape[1]
        if end > self.limit:
            raise ValueError("Prefill exceeds KV budget")
        if end > self.k.size(1):
            # Attention sees only the live prefix. No graph retains these
            # pointers, so larger storage can be substituted between steps.
            length = min(self.limit, max(end, 2 * self.k.size(1)))
            shape = (1, length, *self.k.shape[2:])
            keys, values = k.new_empty(shape), v.new_empty(shape)
            keys[:, :start].copy_(self.k[:, :start])
            values[:, :start].copy_(self.v[:, :start])
            self.k, self.v = keys, values
            self.view_prefix(start)
        self.k[:, start:end].copy_(k)
        self.v[:, start:end].copy_(v)
        return self.k[:, :end], self.v[:, :end]

    def update(self, key_states, value_states, cache_kwargs=None):
        start = self.get_seq_length()
        end = start + key_states.size(-2)
        self.append(key_states.transpose(1, 2), value_states.transpose(1, 2), start)
        self.view_prefix(end)
        return self.keys, self.values


def _blocks(model, ids, rope, vision=None):
    """Yield each Q/K/V and consume its causal attention result, then yield logits."""
    text = model.model.language_model
    x = text.embed_tokens(ids)
    deep = ()
    if vision:
        embeddings, deep = vision.vectors
        x[0].index_copy_(0, vision.indices, embeddings)
    cos, sin = text.rotary_emb(x, rope)
    for i, layer in enumerate(text.layers):
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        shape = (1, ids.shape[1], -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(h).view(shape))
        k = attn.k_norm(attn.k_proj(h).view(shape))
        v = attn.v_proj(h).view(shape)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
        out = yield q, k, v
        x = x + attn.o_proj(out.flatten(2))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        if i < len(deep):
            x[0].index_add_(0, vision.indices, deep[i])
    # Preserve the original head's GEMM shape. A single-row GEMV here also
    # changes near-tied logits even when every attention state is identical.
    yield model.lm_head(text.norm(x))[0, -1]


class TokenPlan:
    """Replay a token, the two-ID assistant tail or a fixed-width frame.

    Each block ends before attention. Only the worker executes these graphs
    and never yields a job partway through a forward. No cache is captured.
    """

    def __init__(self, model, width, vision=None):
        self.vision = vision
        layers = model.model.language_model.layers
        weight = layers[0].self_attn.q_proj.weight
        dim = layers[0].self_attn.head_dim
        self.ids = torch.zeros((1, width), dtype=torch.long, device=weight.device)
        self.rope = torch.zeros((3, 1, width), dtype=torch.long, device=weight.device)
        self.out = weight.new_zeros(1, width, weight.shape[0] // dim, dim)
        self.blocks = []
        # All subgraphs of a plan replay once each, in capture order. Reuse
        # their temporary storage, with a separate pool per independent plan.
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                blocks = _blocks(model, self.ids, self.rope, vision)
                for i in range(len(layers) + 1):
                    blocks.send(self.out if i else None)
            stream.synchronize()
            blocks = _blocks(model, self.ids, self.rope, vision)
            for i in range(len(layers) + 1):
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool)
                try:
                    result = blocks.send(self.out if i else None)
                finally:
                    graph.capture_end()
                self.blocks.append((graph, result))
        torch.cuda.current_stream().wait_stream(stream)
        self.head, self.logits = self.blocks.pop()

    def forward(self, decoder, length):
        for (graph, qkv), layer in zip(self.blocks, decoder.layers):
            graph.replay()
            self.out.copy_(decoder.attend(layer, length, qkv))
        self.head.replay()
        return self.logits


class Decoder:
    def __init__(self, model, capacity, plans, vision=None, pair=None):
        layers = model.model.language_model.layers
        self.model, self.capacity, self.plans = model, capacity, plans
        self.device = model.lm_head.weight.device
        self.scale = layers[0].self_attn.scaling
        self.layers = [PrefixLayer(layer.self_attn, capacity) for layer in layers]
        self.vision, self.pair = vision, pair

    def attend(self, layer, length, qkv):
        q, k, v = qkv
        keys, values = layer.append(k, v, length)
        return flash_attn_func(q, keys, values, softmax_scale=self.scale, causal=True)

    def step(self, token, position, length):
        if not 0 <= length < self.capacity:
            raise ValueError("Decode exceeds KV budget")
        plan = self.plans[1]
        plan.ids.fill_(token)
        plan.rope.fill_(position)
        return plan.forward(self, length)

    def try_prefill(self, ids, rope, pixels, grid, length):
        width = ids.shape[1]
        if length + width > self.capacity:
            raise ValueError("Prefill exceeds KV budget")
        vision = None
        if grid is not None:
            vision = self.pair if len(grid) == 2 else self.vision
            if not vision or not vision.stage(ids, pixels, grid):
                return None
            vision.replay()
        plan = self.plans.get(width)
        if plan is not None and plan.vision is vision:
            plan.ids.copy_(ids, non_blocking=True)
            plan.rope.copy_(rope, non_blocking=True)
            return plan.forward(self, length)
        blocks = _blocks(
            self.model,
            ids.to(self.device, non_blocking=True),
            rope.to(self.device, non_blocking=True),
            vision,
        )
        qkv = next(blocks)
        for layer in self.layers:
            qkv = blocks.send(self.attend(layer, length, qkv))
        return qkv

    def commit(self, length):
        for layer in self.layers:
            layer.view_prefix(length)
