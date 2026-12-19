"""Fixed-grid Qwen3-VL video prefill for repeated 16:9 and 9:16 inputs.

The grid and image positions are prepared outside graph capture. Only the
pixels and token indices change each replay. Unmatched inputs use HF prefill.
"""

import torch
from flash_attn import flash_attn_varlen_func
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision


class VisionPlan:
    def __init__(self, model, pixels, grid, images=1):
        self.visual = model.model.visual
        self.image_token = model.config.image_token_id
        self.device = next(self.visual.parameters()).device
        self.pixels = pixels.to(self.device, dtype=self.visual.dtype).repeat(images, 1)
        self.images = images
        self.per_image = pixels.shape[0]
        self.length = self.per_image * images
        self.keys = {}
        assert grid.shape == (1, 3) and grid[0, 0].item() == 1
        self.indices = torch.arange(
            self.length // self.visual.spatial_merge_size**2, dtype=torch.long, device=self.device
        )
        for shape in (grid, grid[:, [0, 2, 1]]):
            device_grid = shape.to(self.device)
            position = self.visual.fast_pos_embed_interpolate(device_grid)
            rotary = self.visual.rot_pos_emb(device_grid).reshape(self.per_image, -1)
            phase = torch.cat((rotary, rotary), dim=-1)
            self.keys[tuple(shape[0].tolist())] = (position, phase.cos(), phase.sin())
        self.positions = tuple(x.repeat(images, 1) for x in next(iter(self.keys.values())))
        self.cumulative = torch.arange(images + 1, device=self.device, dtype=torch.int32) * self.per_image
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.encode()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.vectors = self.encode()

    def replay(self):
        self.graph.replay()

    def stage(self, ids, pixels, grid):
        if grid is None or len(grid) != self.images or pixels.shape != self.pixels.shape:
            return False
        keys = [tuple(shape) for shape in grid.tolist()]
        if any(k not in self.keys for k in keys):
            return False
        positions = torch.where(ids[0] == self.image_token)[0]
        if positions.numel() != self.indices.numel():
            return False
        self.indices.copy_(positions, non_blocking=True)
        self.pixels.copy_(pixels, non_blocking=True)
        for i, key in enumerate(keys):
            for dst, src in zip(self.positions, self.keys[key]):
                dst.narrow(0, i * self.per_image, self.per_image).copy_(src)
        return True

    def encode(self):
        # Same BF16 QKV, rotary, FA2 and DeepStack as Qwen3VLModel.visual.
        # Maximum length is a Python constant, avoiding a CUDA .item() per layer.
        position, cos, sin = self.positions
        x = self.visual.patch_embed(self.pixels) + position
        deep = []
        for i, block in enumerate(self.visual.blocks):
            attn = block.attn
            qkv = attn.qkv(block.norm1(x)).reshape(self.length, 3, attn.num_heads, -1)
            q, k, v = qkv.unbind(1)
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
            out = flash_attn_varlen_func(
                q,
                k,
                v,
                self.cumulative,
                self.cumulative,
                self.per_image,
                self.per_image,
                softmax_scale=attn.scaling,
            )
            x = x + attn.proj(out.flatten(1))
            x = x + block.mlp(block.norm2(x))
            if i in self.visual.deepstack_visual_indexes:
                deep.append(self.visual.deepstack_merger_list[len(deep)](x))
        return self.visual.merger(x), deep
