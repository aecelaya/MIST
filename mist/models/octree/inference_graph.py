"""Optional exact-shape CUDA replay for the initial octree encoder pass."""

import time

import torch


class InitialEncoderGraph:
    """Bounded inference cache; changing token counts never changes padding.

    Refinement passes, training, CPU execution and cache misses beyond the
    budget use the original encoder. Each graph owns its inputs and output.
    """

    def __init__(self, model, max_graphs: int = 4):
        if max_graphs < 1:
            raise ValueError("max_graphs must be positive.")
        self.model = model
        self.original = model._encode_eager
        self.max_graphs = max_graphs
        self.enabled = True
        self.clear()

    def clear(self) -> None:
        """Release captured buffers before weights, device or dtype change."""
        self.cache = {}
        self.hits = 0
        self.misses = 0
        self.capture_seconds = 0.0

    def __call__(self, tokens, pos, mask, refine):
        if (
            not self.enabled or refine or mask is not None
            or self.model.training or torch.is_grad_enabled()
            or tokens.device.type != "cuda"
        ):
            return self.original(tokens, pos, mask, refine)
        if torch.cuda.is_current_stream_capturing():
            return self.original(tokens, pos, mask, refine)
        enabled = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda")
        key = (
            tokens.shape, tokens.stride(), tokens.dtype, tokens.device,
            pos.shape, pos.stride(), pos.dtype, pos.device, enabled, dtype,
            torch.cuda.current_stream().cuda_stream,
        )
        if key not in self.cache:
            if len(self.cache) >= self.max_graphs:
                return self.original(tokens, pos, mask, refine)
            began = time.perf_counter()
            self.misses += 1
            static_tokens = torch.empty_strided(
                tokens.shape, tokens.stride(), dtype=tokens.dtype, device=tokens.device
            )
            static_pos = torch.empty_strided(
                pos.shape, pos.stride(), dtype=pos.dtype, device=pos.device
            )
            static_tokens.copy_(tokens)
            static_pos.copy_(pos)
            stream = torch.cuda.Stream(device=tokens.device)
            stream.wait_stream(torch.cuda.current_stream())
            # Autocast's parameter cache can outlive capture but not the caller's
            # autocast context. Record the casts themselves so replay never
            # references freed temporary weight copies.
            with torch.autocast("cuda", enabled=enabled, dtype=dtype, cache_enabled=False):
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.original(static_tokens, static_pos, None, False)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize(tokens.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self.original(static_tokens, static_pos, None, False)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize(tokens.device)
            self.cache[key] = graph, static_tokens, static_pos, output
            self.capture_seconds += time.perf_counter() - began
        graph, static_tokens, static_pos, output = self.cache[key]
        static_tokens.copy_(tokens)
        static_pos.copy_(pos)
        graph.replay()
        self.hits += 1
        # Subsequent replay must not overwrite features retained by the caller.
        return output.clone()
