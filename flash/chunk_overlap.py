import os
from contextlib import contextmanager

import torch


class BoundaryTransfer:
    def __init__(self, boundaries, chains, pieces):
        self.boundaries = boundaries
        self.chains = chains
        self.pieces = pieces
        self.enabled = os.getenv("SGLANG_CHUNK128_OVERLAP", "1") == "1"
        self.captured = False
        self.recorder = None
        self.pending = None
        self.event = None
        self.host = None
        self.mask_ring = None
        self.mask_ring_idx = 0

    def start(self, inputs):
        if self.pending is not None:
            raise RuntimeError("Previous NEXTN boundary transfer was not consumed")
        if not self.captured:
            self._apply(inputs.tolist(), asynchronous=False)
            return
        if self.host is None:
            self.host = torch.empty(
                (self.boundaries.numel(), 6), dtype=inputs.dtype, device="cpu", pin_memory=True
            )
            self.event = torch.cuda.Event()
        rows = self.host[: inputs.shape[0]]
        if inputs.shape != rows.shape or inputs.dtype != rows.dtype:
            raise RuntimeError("Unexpected NEXTN transfer shape or dtype")
        rows.copy_(inputs, non_blocking=True)
        self.event.record()
        self.pending = rows

    def _apply(self, rows, *, asynchronous):
        masks = [0] * self.boundaries.numel()
        for slot, length, *tokens in rows:
            chain = self.chains.get(slot)
            if chain is not None:
                masks[slot] = chain.preview(length, tokens, self.pieces)
        if asynchronous:
            if self.mask_ring is None:
                self.mask_ring = torch.empty(
                    (4, self.boundaries.numel()), dtype=torch.int32, device="cpu", pin_memory=True
                )
            slot_buf = self.mask_ring[self.mask_ring_idx & 3]
            self.mask_ring_idx += 1
            slot_buf.copy_(torch.tensor(masks, dtype=torch.int32))
            self.boundaries.copy_(slot_buf, non_blocking=True)
        else:
            source = torch.tensor(masks, dtype=torch.int32, device="cpu")
            self.boundaries.copy_(source, non_blocking=False)

    def finish(self):
        if self.pending is None:
            return
        self.event.synchronize()
        self._apply(self.pending.tolist(), asynchronous=True)
        self.pending = None

    def before_scan(self):
        if self.recorder is None:
            self.finish()
            return
        self.recorder.end_current_segment()
        self.recorder.register_eager_call(self.finish)
        self.recorder.begin_next_segment()
        self.recorder = None

    @contextmanager
    def capture(self, *, cuda_graph, pool, stream):
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            BreakableCUDAGraphCapture,
            use_breakable_capture_recorder,
        )

        with BreakableCUDAGraphCapture(cuda_graph, pool=pool, stream=stream) as recorder:
            with use_breakable_capture_recorder(None):
                self.recorder = recorder
                try:
                    yield
                    if self.recorder is not None:
                        raise RuntimeError("Missing L71 boundary in the target graph")
                finally:
                    self.recorder = None
        if not self.captured:
            print("Recheck chunk128: overlapping rank-zero parser with target verification", flush=True)
        self.captured = True


def target_graph(runner, graph, graph_ctx):
    mode = getattr(runner, "capture_forward_mode", None)
    if mode is None or not mode.is_target_verify() or runner.model_runner.is_draft_worker:
        return graph, graph_ctx
    import steering_runtime

    rc = steering_runtime.runtime
    if rc is None or rc.rank or steering_runtime.capture_reference or not rc.transfer.enabled:
        return graph, graph_ctx
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import BreakableCUDAGraph

    return BreakableCUDAGraph(), rc.transfer.capture
