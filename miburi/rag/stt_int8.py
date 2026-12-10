"""Int8 weights for the CPU ASR.

In bf16 the 1B STT model costs ~91 ms of CPU per 80 ms audio frame on this
machine (73 ms LM step + 18 ms Mimi encode): slower than realtime even with the
demo idle, so the worker drops speech and the retrieval query has holes. Batch-1
decoding is memory-bound, and int8 weights halve the bytes read per step:
measured 31 ms per LM step, 1.68x realtime overall, same transcript on the test
clip.

torch's dynamic quantization keeps activations in fp32 and quantizes them per
call, so the model is converted to fp32 first and only its Linear weights end
up int8 (~1 GB, versus 2 GB in bf16).

Upstream's attention only knows three Linear flavours when it allocates its
KV cache and rejects anything else, so for the duration of that call it is shown
an fp32 stand-in, which is all it reads (device and dtype). Nothing in upstream
is edited.
"""

import contextlib
import warnings

import torch

_DynamicInt8Linear = torch.ao.nn.quantized.dynamic.Linear


def _accept_int8_in_attention() -> None:
    from moshi.modules import transformer

    cls = transformer.StreamingMultiheadAttention
    if getattr(cls, "_accepts_dynamic_int8", False):
        return
    original = cls._init_streaming_state
    stand_in = torch.nn.Linear(1, 1, bias=False)  # fp32 on CPU, like the activations

    def _init_streaming_state(self, batch_size: int):
        in_proj = self.in_projs[0]
        if not isinstance(in_proj, _DynamicInt8Linear):
            return original(self, batch_size)
        self.in_projs[0] = stand_in
        try:
            return original(self, batch_size)
        finally:
            self.in_projs[0] = in_proj

    cls._init_streaming_state = _init_streaming_state
    cls._accepts_dynamic_int8 = True


@contextlib.contextmanager
def int8_stt_weights(loaders):
    """While active, upstream `CheckpointInfo.get_moshi` returns an int8 model.

    `LocalSpeechToText` loads its model and starts streaming inside its
    constructor, so the weights have to be swapped at load time, before any
    streaming state exists. Wrap only that constructor in this.
    """
    _accept_int8_in_attention()
    original = loaders.CheckpointInfo.get_moshi

    def get_moshi(self, *args, **kwargs):
        lm = original(self, *args, **kwargs)
        lm.float()
        with warnings.catch_warnings():
            # torch.ao.quantization is deprecated in favour of torchao, which is
            # not installed; the eager API still works on this torch.
            warnings.simplefilter("ignore")
            torch.ao.quantization.quantize_dynamic(
                lm, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        return lm

    loaders.CheckpointInfo.get_moshi = get_moshi
    try:
        yield
    finally:
        loaders.CheckpointInfo.get_moshi = original
