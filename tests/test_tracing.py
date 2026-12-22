from pathlib import Path
import warnings

import pytest
import torch

import xlstm
from xlstm import (
    FeedForwardConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    xLSTMLMModel,
    xLSTMLMModelConfig,
)
from xlstm.blocks.mlstm.cell import mLSTMCell, mLSTMCellConfig
from xlstm.blocks.slstm.cell import sLSTMCell, sLSTMCellConfig

_TRACE_FN = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
_XLSTM_ROOT = Path(xlstm.__file__).resolve().parent


def _collect_xlstm_tracer_warnings(caught_warnings: list[warnings.WarningMessage]):
    return [
        w
        for w in caught_warnings
        if issubclass(w.category, torch.jit.TracerWarning)
        and Path(w.filename).resolve().is_relative_to(_XLSTM_ROOT)
    ]


def _make_hybrid_lm_model() -> xLSTMLMModel:
    cfg = xLSTMLMModelConfig(
        vocab_size=64,
        embedding_dim=32,
        num_blocks=2,
        context_length=16,
        slstm_at=[1],
        mlstm_block=mLSTMBlockConfig(
            mlstm=mLSTMLayerConfig(
                conv1d_kernel_size=4,
                qkv_proj_blocksize=4,
                num_heads=2,
            )
        ),
        slstm_block=sLSTMBlockConfig(
            slstm=sLSTMLayerConfig(
                backend="vanilla",
                num_heads=2,
                conv1d_kernel_size=4,
                bias_init="powerlaw_blockdependent",
            ),
            feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"),
        ),
    )
    return xLSTMLMModel(cfg).eval()


def test_xlstm_lm_model_trace_no_warnings():
    torch.manual_seed(0)
    model = _make_hybrid_lm_model()
    x = torch.randint(0, 64, (2, 8))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        traced = _TRACE_FN(model, (x,))

    assert _collect_xlstm_tracer_warnings(caught) == []
    with torch.no_grad():
        torch.testing.assert_close(traced(x), model(x))


def test_xlstm_lm_model_step_trace_no_warnings():
    torch.manual_seed(0)
    model = _make_hybrid_lm_model()

    class _StepWrapper(torch.nn.Module):
        def __init__(self, inner: xLSTMLMModel):
            super().__init__()
            self.inner = inner

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            logits, _ = self.inner.step(idx)
            return logits

    x_step = torch.randint(0, 64, (2, 1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        traced = _TRACE_FN(_StepWrapper(model), (x_step,))

    assert _collect_xlstm_tracer_warnings(caught) == []
    with torch.no_grad():
        torch.testing.assert_close(traced(x_step), model.step(x_step)[0])


def test_mlstm_cell_trace_generalizes_sequence_lengths():
    torch.manual_seed(0)
    cell = mLSTMCell(
        mLSTMCellConfig(context_length=16, embedding_dim=32, num_heads=2)
    ).eval()
    q16, k16, v16 = (
        torch.randn(2, 16, 32),
        torch.randn(2, 16, 32),
        torch.randn(2, 16, 32),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        traced = _TRACE_FN(cell, (q16, k16, v16))

    assert _collect_xlstm_tracer_warnings(caught) == []
    with torch.no_grad():
        for seq_len in (4, 8, 12, 16):
            q = torch.randn(2, seq_len, 32)
            k = torch.randn(2, seq_len, 32)
            v = torch.randn(2, seq_len, 32)
            torch.testing.assert_close(traced(q, k, v), cell(q, k, v))


def test_slstm_cell_trace_transitions_from_zero_state():
    torch.manual_seed(0)
    cell = sLSTMCell(
        sLSTMCellConfig(
            hidden_size=32,
            num_heads=2,
            backend="vanilla",
            dtype="float32",
        )
    ).eval()
    x1 = torch.randn(2, 1, 128)
    x2 = torch.randn(2, 1, 128)
    s0 = torch.zeros(4, 2, 32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        traced = _TRACE_FN(cell, (x1, s0))

    assert _collect_xlstm_tracer_warnings(caught) == []
    with torch.no_grad():
        y_tr1, st_tr1 = traced(x1, s0)
        y_eg1, st_eg1 = cell(x1, s0)
        torch.testing.assert_close(y_tr1, y_eg1)
        torch.testing.assert_close(st_tr1, st_eg1)

        y_tr2, st_tr2 = traced(x2, st_tr1)
        y_eg2, st_eg2 = cell(x2, st_eg1)
        torch.testing.assert_close(y_tr2, y_eg2)
        torch.testing.assert_close(st_tr2, st_eg2)


def test_xlstm_lm_model_torch_export():
    torch.manual_seed(0)
    model = _make_hybrid_lm_model()
    x = torch.randint(0, 64, (2, 8))

    exported = torch.export.export(model, (x,))
    with torch.no_grad():
        torch.testing.assert_close(exported.module()(x), model(x))


def test_eager_assertions_remain_active():
    scell = sLSTMCell(
        sLSTMCellConfig(
            hidden_size=32,
            num_heads=2,
            backend="vanilla",
            dtype="float32",
        )
    ).eval()
    with pytest.raises(AssertionError):
        scell(torch.randn(2, 1, 64))
    with pytest.raises(AssertionError):
        scell(torch.randn(2, 1, 128), state=torch.zeros(4, 1, 32))

    mcell = mLSTMCell(
        mLSTMCellConfig(context_length=16, embedding_dim=32, num_heads=2)
    ).eval()
    with pytest.raises(AssertionError):
        mcell.step(torch.randn(2, 2, 32), torch.randn(2, 2, 32), torch.randn(2, 2, 32))
