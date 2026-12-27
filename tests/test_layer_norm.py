"""Tests for opt-in native LAYERNORM-FAST mode (``training.layer_norm``)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from helpers import hh4b_config, make_inputs
from synthetic import write_synthetic

from corenet import export
from corenet.checkpoint import load_checkpoint, save_checkpoint
from corenet.data import H5Dataset
from corenet.models.blocks import ChannelLayerNorm, GhostBatchNorm1d
from corenet.models.config import ConfigError, parse_config, read_config_dict
from corenet.models.network import CoReNet

repo = Path(__file__).resolve().parent.parent


def _hh4b_ln_config(layer_norm: bool) -> dict:
    cfg = copy.deepcopy(hh4b_config())
    cfg.setdefault("training", {})["layer_norm"] = layer_norm
    return cfg


def test_config_validation():
    spec_default = parse_config(hh4b_config())
    assert spec_default.training.layer_norm is False

    spec_on = parse_config(_hh4b_ln_config(True))
    assert spec_on.training.layer_norm is True

    bad = copy.deepcopy(hh4b_config())
    bad.setdefault("training", {})["layer_norm"] = "yes"
    with pytest.raises(ConfigError, match=r"training\.layer_norm"):
        parse_config(bad)


def test_default_unchanged():
    spec = parse_config(hh4b_config())
    assert spec.training.layer_norm is False
    torch.manual_seed(0)
    model = CoReNet(spec, device="cpu")
    model.setGhostBatches(4)
    gbns = [m for m in model.modules() if isinstance(m, GhostBatchNorm1d)]
    assert gbns
    assert all(type(m) is GhostBatchNorm1d for m in gbns)
    assert all(m._n_ghost == 4 for m in gbns)
    assert not any(isinstance(m, ChannelLayerNorm) for m in model.modules())


def test_layer_norm_structure_immutability_and_batch_independence():
    spec = parse_config(_hh4b_ln_config(True))
    torch.manual_seed(0)
    model = CoReNet(spec, device="cpu")
    x = make_inputs(n=8)
    model.train()
    model.updateMeanStd(x)
    model.initMeanStd()
    model.setGhostBatches(64)

    input_ids = {id(m) for m in model._input_embedders()}
    n_input, n_ln, n_skip = 0, 0, 0
    for m in model.modules():
        if not isinstance(m, GhostBatchNorm1d):
            continue
        assert m._n_ghost == 0
        assert int(m.nGhostBatches.item()) == 0
        assert m._frozen_ghost is True
        if id(m) in input_ids:
            assert type(m) is GhostBatchNorm1d
            n_input += 1
        elif m.features <= 2:
            assert type(m) is GhostBatchNorm1d
            assert torch.allclose(m.m, torch.zeros_like(m.m))
            assert torch.allclose(m.s, torch.ones_like(m.s))
            n_skip += 1
        else:
            assert type(m) is ChannelLayerNorm
            n_ln += 1

    assert n_input > 0 and n_ln > 0 and n_skip > 0

    # Batch independence in both train() and eval() modes
    x1 = {k: v[:2].clone() for k, v in x.items()}
    x2 = {k: v[:2].clone() for k, v in x.items()}
    for k in x2:
        x2[k][1] *= 10.0

    for mode in ("train", "eval"):
        getattr(model, mode)()
        with torch.no_grad():
            out1 = model(x1)["logits"][0]
            out2 = model(x2)["logits"][0]
        diff = float((out1 - out2).abs().max())
        assert diff < 1e-5, (
            f"{mode}() batch-independence violated: max diff = {diff:.3e}"
        )


def test_load_state_dict_keeps_frozen_ghost_batches():
    spec_gbn = parse_config(hh4b_config())
    spec_ln = parse_config(_hh4b_ln_config(True))
    torch.manual_seed(0)
    m_gbn = CoReNet(spec_gbn, device="cpu")
    m_gbn.setGhostBatches(16)
    sd = m_gbn.state_dict()

    m_ln = CoReNet(spec_ln, device="cpu")
    m_ln.load_state_dict(sd, strict=True)
    for m in m_ln.modules():
        if isinstance(m, GhostBatchNorm1d):
            assert m._n_ghost == 0
            assert int(m.nGhostBatches.item()) == 0


def test_checkpoint_roundtrip_and_onnx_export(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    config = repo / "examples/hh4b/hh4b.yaml"
    data = write_synthetic(tmp_path / "hh4b.h5", "hh4b", n=600)
    cfg = copy.deepcopy(read_config_dict(config))
    cfg.setdefault("training", {})["layer_norm"] = True

    torch.manual_seed(0)
    spec = parse_config(cfg)
    model = CoReNet(spec, device="cpu")
    ds = H5Dataset(data, model.spec)
    model.train()
    model.updateMeanStd(ds.inputs)
    model.initMeanStd()
    model.setGhostBatches(64)

    ckpt = save_checkpoint(
        tmp_path / "model_ln.pkl", model, cfg, config, {"fold": 0, "rest_order": "pt"}
    )
    reloaded, reloaded_spec, _ = load_checkpoint(ckpt)
    assert reloaded_spec.training.layer_norm is True
    for (k, a), b in zip(model.state_dict().items(), reloaded.state_dict().values()):
        assert torch.equal(a, b), k

    model.eval()
    reloaded.eval()
    x = {k: v[:16] for k, v in ds.inputs.items()}
    with torch.no_grad():
        diff_pt = float((model(x)["logits"] - reloaded(x)["logits"]).abs().max())
    assert diff_pt < 1e-6

    meta = export.main(
        [
            "--checkpoint",
            str(ckpt),
            "--input",
            str(data),
            "--output-dir",
            str(tmp_path / "export"),
            "--opset",
            "17",
            "--n-events",
            "256",
            "--atol",
            "1e-5",
        ]
    )
    assert set(meta["files"]) == {"torchscript", "onnx"}
    assert meta["onnx_opset"] == 17
    assert meta["max_abs_diff"]["onnx"] < 1e-5, meta["max_abs_diff"]
    assert meta["max_abs_diff"]["torchscript"] < 1e-5, meta["max_abs_diff"]
    sidecar = json.loads((tmp_path / "export" / "model_ln.json").read_text())
    assert sidecar["outputs"][0] == "class_probabilities"
