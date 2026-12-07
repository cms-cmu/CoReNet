"""``training.pair_symmetry``: the treatment of a node with two interchangeable children, on the HH -> 4b
example configuration (examples/hh4b/hh4b.yaml; H1 = [b, b] is a pair of leaves, HH = [H1, H2] a pair of
composites).

    ordered   the reinforce convolution reads [a, b, parent] in slot order
    input     a, b are replaced by the fixed (a+b)/2, |a-b|/2 (``ReinforceLayer(symmetric_pair=True)``)
    output    the block is evaluated for both orders with the same weights and its outputs are averaged
              (``ResNetBlock(symmetric_output=True)``)

The defaults (leaves ordered, composites input) are the published network. Checked here:
  * the configuration key and its defaults;
  * block level: exchange invariance of ``output`` in train and eval mode, identical GBN statistics for
    both presentations, unchanged ghost-batch splitting, no parameter or buffer added, and what the
    residual of the averaged block depends on (more than a+b with two layers, a+b only with one);
  * network level: logits unchanged under b-jet exchanges when both levels are symmetric, in train
    mode (ghost batches) and eval mode; the published default must NOT pass (sensitivity guard);
  * parameter counts per variant; GBN running statistics after training steps with either presentation;
  * the defaults give the same initial weights, outputs and training trajectory as an unmodified
    checkout of the package (``CORENET_MAIN_REPO``; skipped when not set).

A permutation of the four b slots moves jets between the two slots of a dijet AND dijets between the two
slots of a pairing (e.g. swapping slots 0 and 1 turns the pairing (02)(13) into (03)(12) with its two
dijets exchanged), so the logits are invariant only when both levels are symmetric; a single level is
tested on its block. ``reflect_eta`` keys on slot 0 of the first role, so with it on only permutations
that keep slot 0 are used (as in tests/test_network_hh4b.py).
"""

from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from corenet.models.combinatorics import ResNetBlock
from corenet.models.config import ConfigError, parse_config
from corenet.models.network import CoReNet

repo = Path(__file__).resolve().parent.parent
CFG = repo / "examples" / "hh4b" / "hh4b.yaml"
MAIN = Path(os.environ.get("CORENET_MAIN_REPO") or "/nonexistent")

# (leaves, composites)
VARIANTS = {
    "ordered-input": ("ordered", "input"),  # the published network
    "output-input": ("output", "input"),
    "ordered-output": ("ordered", "output"),
    "output-output": ("output", "output"),
    "input-input": ("input", "input"),
}
SYMMETRIC = [
    "output-input",
    "output-output",
    "input-input",
]  # both levels exchange symmetric
# b-slot permutation -> permutation of the views {01|23}, {02|13}, {03|12}
SWAPS = [
    ([1, 0, 2, 3], [0, 2, 1]),  # the two jets of the first dijet
    ([0, 1, 3, 2], [0, 2, 1]),  # the two jets of the second dijet
    ([1, 0, 3, 2], [0, 1, 2]),  # both
    ([2, 3, 0, 1], [0, 1, 2]),  # the two dijets
]


def make_inputs(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)

    def jets(k):
        pt = 30 + 120 * torch.rand(n, k, generator=g)
        eta = 4.8 * torch.rand(n, k, generator=g) - 2.4
        phi = math.tau * torch.rand(n, k, generator=g) - math.pi
        m = 5 + 20 * torch.rand(n, k, generator=g)
        return torch.stack([pt, eta, phi, m, torch.ones(n, k)], dim=1)  # (n, 4+1, k)

    event = torch.stack(
        [torch.full((n,), 12.0), 200 + 400 * torch.rand(n, generator=g)], dim=1
    )  # nSelJets, HT
    return {"b": jets(4), "other": jets(8), "event": event}


def permuted(x, perm):
    return {**x, "b": x["b"][:, :, perm]}


def spec_of(variant, reflect_eta=False):
    cfg = yaml.safe_load(CFG.read_text())
    cfg["training"]["reflect_eta"] = reflect_eta
    if variant is not None:
        leaves, composites = VARIANTS[variant]
        cfg["training"]["pair_symmetry"] = {"leaves": leaves, "composites": composites}
    return parse_config(cfg)


def build(variant, reflect_eta=False, warm=3):
    """Network with frozen input statistics and, after ``warm`` train-mode forwards with 4 ghost batches,
    non-trivial running statistics in every GBN."""
    torch.manual_seed(0)
    model = CoReNet(spec_of(variant, reflect_eta), device="cpu")
    x = make_inputs()
    model.updateMeanStd(x)
    model.initMeanStd()
    model.train()
    model.setGhostBatches(4)
    with torch.no_grad():
        for i in range(warm):
            model(make_inputs(seed=100 + i))
    return model, x


def swaps_for(reflect_eta):
    return [s for s in SWAPS if not reflect_eta or s[0][0] == 0]


# ----------------------------------------------------------------------------------- configuration
def test_config_key_and_defaults():
    cfg = yaml.safe_load(CFG.read_text())
    assert parse_config(cfg).training.pair_symmetry == {
        "leaves": "ordered",
        "composites": "input",
    }
    cfg["training"]["pair_symmetry"] = {
        "leaves": "output"
    }  # the other kind keeps its default
    assert parse_config(cfg).training.pair_symmetry == {
        "leaves": "output",
        "composites": "input",
    }
    for bad in ({"leaves": "sym"}, {"dijets": "output"}, "output", ["output", "input"]):
        cfg["training"]["pair_symmetry"] = bad
        with pytest.raises(ConfigError, match=r"training\.pair_symmetry"):
            parse_config(cfg)


@pytest.mark.parametrize("variant", [None, *VARIANTS])
def test_blocks_follow_the_configuration(variant):
    model = CoReNet(spec_of(variant), device="cpu")
    leaves, composites = VARIANTS[variant or "ordered-input"]
    for node, mode in (("H1", leaves), ("HH", composites)):
        block = model.resnet[node]
        assert block.symmetric_output == (mode == "output"), node
        assert all(r.symmetric_pair == (mode == "input") for r in block.reinforce), node


# ----------------------------------------------------------------------------------- the block
D, BS, P = 8, 64, 3
PAIRS = [[2 * p, 2 * p + 1] for p in range(P)]
EXCHANGE = [1, 0, 3, 2, 5, 4]  # the two children of every parent


def make_block(nLayers=2, xx0Update=True, **kw):
    torch.manual_seed(1)
    return ResNetBlock(
        D,
        PAIRS,
        phase_symmetric=True,
        device="cpu",
        nLayers=nLayers,
        xx0Update=xx0Update,
        **kw,
    )


def block_inputs(seed=2):
    g = torch.Generator().manual_seed(seed)
    x0, xx0 = torch.randn(BS, D, 2 * P, generator=g), torch.randn(BS, D, P, generator=g)
    return torch.relu(x0), torch.relu(xx0), x0, xx0  # x, xx, x0, xx0


def exchanged(args):
    x, xx, x0, xx0 = args
    return x[:, :, EXCHANGE], xx, x0[:, :, EXCHANGE], xx0


def test_block_adds_no_parameters_or_buffers():
    ordered, output = make_block(), make_block(symmetric_output=True)
    so, sy = ordered.state_dict(), output.state_dict()
    assert list(so) == list(sy)
    assert all(so[k].shape == sy[k].shape and torch.equal(so[k], sy[k]) for k in so)
    assert not any("sym" in k for k in sy)
    assert [n for n, _ in ordered.named_parameters()] == [
        n for n, _ in output.named_parameters()
    ]


@pytest.mark.parametrize("top", [False, True])
def test_block_exchange_invariance_train_and_eval(top):
    """Both presentations give the same outputs in train mode (ghost batches) and leave the same running
    statistics, which then give the same eval-mode outputs; the ordered block does neither."""
    args = block_inputs()

    def run(block, a):
        out = block(*a)
        return torch.cat(out, 1) if isinstance(out, tuple) else out

    for symmetric in (True, False):
        b1 = make_block(xx0Update=not top, symmetric_output=symmetric)
        b2 = copy.deepcopy(b1)
        for b in (b1, b2):
            b.train()
            b.setGhostBatches(4)
        with torch.no_grad():
            for i in range(3):  # running statistics from either presentation
                a = block_inputs(seed=10 + i)
                b1(*a)
                b2(*exchanged(a))
            stats = [
                torch.allclose(m1, m2, atol=1e-5) and bool(torch.isfinite(m1).all())
                for (k, m1), m2 in zip(
                    b1.state_dict().items(), b2.state_dict().values()
                )
                if k.endswith((".m", ".s"))
            ]
            train_same = torch.allclose(
                run(b1, args), run(b1, exchanged(args)), atol=1e-5
            )
            b1.eval()
            eval_same = torch.allclose(
                run(b1, args), run(b1, exchanged(args)), atol=1e-5
            )
        if symmetric:
            assert train_same and eval_same and all(stats)
            # the statistics of the two child positions of the reinforce convolutions are those of
            # the same pixels (both orders in one call)
            for r in b1.reinforce:
                assert torch.allclose(r.conv.m[0, 0, 0], r.conv.m[0, 0, 1], atol=1e-5)
                assert torch.allclose(r.conv.s[0, 0, 0], r.conv.s[0, 0, 1], atol=1e-5)
        else:
            assert not train_same and not eval_same and not all(stats)


def test_block_keeps_the_ghost_batch_splitting():
    """Ghost batches are slices of the batch axis: with 4 ghost batches of 16 events, changing the events
    of the last three leaves the outputs of the first unchanged, and every GBN reports 16."""
    block = make_block(symmetric_output=True)
    block.train()
    block.setGhostBatches(4)
    a = block_inputs()
    b = [t.clone() for t in a]
    for t, other in zip(b, block_inputs(seed=3)):
        t[16:] = other[16:]
    with torch.no_grad():
        ya, ya0 = block(*a)
        yb, yb0 = block(*b)
    assert torch.equal(ya[:16], yb[:16]) and torch.equal(ya0[:16], yb0[:16])
    assert not torch.allclose(ya[16:], yb[16:])
    for g in [r.conv for r in block.reinforce] + list(block.conv):
        assert int(g.ghost_batch_size) == 16


@pytest.mark.parametrize("nLayers,more_than_sum", [(2, True), (1, False)])
def test_residual_of_the_averaged_block(nLayers, more_than_sum):
    """Move the two children against each other at fixed a + b (pixels and residuals). With two reinforce
    layers the averaged residual changes: the second layer reads a parent that went through the
    non-linearity in an order-dependent state. With one layer it is the average of a linear map over
    both orders, a function of a + b only; the activated output depends on more in both cases."""
    block = make_block(nLayers=nLayers, symmetric_output=True)
    block.eval()
    block.setGhostBatches(0)
    x, xx, x0, xx0 = block_inputs()
    delta = torch.randn(BS, D, P, generator=torch.Generator().manual_seed(5))
    shift = torch.stack([delta, -delta], dim=3).reshape(BS, D, 2 * P)
    with torch.no_grad():
        y, y0 = block(x, xx, x0, xx0)
        z, z0 = block(x + shift, xx, x0 + shift, xx0)
    assert not torch.allclose(y, z, atol=1e-3)
    assert torch.allclose(y0, z0, atol=1e-5) != more_than_sum


# ----------------------------------------------------------------------------------- the network
@pytest.mark.parametrize("reflect_eta", [False, True])
@pytest.mark.parametrize("variant", SYMMETRIC)
def test_jet_exchange_invariance(variant, reflect_eta):
    model, x = build(variant, reflect_eta)
    with torch.no_grad():
        for mode in ("train", "eval"):
            model.train(
                mode == "train"
            )  # train: 4 ghost batches, statistics of the batch itself

            def forward(
                inp,
            ):  # a copy, so that every forward starts from the same GBN state
                return copy.deepcopy(model)(inp)

            out = forward(x)
            for perm, views in swaps_for(reflect_eta):
                swapped = forward(permuted(x, perm))
                assert torch.allclose(swapped["logits"], out["logits"], atol=1e-5), (
                    mode,
                    perm,
                )
                assert torch.allclose(
                    swapped["views"]["HH"], out["views"]["HH"][:, views], atol=1e-5
                ), (mode, perm)


@pytest.mark.parametrize("variant", ["ordered-input", "ordered-output"])
def test_ordered_dijets_are_not_exchange_invariant(variant):
    """Sensitivity guard: with ordered dijets (the published default, and ordered-output) the same check fails."""
    model, x = build(variant)
    with torch.no_grad():
        for mode in ("train", "eval"):
            model.train(mode == "train")
            out = copy.deepcopy(model)(x)
            for perm, _ in SWAPS:
                swapped = copy.deepcopy(model)(permuted(x, perm))
                assert not torch.allclose(
                    swapped["logits"], out["logits"], atol=1e-3
                ), (mode, perm)


@pytest.mark.parametrize("variant", VARIANTS)
def test_single_level_exchange(variant):
    """Each level on its own block, with the child pixels the network would feed it replaced by random
    ones: exchanging the two children of every candidate leaves ``input`` and ``output`` blocks
    unchanged and changes ``ordered`` blocks."""
    model, _ = build(variant)
    model.eval()
    g = torch.Generator().manual_seed(7)
    for node, mode in zip(("H1", "HH"), VARIANTS[variant]):
        n_cand = model.tables["HH"].nodes[node].n
        x0 = torch.randn(BS, D, 2 * n_cand, generator=g)
        xx0 = torch.randn(BS, D, n_cand, generator=g)
        swap = [i ^ 1 for i in range(2 * n_cand)]
        with torch.no_grad():
            a = model.resnet[node](torch.relu(x0), torch.relu(xx0), x0, xx0)
            b = model.resnet[node](
                torch.relu(x0)[:, :, swap], torch.relu(xx0), x0[:, :, swap], xx0
            )
        a, b = (torch.cat(t, 1) if isinstance(t, tuple) else t for t in (a, b))
        assert torch.allclose(a, b, atol=1e-5) == (mode != "ordered"), (node, mode)


def test_parameter_counts():
    """``output`` has the parameters of ``ordered`` (same names and shapes); ``input`` adds its fixed,
    non-trainable sym / antisym kernels (2 x 2 x d x 2 = 64 entries per node for d = 8)."""
    total, trainable, keys = {}, {}, {}
    for v in VARIANTS:
        model = CoReNet(spec_of(v), device="cpu")
        total[v] = sum(p.numel() for p in model.parameters())
        trainable[v] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        keys[v] = {k: tuple(t.shape) for k, t in model.state_dict().items()}
    assert len(set(trainable.values())) == 1 and trainable["ordered-input"] == 1444
    assert total == {
        "ordered-input": 1508,
        "output-input": 1508,
        "ordered-output": 1444,
        "output-output": 1444,
        "input-input": 1572,
    }
    assert (
        keys["output-input"] == keys["ordered-input"]
    )  # leaves ordered -> output: the published state dict
    assert keys["output-output"] == keys["ordered-output"]  # leaves ordered -> output
    fixed = {k for k in keys["ordered-input"] if ".sym." in k or ".antisym." in k}
    assert len(fixed) == 4 and all(k.startswith("resnet.HH.") for k in fixed)
    assert {k: s for k, s in keys["ordered-input"].items() if k not in fixed} == keys[
        "ordered-output"
    ]


@pytest.mark.parametrize("variant", ["output-output", "output-input"])
def test_running_statistics_do_not_depend_on_the_presentation(variant, steps=5):
    """N optimiser steps (4 ghost batches) on batches presented as (a, b) or as (b, a): every buffer and
    parameter stays finite and the two networks agree (to float rounding; the sums run in another order)."""
    torch.manual_seed(0)
    m1 = CoReNet(spec_of(variant), device="cpu")
    x = make_inputs()
    m1.updateMeanStd(x)
    m1.initMeanStd()
    m2 = copy.deepcopy(m1)
    y = (torch.arange(64) % 2).long()
    for model, perm in ((m1, [0, 1, 2, 3]), (m2, [1, 0, 3, 2])):
        model.train()
        model.setGhostBatches(4)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        for i in range(steps):
            opt.zero_grad()
            out = model(permuted(make_inputs(seed=20 + i), perm))
            torch.nn.functional.cross_entropy(out["logits"], y).backward()
            opt.step()
    s1, s2 = m1.state_dict(), m2.state_dict()
    stats = [k for k in s1 if k.endswith((".m", ".s"))]
    assert len(stats) > 20
    for k in s1:
        assert torch.isfinite(s1[k].float()).all(), k
        assert torch.allclose(s1[k].float(), s2[k].float(), atol=1e-4, rtol=1e-4), k
    # the running statistics moved away from their initial values (0 / 1) in the reinforce layers
    assert not torch.allclose(s1["resnet.H1.reinforce.1.conv.m"], torch.zeros(1))


# ----------------------------------------------------------------------------------- default = main
_TRAJECTORY = r"""
import math, sys, torch, yaml
import corenet
from corenet.models.config import parse_config
from corenet.models.network import CoReNet

def make_inputs(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    def jets(k):
        pt = 30 + 120 * torch.rand(n, k, generator=g)
        eta = 4.8 * torch.rand(n, k, generator=g) - 2.4
        phi = math.tau * torch.rand(n, k, generator=g) - math.pi
        m = 5 + 20 * torch.rand(n, k, generator=g)
        return torch.stack([pt, eta, phi, m, torch.ones(n, k)], dim=1)
    event = torch.stack([torch.full((n,), 12.0), 200 + 400 * torch.rand(n, generator=g)], dim=1)
    return {"b": jets(4), "other": jets(8), "event": event}

torch.manual_seed(0)
model = CoReNet(parse_config(yaml.safe_load(open(sys.argv[1]))), device="cpu")
out = {"file": corenet.__file__, "init": {k: v.clone() for k, v in model.state_dict().items()}}
x = make_inputs()
model.updateMeanStd(x); model.initMeanStd()
model.train(); model.setGhostBatches(4)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
y = (torch.arange(64) % 2).long()
losses = []
for i in range(5):
    opt.zero_grad()
    res = model(make_inputs(seed=20 + i))
    loss = torch.nn.functional.cross_entropy(res["logits"], y)
    loss.backward(); opt.step(); losses.append(loss.detach())
out["losses"] = torch.stack(losses)
out["trained"] = {k: v.clone() for k, v in model.state_dict().items()}
model.eval()
with torch.no_grad():
    res = model(x)
out["logits"], out["views"], out["event"] = res["logits"], res["views"]["HH"], res["event"]
torch.save(out, sys.argv[2])
"""


@pytest.mark.skipif(
    not (MAIN / "src" / "corenet").is_dir(),
    reason="set CORENET_MAIN_REPO to an unmodified checkout of the package",
)
def test_defaults_equal_unmodified_main(tmp_path):
    """Same seed -> identical initial state dict (keys, shapes, values); 5 Adam steps in train mode with
    ghost batches -> identical losses, weights and running statistics; identical eval-mode outputs. Each
    code base runs in its own interpreter on examples/hh4b/hh4b.yaml (which sets no pair_symmetry)."""
    results = {}
    for name, src in (("main", MAIN / "src"), ("this", repo / "src")):
        env = {
            **os.environ,
            "PYTHONPATH": f"{src}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        }
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        out = tmp_path / f"{name}.pt"
        subprocess.run(
            [sys.executable, "-c", _TRAJECTORY, str(CFG), str(out)],
            check=True,
            env=env,
            cwd=tmp_path,
        )
        results[name] = torch.load(out)
    ref, new = results["main"], results["this"]
    assert Path(ref["file"]).is_relative_to(MAIN) and Path(new["file"]).is_relative_to(
        repo
    )
    for stage in ("init", "trained"):
        assert list(ref[stage]) == list(new[stage]), stage
        for k in ref[stage]:
            assert torch.equal(ref[stage][k], new[stage][k]), (stage, k)
    for k in ("losses", "logits", "views", "event"):
        assert torch.equal(ref[k], new[k]), k
    # and the unmodified weights load strictly into the default network and into output-input (same keys)
    for variant in (None, "output-input"):
        CoReNet(spec_of(variant, reflect_eta=True), device="cpu").load_state_dict(
            ref["trained"], strict=True
        )
