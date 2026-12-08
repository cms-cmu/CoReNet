"""Exchange symmetry of the two b jets of a Higgs candidate on the HH -> 4b example configuration
(examples/hh4b/hh4b.yaml) with ``training.pair_symmetry: {leaves: input}``: every two-body node with
interchangeable children (H1, HH) uses the fixed symmetric / antisymmetric projections, so the outputs do
not depend on the order in which the two jets of a dijet are presented.

Random inputs in the loader contract: role tensors (n, len(features) + 1, slots) with the presence flag
last, event scalars (n, 2); eval mode, 0 ghost batches. Swapping the b slots 0 and 1 (or 2 and 3) keeps
every dijet; the pairings {02|13} and {03|12} trade places, so the logits are unchanged and views/HH are
permuted accordingly. `reflect_eta` keys on slot 0 of the first role by convention, so with it on only
slots 2 and 3 are swapped.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from corenet.models.config import parse_config
from corenet.models.network import CoReNet

repo = Path(__file__).resolve().parent.parent
CFG = repo / "examples" / "hh4b" / "hh4b.yaml"

# b-slot permutation -> permutation of the views {01|23}, {02|13}, {03|12}
SWAPS = [
    ([1, 0, 2, 3], [0, 2, 1]),
    ([0, 1, 3, 2], [0, 2, 1]),
    ([1, 0, 3, 2], [0, 1, 2]),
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


def build(reflect_eta=False):
    cfg = yaml.safe_load(CFG.read_text())
    cfg["training"]["reflect_eta"] = reflect_eta
    cfg["training"]["pair_symmetry"] = {"leaves": "input"}
    torch.manual_seed(0)
    model = CoReNet(parse_config(cfg), device="cpu")
    x = make_inputs()
    model.updateMeanStd(x)
    model.initMeanStd()
    model.eval()
    model.setGhostBatches(0)
    return model, x


def test_symmetric_pair_on_every_two_body_node():
    model, _ = build()
    for node in ("H1", "HH"):
        assert all(r.symmetric_pair for r in model.resnet[node].reinforce), node


@pytest.mark.parametrize("reflect_eta", [False, True])
def test_jet_exchange_invariance(reflect_eta):
    model, x = build(reflect_eta)
    swaps = SWAPS if not reflect_eta else [s for s in SWAPS if s[0][0] == 0]
    with torch.no_grad():
        out = model(x)
        for perm, views in swaps:
            xs = dict(x)
            xs["b"] = x["b"][:, :, perm]
            swapped = model(xs)
            assert torch.allclose(swapped["logits"], out["logits"], atol=1e-5), perm
            assert torch.allclose(
                swapped["views"]["HH"], out["views"]["HH"][:, views], atol=1e-5
            ), perm
