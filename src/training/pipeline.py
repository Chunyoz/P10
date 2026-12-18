"""P10 training pipeline: parents, source geometry, BP teacher and student."""

import json
from pathlib import Path
import numpy as np
import torch
from ..protocol import BUDGET
from ..inputs.sampling import group_mean
from ..features.spectra import b01_features, r00_features, a_features
from ..features.scaling import fit_scale, apply_scale
from ..models.r00 import r00_hidden
from ..teacher.belief_propagation import rooted_tree
from ..teacher.targets import soft_targets
from .parents import parent
from .student import train_student, make_student
from .runtime import cpu_state, atomic_torch_save


@torch.no_grad()
def frozen_source_features(source, b01, b01_scale, r00, r00_scale, a):
    """Build only legal source evidence with frozen CPU inference, as used by P10."""
    raw = source.raw
    x, geo = b01_features(raw, "cpu")
    x = apply_scale(x, b01_scale, 8)
    batch = 160 if source.profile == "h1" else 192
    hidden = torch.cat([b01.encode(v) for v in x.split(batch)])
    left = b01.bits(hidden)
    g = torch.as_tensor(source.group)
    center = group_mean(apply_scale(geo, fit_scale(geo, g, 0.07), 8), g)
    tree = rooted_tree(center.numpy(), group_mean(hidden, g), b01)
    right = r00_hidden(r00, apply_scale(r00_features(raw), r00_scale, 12))
    a_native = []
    for i in range(0, len(raw), 96):
        z = torch.as_tensor(a_features(raw[i : i + 96]))
        a_native.append(a(z))
    return left, torch.cat(a_native), right.numpy(), tree


def train_p10(source, out, seed, device, parents=None, smoke=False):
    """Full P10 stage-by-stage; only the source packet is accepted."""
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = {name: 3 for name in BUDGET} if smoke else BUDGET
    parent_dir = Path(parents) if parents else out / "parents"
    b01, bs = parent("b01", source, seed, budgets["b01"], device, parent_dir, parents is None)
    r00, rs = parent("r00", source, seed, budgets["r00"], device, parent_dir, parents is None)
    a, _ = parent("a", source, seed, budgets["a"], device, parent_dir, parents is None)
    left, a_native, z, tree = frozen_source_features(source, b01, bs, r00, rs, a)
    target, catalog, pi = soft_targets(
        left, a_native, source.group, source.label, source.known_codes, source.profile, tree
    )
    # This artifact is source-only and can be used for private audit.
    np.savez_compressed(
        out / "teacher.npz",
        catalog=catalog,
        posterior=pi,
        target=target,
        order=tree[0],
        parent=tree[1],
        weight=tree[2],
    )
    head, mu, std, draw = train_student(
        z,
        target,
        source.group,
        source.label,
        source.known_codes,
        seed,
        budgets["student"],
        source.profile,
    )
    student = make_student(r00, rs, head, mu, std)
    meta = {
        "method": "P10",
        "profile": source.profile,
        "seed": seed,
        "known_codes": list(source.known_codes),
        "source_sha256": source.fingerprint,
        "budget": budgets,
        "smoke": bool(smoke),
        "catalog": catalog.tolist(),
        "student_parameters": 772,
        "graph_trainable_parameters": 0,
        "student_draw_sha256": draw,
        "parent_device": str(device),
        "student_device": "cpu",
        "parent_source": "existing" if parents else "cold or same-run stage checkpoint",
    }
    atomic_torch_save(out / "model.pt", {"metadata": meta, "model": cpu_state(student)})
    (out / "training.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out / "model.pt"
