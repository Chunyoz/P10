"""Cold-fit and reuse source-matched B01, R00 and D31-A parent models."""

from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ..protocol import codebook
from ..inputs.sampling import right_draws, pair_schedule
from ..features.spectra import b01_features, r00_features, a_features
from ..features.scaling import fit_scale, apply_scale, a_scale
from ..models.b01 import B01
from ..models.r00 import r00_model
from ..models.a import AEncoder
from .runtime import cpu_state, atomic_torch_save, mean_loss, optimize


def b01_pair_loss(model, x, states, schedule, unique, pair_rows, indices, weights):
    windows = indices[unique.long()]
    public_count = len(pair_rows)
    pair_count = public_count // 2
    n_views = len(schedule) - public_count
    encoded = model.encode(torch.cat((x[windows.flatten()], x[schedule[public_count:].long()])))
    hidden = encoded[:-n_views].reshape(*windows.shape, 4, 32)
    averaged = (hidden * weights[unique.long(), :, None, None]).sum(1)
    left, right = averaged[pair_rows.long()].chunk(2)
    same = torch.arange(pair_count, device=x.device) % 2 == 0
    pair = F.binary_cross_entropy_with_logits(model.agreement(left, right), same.float())
    bits = F.binary_cross_entropy_with_logits(
        model.bits(encoded[-n_views:-52]), states[schedule[:public_count].long()]
    )
    u, v = model.bits(encoded[-52:]).sigmoid().chunk(2)
    return pair + bits + 0.25 * F.mse_loss(u, v)


def fit_b01(source, seed, steps, device):
    torch.manual_seed(seed)
    # torch FFT and quantile may not be available on all MPS versions.
    transform_device = device if device.type == "cuda" else torch.device("cpu")
    x, _ = b01_features(source.raw, transform_device)
    g = torch.as_tensor(source.group, device=transform_device)
    scale = fit_scale(x, g, 0.07)
    x = apply_scale(x, scale, 8).to(device)
    model = B01().to(device)
    draws, unique, pair_rows, win_ids, weights = pair_schedule(
        source.group, source.label, seed, steps, len(source.known_codes), device
    )
    public_bits = codebook(device)[torch.as_tensor(source.known_codes, device=device)]
    states = public_bits[torch.as_tensor(source.label, device=device).clamp_min(0)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.001)
    for i in range(steps):
        loss = b01_pair_loss(model, x, states, draws[i], unique[i], pair_rows[i], win_ids, weights)
        optimize(optimizer, loss)
        mean_loss("B01", i + 1, steps, loss)
    return model.eval(), tuple(x.detach().cpu() for x in scale)


def response_loss(model, targets, codes):
    loss = 0.0
    sides = targets.split((160, 240), -1)
    for part, own, other, truth in zip(model, sides, reversed(sides), (codes // 4, codes % 4)):
        bits, amp = part.encoder(own).chunk(2, -1)
        logp = F.logsigmoid(bits) @ part.mask.T + F.logsigmoid(-bits) @ (1 - part.mask.T)
        strength = F.softplus(amp)[:, :, None, :] * part.mask
        prediction = (
            part.baseline(other)[:, :, None, :] + part.mask @ part.offset + strength @ part.effect
        )
        noise = 0.15 + F.softplus(part.noise)
        residual = (own.flip(1)[:, :, None, :] - prediction) / noise
        ll = -(noise.log() + 1.5 * torch.log1p(0.5 * residual.square())).mean(-1)
        n = len(truth)
        row = torch.arange(n, device=truth.device)
        loss = loss - logp[:n].mean(1)[row, truth].mean() - ll[:n].mean(1)[row, truth].mean()
        loss = loss - (logp[n:] + 6 * ll[n:]).logsumexp(2).mean() / 6
    return loss


def fit_r00(source, seed, steps, device):
    torch.manual_seed(seed)
    td = device if device.type == "cuda" else torch.device("cpu")
    targets = r00_features(source.raw).to(td)
    g = torch.as_tensor(source.group, device=td)
    scale = fit_scale(targets.mean(1), g, 0.15)
    targets = apply_scale(targets, scale, 12).to(device)
    model = r00_model().to(device)
    draw = torch.as_tensor(
        right_draws(source.group, source.label, seed, steps, len(source.known_codes)), device=device
    )
    codes = torch.as_tensor(np.repeat(source.known_codes, 5), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.0003)
    for i in range(steps):
        loss = response_loss(model, targets[draw[i]], codes)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0, error_if_nonfinite=True)
        optimizer.step()
        mean_loss("R00", i + 1, steps, loss)
    return model.eval(), tuple(x.detach().cpu() for x in scale)


def fit_a(source, seed, steps, device):
    d = a_features(source.raw, quantum=True)
    model = AEncoder(seed)
    median, scale = a_scale(d, source.group)
    model.front.loc.copy_(median)
    model.front.scale.copy_(scale)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = model.to(device)
    data = torch.as_tensor(d, device=device)
    n_public = len(source.known_codes) * 5
    batch = n_public + 32
    draw = torch.as_tensor(
        right_draws(source.group, source.label, seed, steps, len(source.known_codes)), device=device
    )
    rng = np.random.default_rng(seed + 43219)
    snr = rng.uniform(35.0, 65.0, size=(steps, batch, 1, 10, 1, 1)).astype("f")
    snr[rng.random((steps, batch)) < 0.5] = 300.0
    log_amp = torch.from_numpy(-snr * np.float32(np.log(10.0) / 10.0)).to(device)
    codes = torch.as_tensor(np.repeat(source.known_codes, 5), device=device)
    parameters = [
        p for module in (model.tower, model.aux, model.front) for p in module.parameters()
    ]
    optimizer = torch.optim.AdamW(
        parameters, lr=0.0005, weight_decay=0.0003, fused=device.type == "cuda"
    )
    for i in range(steps):
        loss = model.objective(data[draw[i]], log_amp[i], codes)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 4.0, foreach=False, error_if_nonfinite=True)
        optimizer.step()
        mean_loss("A", i + 1, steps, loss)
    return model.eval(), ()


def parent_dependency(source, seed, stage, steps):
    return {
        "source_sha256": source.fingerprint,
        "profile": source.profile,
        "seed": seed,
        "stage": stage,
        "steps": steps,
    }


def parent(stage, source, seed, steps, device, parent_dir, allow_train):
    path = Path(parent_dir) / f"{stage}.pt"
    dependency = parent_dependency(source, seed, stage, steps)
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["dependency"] != dependency:
            raise ValueError(
                f"Parent checkpoint has different source, seed, profile or budget: {stage}"
            )
        model = B01() if stage == "b01" else r00_model() if stage == "r00" else AEncoder(seed)
        model.load_state_dict(state["model"], strict=True)
        print(f"Loaded {stage} parent", flush=True)
        return model.eval(), state["stats"]
    if not allow_train:
        raise FileNotFoundError(f"Missing parent: {path}")
    train = {"b01": fit_b01, "r00": fit_r00, "a": fit_a}[stage]
    model, stats = train(source, seed, steps, device)
    atomic_torch_save(path, {"dependency": dependency, "model": cpu_state(model), "stats": stats})
    return model.cpu(), stats
