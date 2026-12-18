"""B01, R00 and A registered window transforms."""

import numpy as np
import torch
from ..protocol import SAMPLE_RATE


EDGES = np.array([1, 3, 5, 7, 9, 12, 15, 19, 24, 32, 44, 60, 84, 120, 180, 280, 513])


def b01_features(raw, device="cpu"):
    """Whole-window band log-power: four sensor families and ten-channel graph geometry."""
    edge = np.linspace(25, 625, 17)
    freq = np.fft.rfftfreq(2048, 1 / SAMPLE_RATE)
    mask = torch.as_tensor(
        ((freq[:, None] >= edge[:-1]) & (freq[:, None] < edge[1:])).astype("f"), device=device
    )
    wind = torch.hann_window(2048, device=device)
    rows, geometry = [], []
    for i in range(0, len(raw), 64):
        x = torch.as_tensor(np.array(raw[i : i + 64]), device=device)
        power = (
            torch.fft.rfft(x * wind[None, :, None], dim=1).abs().square() / wind.square().sum()
        ).transpose(1, 2) @ mask
        families = torch.stack(
            [
                power[:, :3].mean(1),
                power[:, 3:6].mean(1),
                power[:, 6::2].mean(1),
                power[:, 7::2].mean(1),
            ],
            1,
        )
        rows.append((families + 1e-12).log10())
        geometry.append((power + 1e-12).log10().flatten(1))
    return torch.cat(rows), torch.cat(geometry)


def r00_features(raw):
    """Two halves, ten channels, 16 active bands padded to 40 per channel.

    Electrical channels are the three symmetrical components of each current
    and voltage family. Mechanical channels retain their original order.
    """
    taper = np.hanning(1024)
    rotate = np.exp(2j * np.pi / 3)
    seq = np.array([[1, 1, 1], [1, rotate, rotate ** 2], [1, rotate ** 2, rotate]]) / 3
    result = []
    for i in range(0, len(raw), 32):
        x = np.asarray(raw[i : i + 32], dtype="float64").reshape(-1, 2, 1024, 10)
        fft = np.fft.rfft((x - x.mean(2, keepdims=True)) * taper[None, None, :, None], axis=2) * (
            2 / taper.sum()
        )
        electric = np.concatenate((fft[..., :3] @ seq, fft[..., 3:6] @ seq), -1)
        power = np.abs(np.concatenate((fft[..., 6:], electric), -1)) ** 2
        bands = np.stack([power[:, :, a:b].mean(2) for a, b in zip(EDGES[:-1], EDGES[1:])], -1)
        padded = np.zeros((len(x), 2, 10, 40), dtype=np.float32)
        padded[..., :16] = np.log(bands.clip(1e-22)).astype("float32")
        result.append(padded.reshape(len(x), 2, 400))
    return torch.as_tensor(np.concatenate(result))


def a_features(raw, quantum=False):
    """A's independent long FFT plus nine short STFT frames for each half.

    Only training uses the original int16 log-power cache (step 1/512).
    Native evidence uses the unquantized transform.
    """

    def band_power(x):
        window = np.hanning(x.shape[-1])
        fft = np.fft.rfft(x * window, n=1024, axis=-1) * (2 / window.sum())
        power = np.abs(fft) ** 2
        bands = np.add.reduceat(power, EDGES[:-1], axis=-1) / np.diff(EDGES)
        return np.log(bands.clip(1e-22)).astype("f")

    features = []
    for i in range(0, len(raw), 96):
        z = raw[i : i + 96].reshape(-1, 2, 1024, 10).transpose(0, 1, 3, 2).astype("d")
        z = z - z.mean(-1, keepdims=True)
        long = band_power(z)
        short = band_power(np.lib.stride_tricks.sliding_window_view(z, 512, axis=-1)[..., ::64, :])
        x = np.concatenate((long[:, :, :, None, :], short), 3)
        if quantum:
            if np.max(abs(x)) >= 63:
                raise ValueError("Log-power magnitude exceeds the registered int16 cache range.")
            x = np.rint(x * 512).astype("int16").astype("f") / 512
        # Mechanical 4, electrical 6 as expected by the two A towers.
        features.append(x[:, :, [6, 7, 8, 9, 0, 1, 2, 3, 4, 5]])
    return np.concatenate(features)
