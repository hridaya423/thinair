"""The one room every stem lives in: York Minster (OpenAIR, CC BY 4.0), measured in the nave."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal

import dsp
from dsp import SR

MINSTER_RT = 6.5


class Room:
    def __init__(self, source):
        ir = dsp.load(Path(source) / "ir" / "york-minster.wav", mono=False)
        direct = int(np.argmax(np.abs(ir).max(axis=1)))
        ir = ir[direct + int(0.004 * SR):]
        ir[: int(0.006 * SR)] *= np.linspace(0, 1, int(0.006 * SR), dtype=np.float32)[:, None]
        self.ir = dsp.butter(ir, 75, "highpass")

    @lru_cache(maxsize=None)
    def impulse(self, rt):
        """The measured response with its decay shortened from about MINSTER_RT seconds to `rt`, unit energy."""
        t = np.arange(len(self.ir)) / SR
        extra = max(0.0, 60 / rt - 60 / MINSTER_RT)
        ir = self.ir * dsp.gain(-extra * t).astype(np.float32)[:, None]
        tail = int(0.5 * SR)
        ir[-tail:] *= np.linspace(1, 0, tail, dtype=np.float32)[:, None] ** 2
        return ir / np.sqrt(np.mean(np.sum(ir.astype(np.float64) ** 2, axis=0)))

    def wet(self, x, rt, loop, channel=0, predelay=0.02):
        """Reverb of x (mono -> mono from one side of the pair, stereo -> stereo). loop=True convolves circularly."""
        ir = self.impulse(rt)
        ir = np.concatenate([np.zeros((int(predelay * SR), 2), dtype=np.float32), ir])
        if x.ndim == 1:
            return convolve(x, ir[:, channel], loop)
        left = x[:, 0] + 0.3 * x[:, 1]
        right = x[:, 1] + 0.3 * x[:, 0]
        return np.stack([convolve(left, ir[:, 0], loop), convolve(right, ir[:, 1], loop)], axis=1) / np.sqrt(1.09)

    def place(self, x, distance, rt, loop, channel=0):
        """Direct sound plus room. distance 0 (at the lectern) .. 1 (the far end of the nave)."""
        direct = dsp.filtered(x, loop, lambda s: dsp.shelf(s, 5000, -4 * distance)) * float(dsp.gain(-5 * distance))
        wet = self.wet(x, rt, loop, channel, predelay=0.05 - 0.038 * distance)
        wet = dsp.filtered(wet, loop, lambda s: dsp.shelf(s, 7000, -2 * distance))
        return direct + wet * float(dsp.gain(-10 + 12 * distance))


def convolve(x, h, loop):
    if loop:
        n = len(x)
        folded = np.zeros(n)
        for start in range(0, len(h), n):
            part = h[start:start + n]
            folded[: len(part)] += part
        return np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(folded), n).astype(np.float32)
    return signal.fftconvolve(x, h).astype(np.float32)[: len(x)]
