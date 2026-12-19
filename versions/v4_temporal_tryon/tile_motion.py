"""Batched local phase correlation. NumPy reference or CuPy on the H100."""
import cv2
import numpy as np


class TileMotion:
    def __init__(self, xp=np):
        self.xp = xp
        self.window = xp.asarray(np.outer(np.hanning(64), np.hanning(64)), dtype=xp.float32)

    def __call__(self, source, current):
        xp = self.xp
        h, w = current.shape[:2]
        rows, cols = (h + 31) // 32, (w + 31) // 32
        gray = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (source, current)])
        padded = xp.pad(xp.asarray(gray, dtype=xp.float32),
                        ((0, 0), (16, rows*32-h+16), (16, cols*32-w+16)), mode="edge")
        # Overlapping 64px windows centered on a 32px lattice.
        n, y, x = padded.strides
        tiles = xp.lib.stride_tricks.as_strided(
            padded, shape=(2, rows, cols, 64, 64), strides=(n, 32*y, 32*x, y, x))
        spectra = xp.fft.rfft2((tiles - tiles.mean(axis=(-1, -2), keepdims=True)) * self.window)
        cross = spectra[0] * spectra[1].conj()
        corr = xp.fft.irfft2(cross / xp.maximum(xp.abs(cross), 1e-6))
        peak = corr.reshape(rows, cols, -1).argmax(axis=-1)
        offsets = xp.stack((peak % 64, peak // 64), axis=-1)
        flow = ((offsets + 32) % 64 - 32).astype(xp.float32)
        # The host read synchronizes CUDA; the benchmark includes both transfers.
        if xp is not np:
            flow = xp.asnumpy(flow)
        return cv2.resize(flow, (cols*32, rows*32))[:h, :w]
