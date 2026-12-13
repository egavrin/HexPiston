"""Independent reader for the v81 Q4_K tiles produced by pack-dflash.py.

Exercise all 32 lanes, the high scale bits and both nibbles. A wrong group
order, a bad sign on the affine offset or a confused channel stride can
produce finite but useless activations throughout the graph.
"""
import numpy as np


def decode_q4_k(data, n, k):
    tiles = data.reshape(n // 32, k // 256, 4608)
    d = tiles[..., :128].copy().view("<f2").astype(np.float32).reshape(*tiles.shape[:2], 2, 32)
    d = d.transpose(0, 3, 1, 2)
    planes = tiles[..., 128:].reshape(*tiles.shape[:2], 35, 32, 4)
    rows = planes.transpose(0, 3, 1, 2, 4).reshape(*d.shape[:3], 140)
    scales, q = rows[..., :12], rows[..., 12:]
    out = np.empty((*d.shape[:3], 8, 32), dtype=np.float32)
    for i in range(8):
        if i < 4:
            s = scales[..., i] & 63
            m = scales[..., i+4] & 63
        else:
            s = (scales[..., i+4] & 15) | ((scales[..., i-4] >> 6) << 4)
            m = (scales[..., i+4] >> 4) | ((scales[..., i] >> 6) << 4)
        start = i // 2 * 32
        codes = (q[..., start:start+32] >> (4 * (i % 2))) & 15
        out[..., i, :] = (d[..., 0] * s)[..., None] * codes - (d[..., 1] * m)[..., None]
    return out.reshape(n, k)
