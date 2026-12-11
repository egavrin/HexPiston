"""Vectorized evaluation of the mathematical rules in ONNX DequantizePacked."""
import functools
import json
from pathlib import Path

import numpy as np

from shards import FORMATS


@functools.lru_cache(maxsize=1)
def grids():
    tables = json.loads(Path(__file__).with_name("codebooks.json").read_text())
    result = {}
    for name, (width, values, bits, encoded) in tables.items():
        packed = np.frombuffer(bytes.fromhex(encoded), np.uint8)
        codes = (packed[:, None] >> np.arange(0, 8, bits)) & ((1 << bits) - 1)
        result[name] = np.asarray(values, np.float32)[codes].reshape(-1, width)
    return result


def planes(packed, bits, group):
    data = packed.reshape(len(packed), -1, 1, group)
    shifts = np.arange(0, 8, bits, dtype=np.uint8)[None, None, :, None]
    return ((data >> shifts) & ((1 << bits) - 1)).reshape(len(data), -1)


def decode(payload, kind):
    _, count, size = FORMATS[kind]
    b = np.frombuffer(payload, np.uint8).reshape(-1, size)
    if kind == 0:
        return b.view("<f4").ravel()
    if kind == 30:
        return (b.view("<u2").astype("<u4") << 16).view("<f4").ravel()
    d = None if kind in (14, 29) else b[:, :2].view("<f2").astype(np.float32)
    if kind == 8:
        return (d * b[:, 2:].view(np.int8)).ravel()
    if kind == 2:
        return (d * (planes(b[:, 2:], 4, 16).astype(np.float32) - 8)).ravel()
    if kind == 20:
        values = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], np.float32)
        return (d * values[planes(b[:, 2:], 4, 16)]).ravel()
    j = np.arange(count)
    if kind in (12, 13):
        g = j // 32
        s = b[:, 4:16]
        scale = np.concatenate((s[:, :4] & 63, (s[:, 8:] & 15) | ((s[:, :4] >> 6) << 4)), axis=1)
        minimum = np.concatenate((s[:, 4:8] & 63, (s[:, 8:] >> 4) | ((s[:, 4:8] >> 6) << 4)), axis=1)
        q = planes(b[:, -128:], 4, 32)
        if kind == 13:
            q |= planes(b[:, 16:48], 1, 32) << 4
        dmin = b[:, 2:4].view("<f2").astype(np.float32)
        return ((d * scale[:, g]) * q - (dmin * minimum[:, g])).ravel()
    if kind == 14:
        q = planes(b[:, :128], 4, 64) | (planes(b[:, 128:192], 2, 32) << 4)
        scale = b[:, 192:208].view(np.int8)
        d = b[:, 208:].view("<f2").astype(np.float32)
        return ((d * scale[:, j // 16]) * (q.astype(np.int16) - 32)).ravel()
    if kind == 23:
        group = j // 32
        high = b[:, 2:4].view("<u2")
        scale = ((b[:, 4 + group // 2] >> (4 * (group % 2))) & 15) + 16 * ((high >> (2 * group)) & 3) - 32
        values = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], np.float32)
        return ((d * scale.astype(np.float32)) * values[planes(b[:, 8:], 4, 16)]).ravel()
    return decode_iq(b, kind, d)


def decode_iq(b, kind, d):
    i = np.arange(32)
    g, lane = i // 4, i % 4
    if kind in (19, 29):
        if kind == 29:
            w = b[:, 48:56].view("<u2")
            raw_d = np.bitwise_or.reduce((w >> 12) << (4 * np.arange(4)), axis=1).astype("<u2")
            d = raw_d.view("<f2").astype(np.float32)[:, None]
            high = (b[:, 32 + i // 2] >> (4 * (i % 2))) & 15
            index = b[:, :32] + 256 * (high & 7)
            factor = 1 + 2 * ((w[:, g // 2] >> (6 * (g % 2) + 3 * (lane // 2))) & 7)
            negative = high & 8
        else:
            high = b[:, 34:50].view("<u2")[:, g].astype(np.int32)
            index = b[:, 2:34] + 256 * ((high >> (3 * lane)) & 7)
            factor = 1 + 2 * ((high >> 12) & 7)
            negative = high & 32768
        delta = np.where(negative, np.float32(-0.125), np.float32(0.125))
        values = grids()["iq1s_grid"][index] + delta[:, :, None]
        return ((d * factor.astype(np.float32))[:, :, None] * values).ravel()
    if kind in (16,18):
        if kind == 16:
            groups = b[:, 2:66].reshape(-1, 8, 8)
            aux = groups[:, :, 4:].copy().view("<u4").reshape(-1, 8)
            index = groups[:, :, :4].reshape(-1, 32)
            values = grids()["iq2xxs_grid"][index]
            unit = 0.25
        else:
            aux = b[:, 66:98].view("<u4")
            values = grids()["iq3xxs_grid"][b[:, 2:66]].reshape(-1, 32, 8)
            unit = 0.5
        scales = (d * ((aux[:, g] >> 28).astype(np.float32) + 0.5)) * unit
        signs = (aux[:, g] >> (7 * lane)) & 127
    elif kind == 17:
        words = b[:, 2:66].view("<u2")
        index = words & 511
        values = grids()["iq2xs_grid"][index]
        signs = words >> 9
        scale_code = (b[:, 66 + g] >> (4 * (lane // 2))) & 15
        scales = (d * (0.5 + scale_code.astype(np.float32))) * 0.25
    elif kind == 22:
        index = b[:, 2:34] + 256 * ((b[:, 66 + g] >> (2 * lane)) & 3)
        values = grids()["iq2s_grid"][index]
        signs = b[:, 34:66]
        scale_code = (b[:, 74 + g] >> (4 * (lane // 2))) & 15
        scales = (d * (0.5 + scale_code.astype(np.float32))) * 0.25
    elif kind == 21:
        k = np.arange(64)
        index = b[:, 2:66] + 256 * ((b[:, 66 + k // 8] >> (k % 8)) & 1)
        values = grids()["iq3s_grid"][index].reshape(-1, 32, 8)
        signs = b[:, 74:106]
        scale_code = (b[:, 106 + g // 2] >> (4 * (g % 2))) & 15
        scales = d * (1 + 2 * scale_code).astype(np.float32)
    else:
        raise ValueError(f"unknown IQ type {kind}")
    signs = signs.astype(np.uint8)
    bits = np.unpackbits(signs[:, :, None], axis=-1, bitorder="little")
    if kind in (16, 17, 18):
        bits[:, :, 7] = bits[:, :, :7].sum(axis=-1) % 2
    sign = 1 - 2 * bits.astype(np.int8)
    return ((scales[:, :, None] * values) * sign).ravel()
