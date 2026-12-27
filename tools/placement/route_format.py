"""Read and validate the QWRT format used by placement tools."""

import struct

import numpy as np


LAYERS, EXPERTS, RANKS = 40, 256, 8
ROW_BYTES = 1 + LAYERS * RANKS


def read_routes(path):
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] not in (b"QWRT", b"QV2R"):
        raise ValueError(f"invalid QWRT header in {path}")
    count, = struct.unpack_from("<I", raw, 4)
    if not count or len(raw) != 8 + count * ROW_BYTES:
        raise ValueError(f"invalid QWRT extent in {path}")
    records = np.frombuffer(raw, dtype=np.uint8, offset=8).reshape(count, ROW_BYTES)
    if np.any(records[:, 0] > 1):
        raise ValueError(f"invalid QWRT phase in {path}")
    routes = records[:, 1:].reshape(count, LAYERS, RANKS)
    ordered = np.sort(routes, axis=-1)
    if np.any(ordered[:, :, 1:] == ordered[:, :, :-1]):
        raise ValueError(f"duplicate routed ID in {path}")
    return routes, records[:, 0]
