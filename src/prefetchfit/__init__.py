"""预取配置选型。

按样本量决定分桶粒度，再用一张稠密小表给出配置编号。
"""

from __future__ import annotations

import struct

N_ACTIONS = 6
_D = 3
_SIDE_CAP = 12
_MAGIC = b"SC11"
_RANGE = struct.Struct("<" + "d" * (2 * _D))


def _plan(count):
    target = 3 * count
    if target < 8:
        target = 8
    side = int(round(target ** (1.0 / _D)))
    if side < 2:
        side = 2
    if side > _SIDE_CAP:
        side = _SIDE_CAP
    return side


def _cell(value, low, high, side):
    if high - low <= 1e-12:
        return 0
    pos = (value - low) / (high - low)
    if pos <= 0.0:
        return 0
    if pos >= 1.0:
        return side - 1
    return int(pos * side)


def _coords(key, side):
    cells = []
    for _ in range(_D):
        cells.append(key % side)
        key //= side
    return tuple(reversed(cells))


def fit(samples):
    rows = []
    for sample in samples:
        rows.append(([float(x) for x in sample["f"]][:_D], int(sample["a"])))
    if rows:
        low = [min(row[0][j] for row in rows) for j in range(_D)]
        high = [max(row[0][j] for row in rows) for j in range(_D)]
    else:
        low = [0.0] * _D
        high = [1.0] * _D
    side = _plan(len(rows))
    cells = side ** _D
    tally = {}
    overall = {}
    for feats, action in rows:
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], low[j], high[j], side)
        bucket = tally.setdefault(key, {})
        bucket[action] = bucket.get(action, 0) + 1
        overall[action] = overall.get(action, 0) + 1
    default = 0
    if overall:
        default = min(overall.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    table = [default] * cells
    for key in sorted(tally):
        bucket = tally[key]
        table[key] = min(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    filled = sorted(tally)
    if filled:
        spots = {key: _coords(key, side) for key in filled}
        for key in range(cells):
            if key in tally:
                continue
            mine = _coords(key, side)
            table[key] = table[
                min(filled, key=lambda other: (sum(abs(mine[j] - spots[other][j]) for j in range(_D)), other))
            ]
    return {"low": low, "high": high, "side": side, "table": table, "default": default}


def score(model, queries):
    low = model["low"]
    high = model["high"]
    side = model["side"]
    table = model["table"]
    out = []
    for query in queries:
        feats = [float(x) for x in query["f"]]
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], low[j], high[j], side)
        out.append(int(table[key]))
    return out


def serialize(model):
    head = _MAGIC + bytes([_D, model["side"]])
    body = _RANGE.pack(*(list(model["low"]) + list(model["high"])))
    return head + body + bytes(model["table"])


def deserialize(data):
    data = bytes(data)
    if len(data) < 6 + 16 * _D or data[:4] != _MAGIC:
        raise ValueError("bad model bytes")
    dims = data[4]
    side = data[5]
    if dims != _D or side < 2:
        raise ValueError("bad layout")
    cells = side ** _D
    start = 6
    end = start + 16 * _D
    if len(data) != end + cells:
        raise ValueError("bad length")
    values = _RANGE.unpack(data[start:end])
    return {
        "low": list(values[:_D]),
        "high": list(values[_D:]),
        "side": side,
        "table": list(data[end:]),
        "default": 0,
    }