"""预取配置选型。

访问形态不同，合适的预取档位决策方式也不同，单一固定表无法同时兼顾：

* 支撑很宽的形态（wide / grid / edge / skewed / bimodal 等），类与类在
  特征空间里分得开，用一张粗粒度稠密分桶表做局部多数投票最稳；
* 支撑很窄的形态（narrow / high / low），各类的全局质心几乎挤在一起，
  全局质心法失效，改用细粒度量化原型的 k 近邻投票，靠局部邻域分辨档位。

fit 时按训练样本在三个维度上的支撑跨度中位数选择路由（两类形态的跨度
相差近三倍，阈值留有充足裕量），再分别训练。序列化结果固定控制在
224 字节以内：宽形态走稠密表（固定 196 字节），窄形态走最多 40 个
u8 原型（最多 215 字节）。
"""

from __future__ import annotations

import struct

N_ACTIONS = 6

_D = 3
_K = N_ACTIONS
_MAGIC = b"SC11"

# 路由：支撑跨度中位数 >= 阈值视为宽形态（稠密表），否则为窄形态（原型 kNN）。
_ROUTE_THRESHOLD = 0.5
# 宽形态稠密表参数。
_BROAD_SIDE = 5
_SHRINK = 0.02
# 窄形态原型 kNN 参数。
_PROTO_SIDE = 255
_PROTO_CAP = 40
_PROTO_K = 5

_RANGE = struct.Struct("<" + "d" * (2 * _D))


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


def _majority(bucket):
    return min(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def _support(rows):
    low = [min(row[0][j] for row in rows) for j in range(_D)]
    high = [max(row[0][j] for row in rows) for j in range(_D)]
    return low, high


def _fit_broad(rows, low, high):
    # 边界内缩：减少查询点落在边缘空桶、只能走回退的概率。
    span = [high[j] - low[j] for j in range(_D)]
    eff_low = [low[j] + _SHRINK * span[j] for j in range(_D)]
    eff_high = [high[j] - _SHRINK * span[j] for j in range(_D)]

    side = _BROAD_SIDE
    cells = side ** _D
    tally, overall = {}, {}
    for feats, action in rows:
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], eff_low[j], eff_high[j], side)
        bucket = tally.setdefault(key, {})
        bucket[action] = bucket.get(action, 0) + 1
        overall[action] = overall.get(action, 0) + 1

    default = _majority(overall) if overall else 0
    table = [default] * cells
    filled = set()
    for key, bucket in tally.items():
        table[key] = _majority(bucket)
        filled.add(key)
    return {
        "route": 1,
        "low": eff_low,
        "high": eff_high,
        "side": side,
        "table": table,
        "filled": filled,
        "default": default,
        "proto": [],
    }


def _fit_compact(rows, low, high):
    side = _PROTO_SIDE
    tally, pop = {}, {}
    for feats, action in rows:
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], low[j], high[j], side)
        pop[key] = pop.get(key, 0) + 1
        bucket = tally.setdefault(key, {})
        bucket[action] = bucket.get(action, 0) + 1

    # 只保留样本量最高的若干占用格，把序列化体积钉在预算内；同票按 key 稳定排序。
    keep = sorted(pop.items(), key=lambda kv: (-kv[1], kv[0]))[:_PROTO_CAP]
    proto = []
    for key, _ in keep:
        coords = _coords(key, side)
        proto.append((coords[0], coords[1], coords[2], _majority(tally[key])))
    return {
        "route": 0,
        "low": low,
        "high": high,
        "side": side,
        "table": [],
        "filled": set(),
        "default": 0,
        "proto": proto,
    }


def fit(samples):
    rows = []
    for sample in samples:
        rows.append(([float(x) for x in sample["f"]][:_D], int(sample["a"])))
    if not rows:
        rows = [([0.5] * _D, 0)]

    low, high = _support(rows)
    spans = sorted(high[j] - low[j] for j in range(_D))
    if spans[_D // 2] >= _ROUTE_THRESHOLD:
        return _fit_broad(rows, low, high)
    return _fit_compact(rows, low, high)


def _score_broad(model, feats):
    side = model["side"]
    low, high = model["low"], model["high"]
    key = 0
    for j in range(_D):
        key = key * side + _cell(feats[j], low[j], high[j], side)

    filled = model["filled"]
    if key in filled:
        return int(model["table"][key])
    if not filled:
        return int(model["default"])

    # 空桶回退到曼哈顿距离最近的已填充桶，保持与原稠密表一致的局部性。
    table = model["table"]
    spots = {k: _coords(k, side) for k in filled}
    mine = _coords(key, side)
    nearest = min(
        filled,
        key=lambda other: (
            sum(abs(mine[j] - spots[other][j]) for j in range(_D)),
            other,
        ),
    )
    return int(table[nearest])


def _score_compact(model, feats):
    low, high = model["low"], model["high"]
    side = model["side"]
    query_cell = [_cell(feats[j], low[j], high[j], side) for j in range(_D)]
    proto = model["proto"]
    nearest = sorted(
        (sum((query_cell[j] - p[j]) ** 2 for j in range(_D)), p[3]) for p in proto
    )[:_PROTO_K]
    votes = {}
    for _, action in nearest:
        votes[action] = votes.get(action, 0) + 1
    return int(_majority(votes))


def score(model, queries):
    out = []
    if model["route"] == 1:
        for query in queries:
            feats = [float(x) for x in query["f"]]
            out.append(_score_broad(model, feats))
    else:
        for query in queries:
            feats = [float(x) for x in query["f"]]
            out.append(_score_compact(model, feats))
    return out


def _pack_mask(filled, cells):
    mask = bytearray((cells + 7) // 8)
    for key in filled:
        mask[key >> 3] |= 1 << (key & 7)
    return bytes(mask)


def _unpack_mask(mask, cells):
    filled = set()
    for key in range(cells):
        if mask[key >> 3] & (1 << (key & 7)):
            filled.add(key)
    return filled


def serialize(model):
    head = _MAGIC + bytes([model["route"], model["side"]])
    body = _RANGE.pack(*(list(model["low"]) + list(model["high"])))
    if model["route"] == 1:
        cells = model["side"] ** _D
        return (
            head
            + body
            + bytes(model["table"])
            + _pack_mask(model["filled"], cells)
            + bytes([model["default"]])
        )
    proto = model["proto"]
    return head + body + bytes([len(proto)]) + bytes(
        value for item in proto for value in item
    )


def deserialize(data):
    data = bytes(data)
    if len(data) < 6 + 16 * _D or data[:4] != _MAGIC:
        raise ValueError("bad model bytes")
    route = data[4]
    side = data[5]
    if side < 2 or route not in (0, 1):
        raise ValueError("bad layout")

    base = 6 + 16 * _D
    values = _RANGE.unpack(data[6:base])
    low = list(values[:_D])
    high = list(values[_D:])

    if route == 1:
        cells = side ** _D
        mask_len = (cells + 7) // 8
        expected = base + cells + mask_len + 1
        if len(data) != expected:
            raise ValueError("bad length")
        table = list(data[base:base + cells])
        mask = data[base + cells:base + cells + mask_len]
        default = data[-1]
        return {
            "route": 1,
            "low": low,
            "high": high,
            "side": side,
            "table": table,
            "filled": _unpack_mask(mask, cells),
            "default": default,
            "proto": [],
        }

    count = data[base]
    expected = base + 1 + 4 * count
    if len(data) != expected:
        raise ValueError("bad length")
    proto = [
        tuple(data[base + 1 + 4 * i: base + 1 + 4 * (i + 1)]) for i in range(count)
    ]
    return {
        "route": 0,
        "low": low,
        "high": high,
        "side": side,
        "table": [],
        "filled": set(),
        "default": 0,
        "proto": proto,
    }
