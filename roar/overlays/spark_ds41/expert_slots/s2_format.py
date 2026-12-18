# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
"""DS41EXPK v2. Shared by the offline packer and the opt-in global pool."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

MODEL = "DeepSeek-V4.1-Flash-1214"
PAGE = 4096
MAGIC = b"DS41EXPK"
CODEC = "s2-row-min-raw8-le-v1"
NORMAL = 0xffffffff
LAYERS, EXPERTS = 40, 384
S6_BUDGET = 10120 * 9131264
SIDE_BYTES = (2291584, 2178880)
SIDE_NAME = "s2_exceptions.bin"
DESC = np.dtype([("base", "u1", 8), ("offset", "<u4"), ("reserved", "<u4")])
# Stage 1B SHA-256 of the 1,152 full (pre-TP) routed scales in file order.
SCALE_SHA = (
    "2697431f83b0e485a90df82b4dbad5ca3f3e4e1adaa1aea036fdc838fd2161c1",
    "2f96009cf391bfc2845b83fb6ae71d98cab0e9d9a53c5e6882557251a74915ee",
    "1c417c6884f87b579c5c5691c1f05012d53b3ea4796703b15652f19006c3b6b2",
    "f875a49c7e613569bc181c264c853ae6590417e5a72fb0d27bec3fd4aa61da82",
    "522627a240af12ac1b0de2196989626957fdbe6def1f07e1abf41fc665e58a3c",
    "ae727a87fb41dcfc636608f822c97b9ec0215a276ea0b81745d4e8837878fb1d",
    "4d85e5b4730fdbcd6497f2020abc7cedda73540b8de0898c9bb256758b708fa3",
    "0a453b4f760d3b2553f3550b2593b5d347962c48a5b5bede43ebc3dda3faa786",
    "98425dc8bba0ecb48ffe8b967e9e3d9eb90534b01e537f37619d67486ac1183e",
    "bc3be3b6e1564a384f996af29de0441e6187d32eb83e11a62e7152f80cb10667",
    "85bea442398334f55aebfe0bfcf8a89d7dc37fb1fd57c0412feecda6fb487b9b",
    "94f73dd0a70f8e3dff4db1cf39f6e33deaff55520d87e8e3b8df29a44b9f0a30",
    "fdb5c868dd22e0a1bb10950f8e0dc79d7cf39502846cbe8bd55d36a11d63b525",
    "194b7fa53a69dd8f9c0c4355fd28d168e5c5b83f2ebe0dd4e9756164e8b7824a",
    "a9f6e18358c57f7534eda46a862a41fb7bbced944823b9dd7a7633e00338874b",
    "9c801a778d6536b4dd44631cc288fea9c7ae8db02fdccf3e78be002170b75805",
    "fd7b3fe0dec0c57faa51e1baa38b21ff7368bbfebc3d0ab07bd5c736083750b8",
    "56ba72c79dea75d0e215ca748ca9a5b4b90029a00ce9bd69257689a4a70bb189",
    "de370092160ed2d73b78a68481548b420a34cb0a4b28438068b3eac8299e0058",
    "583ef21734f2c5224409054a226f9867f48e751b27f063c57f3eba8eeb562808",
    "817d9eeaf2200669839737cb400a81963b56152f003b377df4b51e3e515467c0",
    "8cbab236fcf2398145a43477399c355f7ef89e77c960bc05c76531d639e8f95a",
    "48fa3a1acdef9fa7750ce77f0cdb3c00e8837be4f7c917259eaf61d06a0d3c35",
    "172b860796b77f3c2c11d7973cc24daf144adf14bea00db66a4a3de022acafb1",
    "01d02f343e95941ed814f3666462823876b4483d2fee6614e73d6a2bccd8c7a3",
    "063118aaf4c9931ed9bebede89ee72eb3f8ca3f109ec5bf6edb7bbe589240550",
    "177395dcce79b77355bb697e08915cc54e1709c85d45c519fc920c865dc3ce86",
    "b3f1b87c884c7df517b12d7297c588b31549e320196c269006f89e68f3b5a70d",
    "073bc7d5076b64b43c7e99112eef295dd07012c28c64b5ef2137ddfad5281681",
    "6abdb281d7bc1a21f7728c5fc7c5b81983591533927884f284976cf0cfd390fc",
    "38d21a6629e10cbd76c09926c5bd228fc1a629564076a6b1196b0c700bc1a072",
    "aa61d489e7665b9619587e8d4a9eaf05ead9dd7175c125b88f4df9efcf96a9c4",
    "1a3a0bc1a3fb8756118e1a8392021a20688ddba7cdc9b0d433e9492bb5695244",
    "0919c7c6883f98981c131e5edeeae43ec8129ac36959ce514049890dac1a6b07",
    "f058690ef900e3053cc29d2b49326424745e1672bcf8c91876d32ab82904f9c0",
    "85d74be756ec45cf0182afa24519c8ad055fc41a34e4e4cb93c281bfac767b25",
    "a7ac09335d59693d2f0483d39b91b932d23ce8c075fcd270b64f1670ef5148e7",
    "9d78832c337cbbb08e119bade08a578f237c271d3b51bff920232c3a183f92ac",
    "1812a7ef940ca2c9aaee0f38085edc4e9fb226a4a119c7a5cac3128159bcdac7",
    "b2a61f61731400219c0a300b1849a81c7468661d363fa760b50089d34571990e",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def aligned(size):
    return (size + PAGE - 1) // PAGE * PAGE


@dataclass(frozen=True)
class Role:
    name: str
    rows: int
    width: int
    start: int = 0

    @property
    def fp4(self):
        return self.rows * self.width * 16

    @property
    def codes(self):
        return self.rows * self.width // 4

    @property
    def desc(self):
        return self.rows * 2

    @property
    def meta(self):
        return aligned(self.codes + self.desc)

    @property
    def end(self):
        return self.start + self.fp4 + self.meta

    def layout(self):
        return dict(name=self.name, rows=self.rows, width=self.width,
                    fp4_offset=self.start, fp4_bytes=self.fp4,
                    codes_offset=self.start + self.fp4, codes_bytes=self.codes,
                    desc_offset=self.start + self.fp4 + self.codes, desc_bytes=self.desc,
                    meta_aligned_bytes=self.meta, end=self.end)


W13 = Role("w13", 2304, 160)
W2 = Role("w2", 5120, 36, W13.end)
ROLES = (W13, W2)
LIVE = sum(r.fp4 + r.codes + r.desc for r in ROLES)
STRIDE = W2.end
FILE_BYTES = PAGE + EXPERTS * STRIDE


def slots(rank, requested=None, staging=256):
    require(rank in (0, 1), "TP2 rank")
    limit = (S6_BUDGET - aligned(SIDE_BYTES[rank])) // LIVE
    count = int(requested) if requested not in (None, "", "0", 0) else limit
    # Explicit expansion may spend the saved staging bytes (at most 256 entries).
    saved = max(0, min(staging, 256)) * (286720 - W13.meta - W2.meta)
    limit = (S6_BUDGET - aligned(SIDE_BYTES[rank]) + saved) // LIVE
    require(0 < count <= limit, f"S2 global slot budget exceeded (max {limit})")
    return count


def encode(scales, side):
    """Append raw exceptions in layer/expert/role/tile order, return row-major codes."""
    require(scales.dtype == np.uint8 and scales.ndim == 2 and
            scales.shape[0] % 8 == 0 and scales.shape[1] in (36, 160), "scale geometry")
    x = scales.reshape(-1, 8, scales.shape[1])
    d = np.zeros(len(x), dtype=DESC)
    d["base"] = x.min(axis=2)
    d["offset"] = NORMAL
    delta = x - d["base"][:, :, None]
    for tile in np.flatnonzero(delta.max(axis=(1, 2)) > 3):
        require(len(side) % 32 == 0 and len(side) + x[tile].size <= NORMAL, "raw size")
        d["offset"][tile] = len(side)
        side.extend(x[tile].tobytes())
    z = delta.reshape(-1, 4) & 3
    codes = z[:, 0] | z[:, 1] << 2 | z[:, 2] << 4 | z[:, 3] << 6
    return codes.tobytes(), d.tobytes()


def decode(codes, desc, side, width, cursor):
    """Strict inverse. Use a Python integer cursor across all roles and files."""
    require(width in (36, 160) and len(desc) % 16 == 0 and
            len(codes) == len(desc) // 16 * 2 * width, "metadata length")
    d = np.frombuffer(desc, DESC)
    require(not d["reserved"].any(), "reserved bytes")
    z = np.frombuffer(codes, np.uint8).reshape(-1, 8, width // 4)
    base = d["base"][:, :, None]
    x = np.empty((len(d), 8, width), np.uint8)
    for j in range(4):
        x[:, :, j::4] = base + ((z >> (2*j)) & 3)
    for i in np.flatnonzero(d["offset"] != NORMAL):
        off = int(d["offset"][i])
        end = off + 8 * width
        require(off == cursor and off % 32 == 0 and end <= min(len(side), NORMAL), "raw offset")
        raw = np.frombuffer(side, np.uint8, 8*width, off).reshape(8, width)
        require(np.ptp(raw, axis=1).max() > 3, "unnecessary raw tile")
        require(np.array_equal((raw - base[i]) & 3, (x[i] - base[i]) & 3), "raw codes")
        x[i] = raw
        cursor = end
    # Wrapped u8 additions always produce a value below the declared base.
    require(np.array_equal(x.min(axis=2), d["base"]), "base mismatch or delta overflow")
    return x.reshape(-1, width), cursor


def tile_weights(weight):
    rows, half = weight.shape
    return weight.reshape(rows//128, 128, half//64, 64).transpose(0, 2, 1, 3).tobytes()


def untile(payload, role):
    return np.frombuffer(payload, np.uint8).reshape(
        role.rows//128, role.width//4, 128, 64
    ).transpose(0, 2, 1, 3).reshape(role.rows, -1)


def unpack(record, role, side, cursor):
    require(len(record) == STRIDE, "short record")
    data = memoryview(record)
    start = role.start + role.fp4
    mid, end = start + role.codes, start + role.codes + role.desc
    require(not any(data[end:role.end]), "nonzero padding")
    scales, cursor = decode(data[start:mid], data[mid:end], side, role.width, cursor)
    return untile(data[role.start:start], role), scales, cursor


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def header(rank, layer, side_sha, body_sha, source_sha):
    require(rank in (0, 1) and 0 <= layer < LAYERS, "rank/layer")
    for value in (side_sha, body_sha, source_sha):
        require(len(value) == 64 and bytes.fromhex(value).hex() == value, "digest")
    obj = dict(magic=MAGIC.decode(), version=2, checkpoint=MODEL, tp=2, rank=rank,
               layer=layer, hidden=5120, intermediate=1152, block_N=128, block_K=128,
               num_experts=EXPERTS, codec=CODEC, format="role_major_w13_w2_4k",
               row_order="w1_then_w3", roles=[r.layout() for r in ROLES],
               expert_stride=STRIDE, header_bytes=PAGE, sidecar=SIDE_NAME,
               sidecar_bytes=SIDE_BYTES[rank], sidecar_sha256=side_sha,
               body_sha256=body_sha, source_sha256=source_sha, scale_sha256=SCALE_SHA[layer])
    raw = canonical(obj)
    require(len(raw) <= PAGE - 16, "header size")
    return (struct.pack("<8sII", MAGIC, 2, len(raw)) + raw).ljust(PAGE, b"\0")


def check_header(buf, rank, layer, side_sha, entry):
    expected = header(rank, layer, side_sha, entry["body_sha256"], entry["source_sha256"])
    require(buf == expected, f"v2 header mismatch at layer {layer}")


def identity(st):
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns


def check_side(side, rank, digest):
    require(rank in (0, 1) and len(side) == SIDE_BYTES[rank] and
            sha256(side).hexdigest() == digest, "sidecar size/SHA")


def check_layer(f, rank, layer, entry, side, side_sha, cursor, compare=None):
    hdr = f.read(PAGE)
    check_header(hdr, rank, layer, side_sha, entry)
    whole, body, source = sha256(hdr), sha256(), sha256()
    for expert in range(EXPERTS):
        record = f.read(STRIDE)
        whole.update(record)
        body.update(record)
        for role in ROLES:
            weight, scale, cursor = unpack(record, role, side, cursor)
            source.update(weight)
            source.update(scale)
            if compare:
                compare(layer, expert, role, weight, scale)
    require(not f.read(1) and body.hexdigest() == entry["body_sha256"] and
            whole.hexdigest() == entry["sha256"] and source.hexdigest() == entry["source_sha256"],
            f"body/file/decoded SHA mismatch at layer {layer}")
    return hdr, cursor


def verify_shard(directory, rank, compare=None):
    """Verify all 40 packs before registration. Return the exact headers and fd identities."""
    import os
    root = Path(directory)
    require(rank in (0, 1) and not root.is_symlink(), "rank/directory")
    manifest = root / "manifest.json"
    require(not manifest.is_symlink() and manifest.stat().st_size < 1 << 20, "manifest")
    raw = manifest.read_bytes()
    require((root / "manifest.sha256").read_text().strip() == sha256(raw).hexdigest(),
            "manifest SHA")
    m = json.loads(raw)
    require(m["rank"] == rank and m["model"] == MODEL and m["version"] == 2 and
            len(m["layers"]) == LAYERS and m["codec"] == CODEC, "manifest identity")
    path = root / SIDE_NAME
    require(not path.is_symlink() and path.stat().st_size == SIDE_BYTES[rank], "sidecar length")
    side = path.read_bytes()
    check_side(side, rank, m["side_sha256"])
    checked = {}
    cursor = 0
    for layer, entry in enumerate(m["layers"]):
        path = root / f"layer_{layer:03}.bin"
        require(not path.is_symlink() and path.stat().st_size == FILE_BYTES, "pack length")
        with path.open("rb") as f:
            stamp = identity(os.fstat(f.fileno()))
            hdr, cursor = check_layer(f, rank, layer, entry, side, m["side_sha256"], cursor, compare)
            require(identity(os.fstat(f.fileno())) == stamp, "pack changed during verification")
            checked[path] = (hdr, *stamp)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    require(cursor == len(side), "unreferenced side bytes")
    return side, checked


# FastBoot consumes the unmodified 1214 packer schema. TP and the scale
# fingerprints are stored in each canonical page, not in manifest.json.
def _manifest(raw, rank):
    try:
        m = json.loads(raw)
        require(canonical(m) == raw, "noncanonical or duplicate manifest fields")
    except RecursionError as exc:
        raise ValueError("nested manifest") from exc
    require(type(m) is dict and set(m) == {
        "version", "model", "rank", "codec", "side_sha256", "layers"
    }, "manifest schema")
    require(type(m["rank"]) is int and m["rank"] == rank and
            type(m["version"]) is int and m["version"] == 2 and
            m["model"] == MODEL and m["codec"] == CODEC and
            type(m["layers"]) is list and len(m["layers"]) == LAYERS, "manifest identity")
    for entry in m["layers"]:
        require(type(entry) is dict and set(entry) == {
            "body_sha256", "source_sha256", "sha256"
        }, "layer schema")
        for value in entry.values():
            require(type(value) is str and len(value) == 64 and
                    bytes.fromhex(value).hex() == value, "layer digest")
    return m


def _read_checked(path, size, reads, stamp=None):
    """Open the pack root, rank directory and file without following links."""
    import os
    import stat
    from contextlib import ExitStack

    with ExitStack() as stack:
        def opened(name, flags, parent=None):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        try:
            parent = opened(path.parent.parent, os.O_DIRECTORY)
            root = opened(path.parent.name, os.O_DIRECTORY, parent)
            fd = opened(path.name, os.O_NONBLOCK, root)
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode) and
                    (st.st_size == size if size is not None else 0 < st.st_size < 1 << 20),
                    f"S2 file type or size: {path}")
            before = identity(st)
            require(stamp is None or before == stamp, f"S2 changed before registration: {path}")
            data = []
            for offset, count in reads:
                count = st.st_size if count is None else count
                buf = os.pread(fd, count, offset)
                require(len(buf) == count, f"S2 short read: {path}")
                data.append(buf)
            require(identity(os.fstat(fd)) == before, f"S2 changed during read: {path}")
            return data, before
        except OSError as exc:
            raise ValueError(f"S2 cannot read {path}") from exc


def verify_fast_shard(directory, rank, total_slots):
    """Verify the side table and every header up front. Defer record I/O to the loader."""
    root = Path(directory)
    require(type(rank) is int and rank in (0, 1) and root.name == f"tp2-rank{rank}",
            "S2 fast TP2 rank")
    require(total_slots == 10266, "S2 fast requires 10266 slots")
    (raw,), _ = _read_checked(root / "manifest.json", None, [(0, None)])
    (digest,), _ = _read_checked(root / "manifest.sha256", 65, [(0, 65)])
    require(digest == (sha256(raw).hexdigest() + "\n").encode(), "manifest SHA")
    m = _manifest(raw, rank)
    (side,), _ = _read_checked(root / SIDE_NAME, SIDE_BYTES[rank], [(0, None)])
    check_side(side, rank, m["side_sha256"])
    checked = {}
    for layer, entry in enumerate(m["layers"]):
        path = root / f"layer_{layer:03}.bin"
        (hdr,), stamp = _read_checked(path, FILE_BYTES, [(0, PAGE)])
        check_header(hdr, rank, layer, m["side_sha256"], entry)
        checked[path] = (hdr, *stamp)
    return side, checked


def spot_experts(rank, layer):
    require(rank in (0, 1) and 0 <= layer < LAYERS, "S2 spot rank/layer")
    second = (layer * 37 + rank * 17 + 1) % EXPERTS
    require(second != 0, "duplicate S2 spot")
    return 0, second


def _spot_cursor(record):
    # A noncontiguous sample has no preceding record to supply the global
    # cursor. Seed it once, then demand contiguous spans across BOTH roles.
    for role in ROLES:
        start = role.start + role.fp4 + role.codes
        offsets = np.frombuffer(record, DESC, role.desc // DESC.itemsize, start)["offset"]
        raw = offsets[offsets != NORMAL]
        if len(raw):
            return int(raw[0])
    return None


def verify_spots(path, rank, layer, side, proof, projected):
    """Read two records only. Compare raw FP4/E8M0 bytes before publishing the view."""
    experts = spot_experts(rank, layer)
    records, _ = _read_checked(path, FILE_BYTES, [(PAGE + e * STRIDE, STRIDE) for e in experts],
                               proof[1:])
    cursor = 0 if layer == 0 else None
    for expert, record in zip(experts, records):
        if expert > 1 or cursor is None:
            first = _spot_cursor(record)
            if first is not None:
                require(cursor is None or first >= cursor, "S2 spot raw offset regression")
                cursor = first
        for idx, role in enumerate(ROLES):
            weight, scales, end = unpack(record, role, side, cursor or 0)
            if cursor is not None:
                cursor = end
            for j, expected in enumerate((weight, scales)):
                actual = projected(expert, 2 * idx + j)
                require(actual.dtype == np.uint8 and actual.nbytes == expected.nbytes and
                        np.array_equal(actual.reshape(-1), expected.reshape(-1)),
                        f"S2 loader byte mismatch at layer {layer} expert {expert} {role.name} field {j}")
    return experts
