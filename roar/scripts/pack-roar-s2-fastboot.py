#!/usr/bin/env python3
"""Offline TP2 writer. Only publishes a fully reread, verified rank directory."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overlays/spark_ds41/expert_slots"))
import s2_format as fmt

TARGET = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)")


def unique(items):
    obj = dict(items)
    fmt.require(len(obj) == len(items), "duplicate JSON key")
    return obj


def index_model(root):
    """Index only target tensors. Never materialize a whole layer or open for writes."""
    table = {}
    for number in range(1, 49):
        path = root / f"model-{number:05}-of-00048.safetensors"
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            length, = struct.unpack("<Q", f.read(8))
            fmt.require(0 < length < 1 << 24 and length+8 <= size, "safetensors header")
            header = json.loads(f.read(length), object_pairs_hook=unique)
        intervals = []
        for name, item in header.items():
            match = TARGET.fullmatch(name)
            if not match:
                continue
            layer, expert, proj, kind = match.groups()
            key = (int(layer), int(expert), proj, kind)
            fmt.require(key not in table and key[0] < fmt.LAYERS and key[1] < fmt.EXPERTS,
                        "duplicate or out-of-scope expert")
            rows, width = (5120, 72) if proj == "w2" else (2304, 160)
            if kind == "weight":
                width *= 16
            a, b = item["data_offsets"]
            fmt.require(item["dtype"] in (("I8", "U8") if kind == "weight" else ("F8_E8M0",))
                        and item["shape"] == [rows, width] and 0 <= a < b <= size-length-8
                        and b-a == rows*width, f"bad tensor {name}")
            intervals.append((a, b))
            table[key] = (path, 8+length+a, rows, width)
        intervals.sort()
        fmt.require(all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:])), "overlap")
    fmt.require(len(table) == fmt.LAYERS*fmt.EXPERTS*6, "missing routed tensors")
    return table


def read_tensor(files, entry):
    path, offset, rows, width = entry
    data = os.pread(files[path].fileno(), rows*width, offset)
    fmt.require(len(data) == rows*width, "short checkpoint read")
    return np.frombuffer(data, np.uint8).reshape(rows, width)


def project(tensor, proj, rank):
    if proj == "w2":
        half = tensor.shape[1] // 2
        return np.ascontiguousarray(tensor[:, rank*half:(rank+1)*half])
    return tensor[rank*1152:(rank+1)*1152]


def expert_roles(table, files, layer, expert, rank):
    def get(proj, kind):
        return project(read_tensor(files, table[layer, expert, proj, kind]), proj, rank)

    # slot_map=True disables fused 64-row interleaving in MoeExpertsV41Plan.
    for role in fmt.ROLES:
        def operand(kind):
            if role == fmt.W13:
                return np.concatenate((get("w1", kind), get("w3", kind)))
            return get("w2", kind)
        yield role, operand("weight"), operand("scale")


def pack_role(role, weight, scales, side, verify):
    fmt.require(weight.dtype == scales.dtype == np.uint8 and
                weight.shape == (role.rows, role.width*16) and
                scales.shape == (role.rows, role.width), "wrong projected geometry")
    fp4 = fmt.tile_weights(weight)
    cursor = len(side)
    codes, desc = fmt.encode(scales, side)
    if verify:
        restored, end = fmt.decode(codes, desc, side, role.width, cursor)
        fmt.require(end == len(side) and sha256(restored).digest() == sha256(scales).digest()
                    and sha256(fmt.untile(fp4, role)).digest() == sha256(weight).digest(),
                    "in-memory round trip")
    return fp4 + (codes + desc).ljust(role.meta, b"\0")


def check_scales(table, files, layer):
    scales = sorted(entry for key, entry in table.items() if key[0] == layer and key[3] == "scale")
    digest = sha256()
    for entry in scales:
        digest.update(read_tensor(files, entry))
    fmt.require(digest.hexdigest() == fmt.SCALE_SHA[layer], f"Stage 1B scale SHA layer {layer}")


def sync_write(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def build(model, tmp, rank, verify):
    table = index_model(model)
    side = bytearray()
    layers = []
    for layer in range(fmt.LAYERS):
        t0 = time.monotonic()
        body, source = sha256(), sha256()
        path = tmp / f"layer_{layer:03}.bin"
        with ExitStack() as stack, path.open("xb") as out:
            files = {p: stack.enter_context(p.open("rb")) for p in
                     {value[0] for key, value in table.items() if key[0] == layer}}
            check_scales(table, files, layer)
            out.write(bytes(fmt.PAGE))
            for expert in range(fmt.EXPERTS):
                for role, weight, scales in expert_roles(table, files, layer, expert, rank):
                    source.update(weight)
                    source.update(scales)
                    data = pack_role(role, weight, scales, side, verify)
                    body.update(data)
                    out.write(data)
            fmt.require(out.tell() == fmt.FILE_BYTES, "disk stride mismatch")
        layers.append(dict(body_sha256=body.hexdigest(), source_sha256=source.hexdigest()))
        print(f"rank={rank} layer={layer} seconds={time.monotonic()-t0:.3f} side={len(side)}", flush=True)
    side_sha = sha256(side).hexdigest()
    fmt.check_side(side, rank, side_sha)
    sync_write(tmp / fmt.SIDE_NAME, side)
    for layer, entry in enumerate(layers):
        with (tmp / f"layer_{layer:03}.bin").open("r+b") as f:
            f.write(fmt.header(rank, layer, side_sha, entry["body_sha256"], entry["source_sha256"]))
            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            h = sha256()
            while chunk := f.read(8 << 20):
                h.update(chunk)
            entry["sha256"] = h.hexdigest()
    manifest = fmt.canonical(dict(version=2, model=fmt.MODEL, rank=rank, codec=fmt.CODEC,
                                  side_sha256=side_sha, layers=layers))
    sync_write(tmp / "manifest.json", manifest)
    sync_write(tmp / "manifest.sha256", (sha256(manifest).hexdigest()+"\n").encode())


class S6Oracle:
    """Optional full v1 comparison with the rank-local read-only live reference."""
    def __init__(self, root, rank):
        self.root, self.rank, self.file = root, rank, None

    def close(self):
        if self.file:
            self.file.close()

    def __call__(self, layer, expert, role, weight, scale):
        if expert == 0 and role == fmt.W13:
            self.close()
            self.file = (self.root / f"layer_{layer:03}.bin").open("rb")
            hdr = self.file.read(fmt.PAGE)
            magic, version, length = struct.unpack_from("<8sII", hdr)
            m = json.loads(hdr[16:16+length])
            fmt.require(magic == fmt.MAGIC and version == m["version"] == 1 and
                        m["checkpoint_key"] == f"models:local:tp2:r{self.rank}:layer{layer}" and
                        m["format"] == "role_major_w13_w2_4k" and m["block_N"] == 128 and
                        m["expert_stride"] == 9134080 and m["w13_role_bytes"] == 6086656 and
                        os.fstat(self.file.fileno()).st_size == 3507490816, "S6 reference header")
        fp4 = self.file.read(role.fp4)
        meta = self.file.read(fmt.aligned(role.codes*2 + role.rows))
        z = np.frombuffer(meta, "<u2", role.codes).reshape(
            role.rows//128, role.width//4, 128).transpose(0, 2, 1).reshape(role.rows, -1)
        base = np.frombuffer(meta, np.uint8, role.rows, role.codes*2)[:, None]
        fmt.require(fmt.tile_weights(weight) == fp4 and all(
            np.array_equal(base + ((z >> (4*j)) & 15), scale[:, j::4]) for j in range(4)),
            f"S6 mismatch layer={layer} expert={expert} {role.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True, choices=(0, 1))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="also check each role before writing")
    parser.add_argument("--check", action="store_true", help="only reread and verify an existing shard")
    parser.add_argument("--s6-dir", type=Path, help="read-only tp2-rankN reference for full parity")
    args = parser.parse_args()
    root = args.output.resolve()
    final = root / f"tp2-rank{args.rank}"
    fmt.require("ds41_expert_slots" not in root.parts and root != Path("/cache") and
                not root.is_relative_to(args.model.resolve()) and not args.output.is_symlink(),
                "refusing model, S6 or non-isolated destination")
    oracle = S6Oracle(args.s6_dir, args.rank) if args.s6_dir else None
    try:
        if args.check:
            fmt.verify_shard(final, args.rank, oracle)
        else:
            fmt.require(not final.exists() and not final.is_symlink(), "use a new generation")
            root.mkdir(parents=True, exist_ok=True)
            fmt.require(shutil.disk_usage(root).free >= fmt.FILE_BYTES*fmt.LAYERS + (8 << 30),
                        "insufficient free space")
            with tempfile.TemporaryDirectory(dir=root, prefix=f".s2-r{args.rank}-") as stage:
                tmp = Path(stage)
                build(args.model, tmp, args.rank, args.verify)
                fmt.verify_shard(tmp, args.rank, oracle)
                # Flush directory entries as well as the files prior to publication.
                stage_fd = os.open(tmp, os.O_DIRECTORY | os.O_RDONLY)
                try:
                    os.fsync(stage_fd)
                finally:
                    os.close(stage_fd)
                tmp.rename(final)
                fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
    finally:
        if oracle:
            oracle.close()
    print(f"PASS rank={args.rank} layers=40 experts=15360 S6_parity={bool(oracle)} "
          f"manifest_sha256={(final/'manifest.sha256').read_text().strip()}")


if __name__ == "__main__":
    main()
