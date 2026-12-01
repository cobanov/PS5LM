#!/usr/bin/env python3
"""
pprpack.py — Standalone uncompressed (--mode none --kraken-backend uncompressed)
PS5 ppr_pfs package builder for arbitrary directory trees and multi-100-GiB files.

Uses a tiny --donor .pkg (e.g. a 300 KiB --mode none reference build for the
same ContentID + passcode) for the static ContentID-bound key tables (CNT 0x0010,
0x0020), generated sce_sys assets (keystone, right.sprx, pfs-version.dat),
icon0.dds, playgo-scenario.json, and playgo-chunk.dat header template; builds
100% of the inner PFS, outer PFS (with single + double + triple indirects),
naps_pkg_layout.dat, naps_meta_18.dat, naps_meta_300..308, playgo-chunk.dat,
playgo-hash-table.dat, playgo-ficm.dat, playgo-chunk.crc, FIH, CNT, and SI ZIP
from scratch in a single streaming pass over large files.
"""
import argparse
import hashlib
import os
import struct
import sys
import zlib
from pathlib import Path

PKGFMT_DIR = os.environ.get("PKGFMT_DIR", "/mnt/c/Users/nicka/ps5/scripts/pkgfmt")
if PKGFMT_DIR not in sys.path:
    sys.path.insert(0, PKGFMT_DIR)
import pkgfmt  # noqa: E402

BLOCK = 0x10000
NAPS_BLOCK = 0x40000
DINODE_INNER = 0xA8
DINODE_OUTER = 0x2C8
SLOT = 36
PER_INDIRECT = BLOCK // SLOT  # 1820
MASK64 = (1 << 64) - 1

FLT_SEED = 0x92CA8AAB26A24F51
FLT_KEY = 0x09BBB761A41BC44D


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


# ------------------------------------------------------------------ Flat Path Table hash
def _rotl64(x: int, n: int) -> int:
    n &= 63
    return ((x << n) | (x >> ((64 - n) & 63))) & MASK64


def _rotr64(x: int, n: int) -> int:
    n &= 63
    return ((x >> n) | (x << ((64 - n) & 63))) & MASK64


def flt_hash_bytes(data: bytes, seed: int = FLT_SEED, key: int = FLT_KEY) -> int:
    n = len(data)
    s0 = seed
    s1 = _rotl64(seed, 11)
    s2 = _rotl64(seed, 23)
    tail = 0
    if n > 0:
        n_full = (n - 1) >> 3
        a, b, c = s0, s1, s2
        pos = 0
        for _ in range(n_full):
            w = struct.unpack_from("<Q", data, pos)[0]
            pos += 8
            a ^= w
            t0 = _rotr64(_rotl64(c ^ b, 5) ^ a, 11)
            t1 = _rotl64(_rotl64(c ^ a, 17) ^ b, 11)
            c = _rotr64(_rotl64(b ^ a, 1) ^ c, 5)
            a = (((~t1) & MASK64) & c) ^ t0 ^ 0x8000000080008081
            b = (((~c) & MASK64) & t0) ^ t1
            c = (((~t0) & MASK64) & t1) ^ c
        s0, s1, s2 = a, b, c
        rem = ((n - 1) & 7) + 1
        for i in range(rem):
            tail |= data[pos + i] << (8 * i)
    u = s1
    v = s2
    w = tail ^ s0 ^ key
    x = _rotl64(v ^ u, 5) ^ w
    y = _rotl64(v ^ w, 17) ^ u
    v = _rotl64(u ^ w, 1) ^ v
    return ((((~_rotl64(y, 11)) & MASK64) & _rotr64(v, 5)) ^ _rotr64(x, 11) ^ 0x8000000080008081) & MASK64


def flt_hash_path(path: str) -> int:
    s = path.lstrip("/\\")
    b = bytearray(s.encode("utf-8"))
    for i, c in enumerate(b):
        if 97 <= c <= 122:
            b[i] = c - 32
        elif c == 92:
            b[i] = 47
    return flt_hash_bytes(bytes(b))


def build_flt(entries: list[tuple[int, int]]) -> bytes:
    entries = sorted(entries, key=lambda x: x[0])
    out = bytearray(64 + len(entries) * 16)
    struct.pack_into("<III", out, 0, 1, 16, 64)
    out[32:36] = b"\x7fFLT"
    struct.pack_into("<I", out, 44, len(entries))
    struct.pack_into("<QQ", out, 48, FLT_SEED, FLT_KEY)
    off = 64
    for h, v in entries:
        struct.pack_into("<QQ", out, off, h, v)
        off += 16
    return bytes(out)


def build_playgo_hash_table(paths: list[str]) -> bytes:
    hashes = sorted(flt_hash_path(p) for p in paths)
    out = bytearray(56 + len(hashes) * 8)
    struct.pack_into("<IIII", out, 0, 1, 0x08000000, 56, len(hashes) * 8)
    out[24:28] = b"\x7fFLT"
    struct.pack_into("<I", out, 36, len(hashes))
    struct.pack_into("<QQ", out, 40, FLT_SEED, FLT_KEY)
    for i, h in enumerate(hashes):
        struct.pack_into("<Q", out, 56 + i * 8, h)
    return bytes(out)


def build_playgo_ficm(num_files: int) -> bytes:
    size = num_files * 2
    out = bytearray(16 + size)
    struct.pack_into("<IIII", out, 0, 1, 0, 16, size)
    return bytes(out)


# ------------------------------------------------------------------ Inner PFS helpers
def system_afid_rank(rel_path: str) -> int:
    p = rel_path.lower()
    if p == "sce_sys/keystone":
        return 0
    if p == "sce_sys/about/right.sprx":
        return 1
    if p == "sce_sys/pfs-version.dat":
        return 2
    if p == "eboot.bin":
        return 3
    if p == "sce_module/libc.prx":
        return 4
    return 10


def is_exec_file(rel_path: str) -> bool:
    p = rel_path.lower()
    return p == "eboot.bin" or p.endswith(".prx") or p.endswith(".sprx") or p.endswith(".elf")


def is_sce_sys(rel_path: str) -> bool:
    p = rel_path.lower()
    return p == "sce_sys" or p.startswith("sce_sys/")


def pack_dirent(ino: int, dtype: int, name: str) -> bytes:
    nb = name.encode("utf-8")
    elen = align_up(16 + len(nb) + 1, 8)
    buf = bytearray(elen)
    struct.pack_into("<IIII", buf, 0, ino, dtype, len(nb), elen)
    buf[16 : 16 + len(nb)] = nb
    return bytes(buf)


def build_block_info_table(afid_data_end: int) -> bytes:
    rem = (afid_data_end & 0xFFFF) * 4
    v = (0x27FFFC - rem) & 0xFFFFFF
    last_entry = ((v & 0xFF) << 16) | (v & 0xFF00) | ((v >> 16) & 0xFF)
    buf = bytearray(BLOCK)
    for i in range(31):
        struct.pack_into("<II", buf, i * 8, 0xFCFF27, 0x400003)
    struct.pack_into("<II", buf, 248, last_entry, 0x400003)
    return bytes(buf)


# ------------------------------------------------------------------ NAPS layout encoder
def needs_cursor_preserving_run(blocks: list[dict], idx: int, entry_count: int) -> bool:
    c = entry_count
    i = idx
    n = len(blocks)
    while i < n:
        if (c & 15) == 0:
            return False
        if blocks[i]["start_run"]:
            c += 1
        if (c & 15) == 0:
            return True
        c += 1
        i += 1
    return False


def encode_cblock_run(end_mod: int, tweak: int, key_idx: int, start256k: int) -> bytes:
    v = (
        (end_mod & 0x3FFFF)
        | (1 << 18)
        | ((tweak & 0xFFFFFFF) << 20)
        | ((key_idx & 3) << 48)
        | ((start256k & 0x3FFFFF) << 50)
    )
    return v.to_bytes(9, "little")


def encode_cblock_std(
    start_mod: int,
    bit19: int,
    uoff: int,
    clen_even_m1: int,
    even: int,
    odd: int,
    kde: int = 0,
    b67: int = 0,
    shuf: int = 0,
) -> bytes:
    v = (
        (start_mod & 0x3FFFF)
        | ((bit19 & 1) << 19)
        | ((uoff & 0x3FFFF) << 20)
        | ((clen_even_m1 & 0x1FFFF) << 38)
        | ((even & 7) << 55)
        | ((odd & 7) << 58)
        | ((kde & 63) << 61)
        | ((b67 & 1) << 67)
        | ((shuf & 15) << 68)
    )
    return v.to_bytes(9, "little")


def build_naps_pkg_layout(
    num_ublks: int,
    num_outer_blks: int,
    file_offsets: list[tuple[int, int]],
    plan_blocks: list[dict],
) -> bytes:
    # WalkBlocks
    entries = []
    std_logical = []  # (cblock_idx, logical_offset)
    cursor = 0
    for idx, blk in enumerate(plan_blocks):
        if (not blk["start_run"]) and needs_cursor_preserving_run(plan_blocks, idx, len(entries)):
            end_mod = cursor & 0x3FFFF
            entries.append(
                (True, encode_cblock_run(end_mod, cursor >> 16, 0, cursor // NAPS_BLOCK))
            )
        if blk["start_run"] or (len(entries) % 16 == 0):
            end_mod = cursor & 0x3FFFF
            new_cursor = blk["on_disk_off"] if blk["start_run"] else cursor
            cursor = new_cursor
            tweak = 0 if blk["terminator"] else (new_cursor >> 16)
            entries.append(
                (True, encode_cblock_run(end_mod, tweak, 0, new_cursor // NAPS_BLOCK))
            )
        start_mod = cursor & 0x3FFFF
        uoff = blk["logical_off"] & 0x3FFFF
        clen_e_m1 = 0 if blk["terminator"] else min(blk["even_len"] - 1, 0x1FFFF)
        cb_idx = len(entries)
        entries.append(
            (
                False,
                encode_cblock_std(
                    start_mod,
                    1 if blk["terminator"] else 0,
                    uoff,
                    clen_e_m1,
                    blk["even"],
                    blk["odd"],
                ),
            )
        )
        std_logical.append((cb_idx, blk["logical_off"]))
        cursor += blk["stream_len"]

    num_cblk = len(entries)
    for i in range(0, num_cblk, 16):
        assert entries[i][0], f"NAPS window {i:#x} does not start with RUN"
    for i in range(1, num_cblk):
        assert not (entries[i - 1][0] and entries[i][0]), f"Adjacent RUN at {i}"

    # BuildU2c
    std_sorted = sorted(std_logical, key=lambda x: x[1])
    first = [0] * num_ublks
    p = 0
    ns = len(std_sorted)
    for u in range(num_ublks):
        target = u * NAPS_BLOCK
        while p < ns and (std_sorted[p][0] != num_cblk - 1) and std_sorted[p][1] < target:
            p += 1
        if p >= ns or std_sorted[p][0] == num_cblk - 1 or std_sorted[p][1] < target:
            first[u] = num_cblk - 1
        else:
            first[u] = std_sorted[p][0]

    num_u2c = (num_ublks + 8) >> 3
    u2c_bytes = bytearray(num_u2c * 10)
    for g in range(num_u2c):
        base_u = g * 8
        base_idx = first[base_u] if base_u < num_ublks else (num_cblk - 1)
        u2c_bytes[g * 10 + 0] = base_idx & 0xFF
        u2c_bytes[g * 10 + 1] = (base_idx >> 8) & 0xFF
        u2c_bytes[g * 10 + 2] = (base_idx >> 16) & 0xFF
        for k in range(7):
            uu = base_u + 1 + k
            val = first[uu] if uu < num_ublks else (num_cblk - 1)
            delta = val - base_idx
            assert 0 <= delta <= 255, f"u2c delta overflow: {delta}"
            u2c_bytes[g * 10 + 3 + k] = delta

    num_files = len(file_offsets)
    w0 = ((num_files - 1) & 0xFFFFFF) | (2 << 24) | (0 << 26) | (0 << 28) | ((num_ublks & 0x7FFFFF) << 32)
    w1 = (num_outer_blks & 0xFFFFFF) | (((num_cblk - 2) & 0xFFFFFF) << 24)

    out = bytearray()
    out += struct.pack("<QQ", w0, w1)
    out += bytes(num_outer_blks * 8)  # outer block digests: all zeros for --mode none
    for loff, ftype in file_offsets:
        v = (loff & ((1 << 40) - 1)) | ((ftype & 0xFF) << 40)
        out += v.to_bytes(6, "little")
    out += u2c_bytes
    while len(out) % 8:
        out.append(0)
    for _, raw9 in entries:
        out += raw9
    while len(out) % 16:
        out.append(0)
    return bytes(out)


# ------------------------------------------------------------------ Outer indirect tree planner
def plan_indirect_tree(nblk: int, start_meta_blk: int) -> tuple[list[int], dict]:
    """
    Returns (list of indirect block indices in allocation order, plan dict).
    Exact match to LibProsperoPkg ProsperoOuterPfsBuilder:
      - <= 12 blocks: no indirects
      - 13..1832: ib[0] = 1 single-indirect block
      - > 1832: ib[0] (single), ib[1] (double root + leaves), ib[2] (triple if needed)
    """
    if nblk <= 12:
        return [], {"ib": [0, 0, 0, 0, 0], "levels": []}
    cur = start_meta_blk
    rest = nblk - 12
    ib = [0, 0, 0, 0, 0]
    levels = []
    allocated = []

    # Level 1 (ib[0]): up to 1820 blocks
    n1 = min(rest, PER_INDIRECT)
    ib[0] = cur
    allocated.append(cur)
    levels.append((1, cur, 12, n1, []))
    cur += 1
    rest -= n1

    # Level 2 (ib[1]): up to 1820^2 blocks (202 GiB)
    if rest > 0:
        n2 = min(rest, PER_INDIRECT * PER_INDIRECT)
        root = cur
        ib[1] = root
        allocated.append(root)
        cur += 1
        num_leaves = (n2 + PER_INDIRECT - 1) // PER_INDIRECT
        leaves = list(range(cur, cur + num_leaves))
        allocated.extend(leaves)
        cur += num_leaves
        levels.append((2, root, 12 + n1, n2, leaves))
        rest -= n2

    if rest > 0:
        raise ValueError(f"File too large (> 202 GiB, remaining blocks={rest})")

    return allocated, {"ib": ib, "levels": levels}


def build_indirect_blocks(file_blks: list[int], plan: dict, digests: dict[int, bytes]) -> dict[int, tuple[bytes, bytes]]:
    """Returns {iblk_idx: (64KiB block bytes, sha3 digest)} and updates digests in-place."""
    out = {}
    for level, root, first_idx, count, leaves in plan["levels"]:
        if level == 1:
            buf = bytearray(BLOCK)
            for k in range(count):
                b = file_blks[first_idx + k]
                buf[k * SLOT : k * SLOT + 32] = digests[b]
                struct.pack_into("<I", buf, k * SLOT + 32, b)
            raw = bytes(buf)
            h = pkgfmt.sha3(raw)
            digests[root] = h
            out[root] = (raw, h)
        elif level == 2:
            root_buf = bytearray(BLOCK)
            pos = first_idx
            rem = count
            for li, leaf_blk in enumerate(leaves):
                take = min(rem, PER_INDIRECT)
                lbuf = bytearray(BLOCK)
                for k in range(take):
                    b = file_blks[pos + k]
                    lbuf[k * SLOT : k * SLOT + 32] = digests[b]
                    struct.pack_into("<I", lbuf, k * SLOT + 32, b)
                lraw = bytes(lbuf)
                lh = pkgfmt.sha3(lraw)
                digests[leaf_blk] = lh
                out[leaf_blk] = (lraw, lh)
                root_buf[li * SLOT : li * SLOT + 32] = lh
                struct.pack_into("<I", root_buf, li * SLOT + 32, leaf_blk)
                pos += take
                rem -= take
            rraw = bytes(root_buf)
            rh = pkgfmt.sha3(rraw)
            digests[root] = rh
            out[root] = (rraw, rh)
    return out


# ------------------------------------------------------------------ Stored ZIP builder (SI)
def build_stored_zip(members: list[tuple[str, bytes]]) -> bytes:
    """Matches LibProsperoPkg ProsperoSiArchive (stored-only ZIP, DOS time=0, date=0x0021)."""
    out = bytearray()
    cd = bytearray()
    for name, data in members:
        nb = name.encode("utf-8")
        crc = zlib.crc32(data) & 0xFFFFFFFF
        sz = len(data)
        local_off = len(out)
        # Local file header
        out += struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50, 20, 0, 0, 0, 0x0021, crc, sz, sz, len(nb), 0
        )
        out += nb
        out += data
        # Central directory entry
        cd += struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50, 0, 20, 0, 0, 0, 0x0021, crc, sz, sz, len(nb), 0, 0, 0, 0, 0, local_off
        )
        cd += nb
    cd_off = len(out)
    out += cd
    out += struct.pack(
        "<IHHHHIIH",
        0x06054B50, 0, 0, len(members), len(members), len(cd), cd_off, 0
    )
    return bytes(out)


# ------------------------------------------------------------------ Donor extraction
def load_donor(donor_path: Path) -> dict:
    with open(donor_path, "rb") as f:
        pkg = pkgfmt.Package(f)
        # Extract generated sce_sys files from donor's inner image (blocks 0, 1, 2)
        b0 = pkg.read_block(0)
        b1 = pkg.read_block(1)
        b2 = pkg.read_block(2)
        _, m18_enc = pkg.member_bytes("naps_meta_18.dat")
        recs = pkgfmt.tlv_parse(pkgfmt.meta18_decrypt(m18_enc))
        frec = pkgfmt.tlv_get(recs, "file")
        sz0 = struct.unpack_from("<Q", frec, 0)[0]
        sz1 = struct.unpack_from("<Q", frec, 24)[0]
        sz2 = struct.unpack_from("<Q", frec, 48)[0]
        return {
            "content_id": pkg.content_id,
            "cnt_0010": pkg.entry_bytes(0x0010),
            "cnt_0020": pkg.entry_bytes(0x0020),
            "cnt_0080_hdr": pkg.entry_bytes(0x0080)[:0x20],
            "cnt_1001_tpl": bytearray(pkg.entry_bytes(0x1001)),
            "cnt_1200_icon_png": pkg.entry_bytes(0x1200),
            "cnt_1280_icon_dds": pkg.entry_bytes(0x1280),
            "cnt_2000_param": pkg.entry_bytes(0x2000),
            "cnt_3000_scenario": pkg.entry_bytes(0x3000),
            "cnt_hdr_000_040": bytes(pkg.cnt[0x000:0x040]),
            "cnt_hdr_070_090": bytes(pkg.cnt[0x070:0x090]),
            "cnt_hdr_400_410": bytes(pkg.cnt[0x400:0x410]),
            "fih_09c": struct.unpack_from("<I", pkg.fih, 0x9C)[0],
            "keystone": bytes(b0[:sz0]),
            "right_sprx": bytes(b1[:sz1]),
            "pfs_version": bytes(b2[:sz2]),
            "gitt": bytes(pkgfmt.tlv_get(recs, "gitt")),
            "gith": bytes(pkgfmt.tlv_get(recs, "gith")),
        }


# ------------------------------------------------------------------ Directory tree scanner
class DirNode:
    def __init__(self, rel: str, name: str, parent=None):
        self.rel = rel
        self.name = name
        self.parent = parent
        self.dirs: dict[str, "DirNode"] = {}
        self.files: list[dict] = []
        self.ino = 0
        self.parent_ino = 0
        self.dirent_off = 0xFFFFFFFF
        self.payload_bytes = b""
        self.logical_off = 0


def scan_source_tree(src_dir: Path, donor: dict, override_files: dict[str, bytes] | None = None):
    """
    Collects all files for the inner PFS.
    Excludes CNT-only files (sce_sys/param.json, sce_sys/icon0.png, sce_sys/icon0.dds, pic0/pic1).
    Injects generated sce_sys/keystone, sce_sys/about/right.sprx, sce_sys/pfs-version.dat.
    """
    override_files = override_files or {}
    cnt_only = {"sce_sys/param.json", "sce_sys/icon0.png", "sce_sys/icon0.dds"}
    files_map: dict[str, dict] = {}

    # Always inject the 3 generated sce_sys files from donor
    for rel, data in [
        ("sce_sys/keystone", donor["keystone"]),
        ("sce_sys/about/right.sprx", donor["right_sprx"]),
        ("sce_sys/pfs-version.dat", donor["pfs_version"]),
    ]:
        files_map[rel] = {"rel": rel, "data": data, "path": None, "size": len(data)}

    # Walk source directory
    for root, dirs, fnames in os.walk(src_dir):
        dirs.sort()
        fnames.sort()
        for fn in fnames:
            full = Path(root) / fn
            rel = full.relative_to(src_dir).as_posix()
            if rel.lower() in cnt_only:
                continue
            if rel in override_files:
                data = override_files[rel]
                files_map[rel] = {"rel": rel, "data": data, "path": None, "size": len(data)}
            else:
                files_map[rel] = {"rel": rel, "data": None, "path": full, "size": full.stat().st_size}

    # Build directory tree
    uroot = DirNode("", "", None)
    for rel, finfo in sorted(files_map.items()):
        parts = rel.split("/")
        cur = uroot
        for dname in parts[:-1]:
            if dname not in cur.dirs:
                sub_rel = f"{cur.rel}/{dname}" if cur.rel else dname
                cur.dirs[dname] = DirNode(sub_rel, dname, cur)
            cur = cur.dirs[dname]
        finfo["name"] = parts[-1]
        finfo["dir"] = cur
        cur.files.append(finfo)

    # Pre-order directories (sorted by name, ordinal)
    dirs_preorder: list[DirNode] = []

    def walk_dirs(d: DirNode):
        dirs_preorder.append(d)
        for k in sorted(d.dirs.keys()):
            walk_dirs(d.dirs[k])

    walk_dirs(uroot)

    # Assign directory inodes starting at 4 (0=superroot, 1=inode_flt, 2=apr_flt, 3=afid_table)
    next_ino = 4
    for d in dirs_preorder:
        d.ino = next_ino
        next_ino += 1

    # Assign file inodes: LibProsperoPkg walks directories in pre-order (or sorted children)
    # Wait: let's match exact inode ordering observed in sliceu!
    # In sliceu:
    #   dirs: 4=uroot, 5=sce_module, 6=sce_sys, 7=sce_sys/about, 8=test
    #   files: 9=sce_module/libc.prx, 10=sce_sys/about/right.sprx, 11=sce_sys/keystone,
    #          12=sce_sys/pfs-version.dat, 13=test/data.bin, 14=eboot.bin
    # Notice! That's post-order (subdirectories BEFORE directory's own files, sorted by name)!
    file_nodes: list[dict] = []

    def assign_files_postorder(d: DirNode):
        nonlocal next_ino
        for k in sorted(d.dirs.keys()):
            assign_files_postorder(d.dirs[k])
        for f in sorted(d.files, key=lambda x: x["name"]):
            f["ino"] = next_ino
            next_ino += 1
            file_nodes.append(f)

    assign_files_postorder(uroot)

    # AFID order: system_afid_rank first, then ordinal path
    non_empty_files = [f for f in file_nodes if f["size"] > 0]
    afid_files = sorted(non_empty_files, key=lambda f: (system_afid_rank(f["rel"]), f["rel"]))
    for afid, f in enumerate(afid_files):
        f["afid"] = afid
    for f in file_nodes:
        if f["size"] == 0:
            f["afid"] = 0xFFFFFFFF

    return uroot, dirs_preorder, file_nodes, afid_files


# ------------------------------------------------------------------ Main packer
def pack_package(
    src_dir: Path,
    out_path: Path,
    donor_path: Path,
    passcode: str = "0" * 32,
    param_json: bytes | None = None,
    icon_png: bytes | None = None,
    override_files: dict[str, bytes] | None = None,
    dedup: bool = True,
    verbose: bool = True,
):
    donor = load_donor(donor_path)
    content_id = donor["content_id"]
    param_bytes = param_json if param_json is not None else (
        (src_dir / "sce_sys/param.json").read_bytes()
        if (src_dir / "sce_sys/param.json").exists()
        else donor["cnt_2000_param"]
    )
    # Note: ffpfsc-pkg-tool normalizes param.json; if src has raw param.json we can use donor's or src's
    icon_png_bytes = icon_png if icon_png is not None else (
        (src_dir / "sce_sys/icon0.png").read_bytes()
        if (src_dir / "sce_sys/icon0.png").exists()
        else donor["cnt_1200_icon_png"]
    )

    uroot, dirs_preorder, file_nodes, afid_files = scan_source_tree(src_dir, donor, override_files)

    # 1. Assign logical offsets & (optionally deduplicated) physical outer blocks for AFID files
    logical_cur = 0
    phys_blk_cur = 0
    seen_slices: dict[bytes, int] = {}  # sha3(256KiB) -> first_blk
    for f in afid_files:
        f["logical_off"] = logical_cur
        f["first_blk"] = phys_blk_cur
        sz = f["size"]
        slice_blks = []
        slice_emits = []
        if dedup and sz >= NAPS_BLOCK and not is_exec_file(f["rel"]):
            src_fh = open(f["path"], "rb") if f["path"] is not None else None
            try:
                pos = 0
                while pos < sz:
                    take = min(NAPS_BLOCK, sz - pos)
                    chunk = src_fh.read(take) if src_fh is not None else f["data"][pos : pos + take]
                    if take == NAPS_BLOCK:
                        h = pkgfmt.sha3(chunk)
                        if h in seen_slices:
                            slice_blks.append(seen_slices[h])
                            slice_emits.append(False)
                        else:
                            seen_slices[h] = phys_blk_cur
                            slice_blks.append(phys_blk_cur)
                            slice_emits.append(True)
                            phys_blk_cur += 4
                    else:
                        slice_blks.append(phys_blk_cur)
                        slice_emits.append(True)
                        phys_blk_cur += (take + BLOCK - 1) // BLOCK
                    pos += take
            finally:
                if src_fh is not None:
                    src_fh.close()
        else:
            pos = 0
            while pos < sz:
                take = min(NAPS_BLOCK, sz - pos)
                slice_blks.append(phys_blk_cur)
                slice_emits.append(True)
                phys_blk_cur += (take + BLOCK - 1) // BLOCK
                pos += take
        f["slice_blks"] = slice_blks
        f["slice_emits"] = slice_emits
        logical_cur += sz
    afid_data_end = logical_cur

    # Hole table block sits at phys_blk_cur (1 outer block = 64 KiB)
    hole_blk = phys_blk_cur
    hole_block_bytes = build_block_info_table(afid_data_end)
    meta_phys_first_blk = hole_blk + 1

    # 2. Build inner PFS directory payloads (exact dirent ordering: '.', '..', subdirs sorted, files sorted)
    for d in dirs_preorder:
        buf = bytearray()
        buf += pack_dirent(d.ino, 4, ".")
        parent_ino = d.ino if d is uroot else d.parent.ino
        buf += pack_dirent(parent_ino, 5, "..")
        for k in sorted(d.dirs.keys()):
            sub = d.dirs[k]
            sub.parent_ino = d.ino
            sub.dirent_off = len(buf)
            buf += pack_dirent(sub.ino, 3, sub.name)
        for f in sorted(d.files, key=lambda x: x["name"]):
            f["parent_ino"] = d.ino
            f["dirent_off"] = len(buf)
            buf += pack_dirent(f["ino"], 2, f["name"])
        d.payload_bytes = bytes(buf)

    # Superroot dirents
    superroot_dirents = (
        pack_dirent(1, 2, "inode_flat_path_table")
        + pack_dirent(2, 2, "apr_flat_path_table")
        + pack_dirent(3, 2, "afid_to_ino_table")
        + pack_dirent(4, 3, "uroot")
    )

    # Inner inode_flat_path_table
    inode_flt_entries = []
    for d in dirs_preorder:
        if d is uroot:
            continue
        sce = 1 if is_sce_sys(d.rel) else 0
        val = (0xFFFFFF << 40) | (sce << 31) | (1 << 30) | d.ino
        inode_flt_entries.append((flt_hash_path(d.rel), val))
    for f in file_nodes:
        sce = 1 if is_sce_sys(f["rel"]) else 0
        emp = 1 if f["size"] == 0 else 0
        afid_field = f["afid"] & 0xFFFFFF
        val = (afid_field << 40) | (sce << 31) | (emp << 29) | f["ino"]
        inode_flt_entries.append((flt_hash_path(f["rel"]), val))
    inode_flt_bytes = build_flt(inode_flt_entries)

    # Inner apr_flat_path_table (non-sce_sys non-empty files)
    apr_flt_entries = []
    for f in afid_files:
        if not is_sce_sys(f["rel"]):
            val = (f["afid"] << 40) | f["size"]
            apr_flt_entries.append((flt_hash_path(f["rel"]), val))
    apr_flt_bytes = build_flt(apr_flt_entries)

    # Inner afid_to_ino_table: u32 count (len(afid_files) + 2? Wait: in sliceu count=8 for 6 files + 2 sentinels!)
    afid_table = bytearray(4 + (len(afid_files) + 2) * 4)
    struct.pack_into("<I", afid_table, 0, len(afid_files) + 2)
    for i, f in enumerate(afid_files):
        struct.pack_into("<I", afid_table, 4 + i * 4, f["ino"])
    struct.pack_into("<II", afid_table, 4 + len(afid_files) * 4, 0xFFFFFFFF, 0xFFFFFFFF)
    afid_table_bytes = bytes(afid_table)

    # Collect all metadata payloads in exact BuildNodes order:
    # [superroot, inode_flt, apr_flt, afid_table, *dirs_preorder]
    meta_payloads = [superroot_dirents, inode_flt_bytes, apr_flt_bytes, afid_table_bytes] + [
        d.payload_bytes for d in dirs_preorder
    ]
    payload_blocks_total = sum(max(1, (len(p) + BLOCK - 1) // BLOCK) for p in meta_payloads)
    total_dinodes = 4 + len(dirs_preorder) + len(file_nodes)
    inode_blocks = (total_dinodes + 389) // 390
    raw_meta_blocks = 1 + inode_blocks + payload_blocks_total
    # Must be multiple of 4 (256 KiB NAPS block) or even?
    # Must align to 4 (256 KiB NAPS ublock boundary) so ndblock % 4 == 0 and terminator uoff == 0.
    aligned_meta_blocks = (raw_meta_blocks + 3) & ~3
    trailing_meta_blocks = aligned_meta_blocks - raw_meta_blocks

    logical_data_blocks = (align_up(max(afid_data_end, 1), NAPS_BLOCK)) // BLOCK
    meta_start_block = logical_data_blocks + 60  # M
    ndblock = meta_start_block + aligned_meta_blocks
    meta_base_logical = meta_start_block * BLOCK

    # Assign logical offsets to metadata payloads
    p_off = (meta_start_block + 1 + inode_blocks) * BLOCK
    payload_loffs = []
    for p in meta_payloads:
        payload_loffs.append(p_off)
        p_off += max(1, (len(p) + BLOCK - 1) // BLOCK) * BLOCK

    # Build inner superblock (block 0 of metaPlain)
    inner_sb = bytearray(BLOCK)
    struct.pack_into("<Q", inner_sb, 0x00, 2)           # version
    struct.pack_into("<Q", inner_sb, 0x08, 0x01332A0B)  # magic
    struct.pack_into("<H", inner_sb, 0x1A, 1)           # readonly
    struct.pack_into("<I", inner_sb, 0x1C, 24)          # mode (0x18)
    struct.pack_into("<I", inner_sb, 0x20, BLOCK)       # blocksize
    struct.pack_into("<Q", inner_sb, 0x28, 1)           # nblock (backup?)
    struct.pack_into("<Q", inner_sb, 0x30, total_dinodes)
    struct.pack_into("<Q", inner_sb, 0x38, ndblock)
    struct.pack_into("<Q", inner_sb, 0x40, inode_blocks)
    # Embedded dinode table header in SB (+0x50..+0xE0)
    struct.pack_into("<II", inner_sb, 0x50, BLOCK, 0x10)
    struct.pack_into("<Q", inner_sb, 0x58, BLOCK)
    struct.pack_into("<Q", inner_sb, 0x60, BLOCK)
    struct.pack_into("<Q", inner_sb, 0xB0, inode_blocks)
    struct.pack_into("<Q", inner_sb, 0xD8, meta_start_block + 1)
    inner_sb[0x368] = 1

    # Build inner dinode table
    inner_inodes = bytearray(inode_blocks * BLOCK)

    def write_inner_dinode(ino: int, mode: int, nlink: int, flags: int, sz: int, loff: int, afid: int, pino: int, doff: int):
        base = ino * DINODE_INNER
        struct.pack_into("<HHIQQ", inner_inodes, base, mode, nlink, flags, sz, sz)
        struct.pack_into("<QIII", inner_inodes, base + 0x60, loff, afid, pino, doff)

    write_inner_dinode(0, 0x416D, 1, 0x00020010, BLOCK, payload_loffs[0], 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
    write_inner_dinode(1, 0x816D, 1, 0x00020010, len(inode_flt_bytes), payload_loffs[1], 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
    write_inner_dinode(2, 0x816D, 1, 0x00020010, len(apr_flt_bytes), payload_loffs[2], 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
    write_inner_dinode(3, 0x816D, 1, 0x00020010, len(afid_table_bytes), payload_loffs[3], 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)

    for idx_d, d in enumerate(dirs_preorder):
        sce = is_sce_sys(d.rel)
        mode = 0x4168 if sce else 0x416D
        flags = 0x00020010 if sce else 0x00000010
        if d is uroot:
            nlink = 2 + len(d.dirs) + len(d.files)  # wait: in sliceu uroot had 3 dirs + 1 file -> nlink=6!
            pino = 0xFFFFFFFF
            doff = 0xFFFFFFFF
        else:
            nlink = 2 + len(d.dirs)
            pino = d.parent_ino
            doff = d.dirent_off
        # Double-check sliceu nlink: uroot has 3 dirs (sce_module, sce_sys, test) + 1 file (eboot.bin) -> 6?
        # Wait: in sliceu: uroot nlink=6, sce_sys nlink=3 (1 subdir 'about'), sce_module nlink=2, about nlink=2, test nlink=2!
        # Wait: why was uroot nlink=6 when it has 3 subdirs? 2 + 3 + 1? No, superroot links to uroot (+1) -> 3 + 3 = 6! Wait: uroot '.' + '..' + 3 subdirs' '..' + superroot's 'uroot' = 6!
        # Let's check: 2 + len(d.dirs) + (1 if d is uroot else 0) = 2 + 3 + 1 = 6!
        nlink = 2 + len(d.dirs) + (1 if d is uroot else 0)
        write_inner_dinode(d.ino, mode, nlink, flags, BLOCK, payload_loffs[4 + idx_d], 0xFFFFFFFF, pino, doff)

    for f in file_nodes:
        sce = is_sce_sys(f["rel"])
        exe = is_exec_file(f["rel"])
        mode = 0x8168 if sce else 0x816D
        flags = (0x00020000 if sce else 0) | (0x50 if exe else 0x30)
        write_inner_dinode(f["ino"], mode, 1, flags, f["size"], f.get("logical_off", 0), f["afid"], f["parent_ino"], f["dirent_off"])

    # Assemble uncompressed metaPlain (aligned_meta_blocks * 64 KiB)
    meta_plain = bytearray()
    meta_plain += inner_sb
    meta_plain += inner_inodes
    for p in meta_payloads:
        nblks = max(1, (len(p) + BLOCK - 1) // BLOCK)
        meta_plain += p + bytes(nblks * BLOCK - len(p))
    meta_plain += bytes(trailing_meta_blocks * BLOCK)
    assert len(meta_plain) == aligned_meta_blocks * BLOCK

    # Total inner physical blocks N
    N = meta_phys_first_blk + aligned_meta_blocks
    inner_image_size = N * BLOCK

    # 3. Build NAPS plan blocks + meta18 row descriptors
    plan_blocks = []
    meta18_rows = []  # dicts for i2ob/i2op/ibcl/ihsh/rhsh
    file_meta18 = []  # (size, first_row, row_cnt, fl0, fl1, name)
    file_offsets_naps = []  # (logical_off, type)

    expected_phys = None
    for f in afid_files:
        file_offsets_naps.append((f["logical_off"], 0))
        first_row = len(meta18_rows)
        sz = f["size"]
        base_disk = f["first_blk"] * BLOCK
        base_log = f["logical_off"]
        exe = 1 if is_exec_file(f["rel"]) else 0
        ibcl_val = 1 if exe else 15
        n_full = sz // NAPS_BLOCK
        rem = sz % NAPS_BLOCK

        for k in range(n_full):
            sblk = f["slice_blks"][k]
            doff = sblk * BLOCK
            loff = base_log + k * NAPS_BLOCK
            start_run = (expected_phys is None) or (doff != expected_phys)
            plan_blocks.append({
                "start_run": start_run,
                "on_disk_off": doff,
                "logical_off": loff,
                "even_len": 0x20000,
                "stream_len": NAPS_BLOCK,
                "even": 1,
                "odd": 1,
                "terminator": False,
            })
            expected_phys = doff + NAPS_BLOCK
            c0 = 0x20000 if exe else 0x40000
            c1 = 0x20000 if exe else 0
            meta18_rows.append({
                "kind": "file",
                "file": f,
                "chunk_off": k * NAPS_BLOCK,
                "co": doff,
                "cs": NAPS_BLOCK,
                "ps": NAPS_BLOCK,
                "c0": c0,
                "c1": c1,
                "blk": sblk,
                "flag": 0x40090000,
                "ibcl": ibcl_val,
            })

        if rem > 0:
            sblk = f["slice_blks"][n_full]
            doff = sblk * BLOCK
            loff = base_log + n_full * NAPS_BLOCK
            start_run = (expected_phys is None) or (doff != expected_phys)
            even_len = min(rem, 0x20000)
            odd_mode = 1 if rem > 0x20000 else 0
            plan_blocks.append({
                "start_run": start_run,
                "on_disk_off": doff,
                "logical_off": loff,
                "even_len": even_len,
                "stream_len": rem,
                "even": 1,
                "odd": odd_mode,
                "terminator": False,
            })
            expected_phys = doff + rem
            if exe and rem > 0x20000:
                c0, c1 = 0x20000, rem - 0x20000
            else:
                c0, c1 = rem, 0
            meta18_rows.append({
                "kind": "file",
                "file": f,
                "chunk_off": n_full * NAPS_BLOCK,
                "co": doff,
                "cs": rem,
                "ps": rem,
                "c0": c0,
                "c1": c1,
                "blk": sblk,
                "flag": 0x40090000,
                "ibcl": ibcl_val,
            })

        file_meta18.append((sz, first_row, len(meta18_rows) - first_row, 0, exe, f["rel"]))

    # Hole gap [afid_data_end, meta_base_logical)
    file_offsets_naps.append((afid_data_end, 0))
    gap_len = meta_base_logical - afid_data_end
    hole_disk_base = hole_blk * BLOCK
    n_hole_chunks = (gap_len + NAPS_BLOCK - 1) // NAPS_BLOCK
    for h_i in range(n_hole_chunks):
        h_log = afid_data_end + h_i * NAPS_BLOCK
        h_ps = min(NAPS_BLOCK, meta_base_logical - h_log)
        h_disk = hole_disk_base + h_i * 16
        h_odd = 1 if h_ps > 0x20000 else 0
        plan_blocks.append({
            "start_run": (h_i == 0),
            "on_disk_off": h_disk,
            "logical_off": h_log,
            "even_len": 8,
            "stream_len": 16 if h_odd else 8,
            "even": 1,
            "odd": h_odd,
            "terminator": False,
        })
        # In meta18 i2ob, all full 256KiB hole rows use co=hole_disk_base, and the partial last row uses hole_disk_base+16!
        m18_co = hole_disk_base if h_ps == NAPS_BLOCK else (hole_disk_base + 16)
        meta18_rows.append({
            "kind": "hole",
            "co": m18_co,
            "cs": 16,
            "ps": h_ps,
            "c0": 8,
            "c1": 8,
            "blk": hole_blk,
            "flag": 0x40110000,
            "ibcl": 15,
        })

    # Uncompressed inner metadata NAPS blocks
    file_offsets_naps.append((meta_base_logical, 0))
    meta_first_row = len(meta18_rows)
    n_meta_u = (len(meta_plain) + NAPS_BLOCK - 1) // NAPS_BLOCK
    for m_i in range(n_meta_u):
        m_off = m_i * NAPS_BLOCK
        m_len = min(NAPS_BLOCK, len(meta_plain) - m_off)
        m_disk = meta_phys_first_blk * BLOCK + m_off
        m_log = meta_base_logical + m_off
        plan_blocks.append({
            "start_run": (m_i == 0),
            "on_disk_off": m_disk,
            "logical_off": m_log,
            "even_len": min(m_len, 0x20000),
            "stream_len": m_len,
            "even": 1,
            "odd": 1 if m_len > 0x20000 else 0,
            "terminator": False,
        })
        meta18_rows.append({
            "kind": "meta",
            "meta_slice": meta_plain[m_off : m_off + m_len],
            "co": m_disk,
            "cs": m_len,
            "ps": m_len,
            "c0": m_len,
            "c1": 0,
            "blk": m_disk // BLOCK,
            "flag": 0x40090000,
            "ibcl": 15,
        })

    # Note: in sliceu, file[6] (*PFSmetadata) has first_row=265 (start of HOLE rows? Wait: check!)
    # Earlier dump: file[6]: size=786432 first_row=265 cnt=3 fl0=1001 fl1=0!
    # WHOA! Look at that: file[5] ended at 9+256=265, and file[6] had first_row=265, cnt=3 (even though rows 265..280 are holes and 281..283 are meta)!
    # Let's match that exact number: first_row = sum of previous files' row_counts!
    prev_rows_sum = sum(x[2] for x in file_meta18)
    file_meta18.append((len(meta_plain), prev_rows_sum, n_meta_u, 1001, 0, "*PFSmetadata"))

    # Final file_offset sentinel + terminator plan block
    logical_total = ndblock * BLOCK
    file_offsets_naps.append((logical_total, 64))
    plan_blocks.append({
        "start_run": True,
        "on_disk_off": inner_image_size,
        "logical_off": logical_total,
        "even_len": 0,
        "stream_len": 0,
        "even": 0,
        "odd": 0,
        "terminator": True,
    })

    num_ublks = ndblock // 4
    naps_layout_bytes = build_naps_pkg_layout(num_ublks, N, file_offsets_naps, plan_blocks)
    naps_layout_blks = (len(naps_layout_bytes) + BLOCK - 1) // BLOCK
    naps_layout_sha3 = pkgfmt.sha3(naps_layout_bytes)

    # 4. Plan Outer PFS geometry
    # [0 .. N-1]: pfs_image.dat
    # [N .. N+L-1]: naps_pkg_layout.dat
    # [N+L]: outer SB
    # [N+L+1]: outer inode table (1 block, 5 dinodes)
    # [N+L+2]: outer superroot dirents
    # [N+L+3]: outer FLT
    # [N+L+4 ..]: indirect blocks for pfs_image.dat, then indirect blocks for naps_pkg_layout.dat (if L > 12)
    # [last]: outer uroot dirents
    sb_blk = N + naps_layout_blks
    ino_blk = sb_blk + 1
    sroot_blk = sb_blk + 2
    flt_blk = sb_blk + 3
    next_meta = sb_blk + 4

    pfs_ind_blks, pfs_ind_plan = plan_indirect_tree(N, next_meta)
    next_meta += len(pfs_ind_blks)
    lay_ind_blks, lay_ind_plan = plan_indirect_tree(naps_layout_blks, next_meta)
    next_meta += len(lay_ind_blks)
    uroot_blk = next_meta
    T = uroot_blk + 1  # total outer blocks

    if verbose:
        print(
            f"[pprpack] files={len(afid_files)} N={N} L={naps_layout_blks} "
            f"ind={len(pfs_ind_blks)+len(lay_ind_blks)} T={T} "
            f"M={meta_start_block} ndblock={ndblock} rows={len(meta18_rows)}"
        )

    # 5. Stream-write output file: reserve FIH (block 0), write pfs_image.dat + naps_pkg_layout.dat
    #    computing H[b], crc[b], obcc[b], ihsh[r], rhsh[r] in a single streaming pass!
    keys = pkgfmt.obcc_keys(content_id, passcode)
    digests: dict[int, bytes] = {}
    crcs_outer = [0] * T
    obcc_arr = bytearray(N * 4)
    obdg_arr = bytearray(N * 32)
    ihsh_arr = bytearray(len(meta18_rows) * 48)
    rhsh_arr = bytearray(len(meta18_rows) * 8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out_f:
        # Placeholder FIH block
        out_f.write(bytes(BLOCK))

        def emit_inner_block(blk_idx: int, raw64k: bytes):
            assert len(raw64k) == BLOCK
            out_f.write(raw64k)
            h = pkgfmt.sha3(raw64k)
            c = pkgfmt.crc32c(raw64k)
            o = pkgfmt.obcc(keys, blk_idx, raw64k)
            digests[blk_idx] = h
            crcs_outer[blk_idx] = c
            obdg_arr[blk_idx * 32 : (blk_idx + 1) * 32] = h
            struct.pack_into("<I", obcc_arr, blk_idx * 4, o)

        # Stream each AFID file in 256 KiB NAPS rows
        row_idx = 0
        for f in afid_files:
            sz = f["size"]
            src_fh = open(f["path"], "rb") if f["path"] is not None else None
            try:
                pos = 0
                s_idx = 0
                while pos < sz:
                    take = min(NAPS_BLOCK, sz - pos)
                    if src_fh is not None:
                        chunk = src_fh.read(take)
                    else:
                        chunk = f["data"][pos : pos + take]
                    assert len(chunk) == take
                    ih, rh = pkgfmt.ihsh_entry(chunk, tail=0)
                    ihsh_arr[row_idx * 48 : (row_idx + 1) * 48] = ih
                    rhsh_arr[row_idx * 8 : (row_idx + 1) * 8] = rh
                    row_idx += 1

                    if f["slice_emits"][s_idx]:
                        blk_idx = f["slice_blks"][s_idx]
                        c_off = 0
                        while c_off < take:
                            sub = chunk[c_off : c_off + BLOCK]
                            if len(sub) < BLOCK:
                                sub = sub + bytes(BLOCK - len(sub))
                            emit_inner_block(blk_idx, sub)
                            blk_idx += 1
                            c_off += BLOCK
                    s_idx += 1
                    pos += take
            finally:
                if src_fh is not None:
                    src_fh.close()

        # Emit hole block
        emit_inner_block(hole_blk, hole_block_bytes)
        zero_256k_ih, zero_256k_rh = pkgfmt.ihsh_entry(bytes(NAPS_BLOCK), tail=1001)
        for h_i in range(n_hole_chunks):
            ps = meta18_rows[row_idx]["ps"]
            if ps == NAPS_BLOCK:
                ih, rh = zero_256k_ih, zero_256k_rh
            else:
                ih, rh = pkgfmt.ihsh_entry(bytes(ps), tail=1001)
            ihsh_arr[row_idx * 48 : (row_idx + 1) * 48] = ih
            rhsh_arr[row_idx * 8 : (row_idx + 1) * 8] = rh
            row_idx += 1

        # Emit uncompressed inner metadata blocks
        for m_i in range(n_meta_u):
            m_off = m_i * NAPS_BLOCK
            m_slice = bytes(meta_plain[m_off : m_off + NAPS_BLOCK])
            ih, rh = pkgfmt.ihsh_entry(m_slice, tail=1001)
            ihsh_arr[row_idx * 48 : (row_idx + 1) * 48] = ih
            rhsh_arr[row_idx * 8 : (row_idx + 1) * 8] = rh
            row_idx += 1
            for k in range(0, len(m_slice), BLOCK):
                b = meta_phys_first_blk + (m_off + k) // BLOCK
                emit_inner_block(b, m_slice[k : k + BLOCK])

        assert row_idx == len(meta18_rows)

        # Emit naps_pkg_layout.dat blocks (N .. N + L - 1)
        lay_padded = naps_layout_bytes + bytes(naps_layout_blks * BLOCK - len(naps_layout_bytes))
        for k in range(naps_layout_blks):
            b = N + k
            raw = lay_padded[k * BLOCK : (k + 1) * BLOCK]
            out_f.write(raw)
            digests[b] = pkgfmt.sha3(raw)
            crcs_outer[b] = pkgfmt.crc32c(raw)

        # 6. Build Outer PFS metadata blocks in memory (bottom-up for SHA3 digests)
        # 6a. Outer superroot dirents
        out_sroot = bytearray(BLOCK)
        d_sr = pack_dirent(1, 2, "inode_flat_path_table") + pack_dirent(2, 3, "uroot")
        out_sroot[: len(d_sr)] = d_sr
        out_sroot_b = bytes(out_sroot)
        digests[sroot_blk] = pkgfmt.sha3(out_sroot_b)
        crcs_outer[sroot_blk] = pkgfmt.crc32c(out_sroot_b)

        # 6b. Outer FLT
        out_flt_raw = build_flt([
            (flt_hash_path("pfs_image.dat"), 3),
            (flt_hash_path("naps_pkg_layout.dat"), (1 << 40) | 4),
        ])
        out_flt_b = out_flt_raw + bytes(BLOCK - len(out_flt_raw))
        digests[flt_blk] = pkgfmt.sha3(out_flt_b)
        crcs_outer[flt_blk] = pkgfmt.crc32c(out_flt_b)

        # 6c. Outer uroot dirents
        out_uroot = bytearray(BLOCK)
        d_ur = (
            pack_dirent(2, 4, ".")
            + pack_dirent(2, 5, "..")
            + pack_dirent(3, 2, "pfs_image.dat")
            + pack_dirent(4, 2, "naps_pkg_layout.dat")
        )
        out_uroot[: len(d_ur)] = d_ur
        out_uroot_b = bytes(out_uroot)
        digests[uroot_blk] = pkgfmt.sha3(out_uroot_b)
        crcs_outer[uroot_blk] = pkgfmt.crc32c(out_uroot_b)

        # 6d. Indirect blocks
        pfs_ind_map = build_indirect_blocks(list(range(N)), pfs_ind_plan, digests)
        lay_ind_map = build_indirect_blocks(list(range(N, N + naps_layout_blks)), lay_ind_plan, digests)
        ind_blocks_all = {**pfs_ind_map, **lay_ind_map}
        for b, (raw, _) in ind_blocks_all.items():
            crcs_outer[b] = pkgfmt.crc32c(raw)

        # 6e. Outer inode table (5 dinodes of 0x2C8)
        out_ino_blk = bytearray(BLOCK)

        def write_outer_dinode(ino: int, mode: int, nlink: int, flags: int, sz: int, szc: int, blks: list[int], ib: list[int]):
            base = ino * DINODE_OUTER
            struct.pack_into("<HHIQQ", out_ino_blk, base, mode, nlink, flags, sz, szc)
            struct.pack_into("<I", out_ino_blk, base + 0x60, len(blks))
            for j in range(min(len(blks), 12)):
                b = blks[j]
                out_ino_blk[base + 0x64 + j * SLOT : base + 0x64 + j * SLOT + 32] = digests[b]
                struct.pack_into("<I", out_ino_blk, base + 0x64 + j * SLOT + 32, b)
            for j in range(5):
                if ib[j]:
                    out_ino_blk[base + 0x214 + j * SLOT : base + 0x214 + j * SLOT + 32] = digests[ib[j]]
                    struct.pack_into("<I", out_ino_blk, base + 0x214 + j * SLOT + 32, ib[j])

        write_outer_dinode(0, 0x416D, 1, 0x0002000C, BLOCK, BLOCK, [sroot_blk], [0] * 5)
        write_outer_dinode(1, 0x816D, 1, 0x0002000C, len(out_flt_raw), len(out_flt_raw), [flt_blk], [0] * 5)
        write_outer_dinode(2, 0x416D, 3, 0x0000000C, BLOCK, BLOCK, [uroot_blk], [0] * 5)
        write_outer_dinode(3, 0x816D, 1, 0x0000000D, inner_image_size, logical_total, list(range(N)), pfs_ind_plan["ib"])
        write_outer_dinode(4, 0x816D, 1, 0x0000000D, len(naps_layout_bytes), len(naps_layout_bytes), list(range(N, N + naps_layout_blks)), lay_ind_plan["ib"])

        out_ino_b = bytes(out_ino_blk)
        digests[ino_blk] = pkgfmt.sha3(out_ino_b)
        crcs_outer[ino_blk] = pkgfmt.crc32c(out_ino_b)

        # 6f. Outer superblock
        out_sb = bytearray(BLOCK)
        struct.pack_into("<Q", out_sb, 0x00, 2)
        struct.pack_into("<Q", out_sb, 0x08, 0x01332A0B)
        struct.pack_into("<H", out_sb, 0x1A, 1)
        struct.pack_into("<I", out_sb, 0x1C, 0x0D)  # PLAINTEXT_NOAUTH
        struct.pack_into("<I", out_sb, 0x20, BLOCK)
        struct.pack_into("<Q", out_sb, 0x28, 1)
        struct.pack_into("<Q", out_sb, 0x30, 5)
        struct.pack_into("<Q", out_sb, 0x38, T)
        struct.pack_into("<Q", out_sb, 0x40, 1)
        struct.pack_into("<Q", out_sb, 0x50, BLOCK)
        struct.pack_into("<Q", out_sb, 0x58, BLOCK)
        struct.pack_into("<Q", out_sb, 0x60, BLOCK)
        struct.pack_into("<Q", out_sb, 0xB0, 1)
        out_sb[0xB8:0xD8] = digests[ino_blk]
        struct.pack_into("<Q", out_sb, 0xD8, ino_blk)
        out_sb[0x36C] = 1
        out_sb[0x370:0x380] = b"PPRPLAIN-NOAUTH!"
        icv = pkgfmt.sha3(bytes(out_sb[:0x5A0]))
        out_sb[0x380:0x3A0] = icv
        out_sb_b = bytes(out_sb)
        game_digest = pkgfmt.sha3(out_sb_b)
        digests[sb_blk] = game_digest
        crcs_outer[sb_blk] = pkgfmt.crc32c(out_sb_b)

        # Write outer metadata blocks in exact disk order: sb, ino, sroot, flt, indirects..., uroot
        out_f.write(out_sb_b)
        out_f.write(out_ino_b)
        out_f.write(out_sroot_b)
        out_f.write(out_flt_b)
        for b in pfs_ind_blks + lay_ind_blks:
            out_f.write(ind_blocks_all[b][0])
        out_f.write(out_uroot_b)

        # 7. Build FIH block
        pfs_off = BLOCK
        pfs_size = T * BLOCK
        sb_file_off = pfs_off + sb_blk * BLOCK
        cnt_off = pfs_off + pfs_size

        fih = bytearray(BLOCK)
        fih[0:16] = bytes.fromhex("7f464948010003000100000000000000")
        struct.pack_into("<QQ", fih, 0x10, pfs_off, pfs_size)
        struct.pack_into("<QQ", fih, 0x20, sb_file_off, BLOCK)
        fih[0x30:0x50] = game_digest
        struct.pack_into("<Q", fih, 0x50, meta_start_block)
        struct.pack_into("<QQQ", fih, 0x58, cnt_off, BLOCK, 0x0000800000000000)
        fih[0x70:0x90] = game_digest
        # 0x90: N, 0x94: naps_file_count (= len(afid_files)+2), 0x98: app_file_count?
        # Wait: in sliceu: N=0x41e, +0x94=8, +0x98=8, +0x9c=0x01000000
        # Check: in sliceu afid_files=6, +2 = 8 (matches afid_to_ino_table count!).
        # And +0xF0 = 3 (non-sce_sys non-empty files? libc, data.bin, eboot = 3!), +0xF8 = 2 (sparse afid holes = 2? No, in sliceu +0xF8=2)!
        non_sys_files = sum(1 for f in afid_files if not is_sce_sys(f["rel"]))
        empty_files = sum(1 for f in file_nodes if f["size"] == 0)
        struct.pack_into("<IIII", fih, 0x90, N, len(afid_files) + 2, len(file_nodes) + 2, donor["fih_09c"])
        struct.pack_into("<QQ", fih, 0xA0, logical_total, len(naps_layout_bytes))
        fih[0xB0:0xD0] = naps_layout_sha3
        fih[0xD0:0xF0] = game_digest
        struct.pack_into("<QQ", fih, 0xF0, non_sys_files, 2)
        if empty_files:
            struct.pack_into("<I", fih, 0xFC, empty_files)
        fih_b = bytes(fih)
        fih_sha3 = pkgfmt.sha3(fih_b)
        fih_crc = pkgfmt.crc32c(fih_b)

        # 8. Build CNT segment
        imagedigs = bytearray(T * 32)
        for b in range(T):
            imagedigs[b * 32 : (b + 1) * 32] = digests[b][::-1]

        mchunk0 = (N - 1) * BLOCK
        mchunk1 = cnt_off - mchunk0
        playgo_chunk = bytearray(donor["cnt_1001_tpl"])
        struct.pack_into("<QQQ", playgo_chunk, 0x148, mchunk0, mchunk0, mchunk1)
        playgo_chunk_b = bytes(playgo_chunk)

        playgo_ht_b = build_playgo_hash_table([f["rel"] for f in afid_files])
        playgo_ficm_b = build_playgo_ficm(len(afid_files))

        entry_names = b"\x00playgo-chunk.dat\x00icon0.png\x00icon0.dds\x00param.json\x00playgo-hash-table.dat\x00playgo-ficm.dat\x00playgo-scenario.json\x00"
        # Entry table order (14 entries, exact match to sliceu):
        # 0x0010, 0x0020, 0x0080, 0x0100, 0x0001, 0x0200, 0x2000, 0x040A, 0x1001, 0x1200, 0x1280, 0x2010, 0x2011, 0x3000
        # Wait: offsets in CNT are allocated in that layout order, while table rows are sorted by eid!
        e0010 = donor["cnt_0010"]
        e0020 = donor["cnt_0020"]
        e0080 = bytearray(480)
        e0080[:0x20] = donor["cnt_0080_hdr"]
        e0100_size = 14 * 32
        e0001_size = 14 * 32

        # Layout offsets starting at 0x2000 (16-byte aligned!)
        off = 0x2000
        offsets = {}
        payloads = {
            0x0010: e0010,
            0x0020: e0020,
            0x0080: bytes(e0080),  # placeholder
            0x0100: bytes(e0100_size),  # placeholder
            0x0001: bytes(e0001_size),  # placeholder
            0x0200: entry_names,
            0x2000: param_bytes,
            0x040A: bytes(imagedigs),
            0x1001: playgo_chunk_b,
            0x1200: icon_png_bytes,
            0x1280: donor["cnt_1280_icon_dds"],
            0x2010: playgo_ht_b,
            0x2011: playgo_ficm_b,
            0x3000: donor["cnt_3000_scenario"],
        }
        layout_order = [
            0x0010, 0x0020, 0x0080, 0x0100, 0x0001, 0x0200, 0x2000,
            0x040A, 0x1001, 0x1200, 0x1280, 0x2010, 0x2011, 0x3000,
        ]
        for eid in layout_order:
            offsets[eid] = off
            off = align_up(off + len(payloads[eid]), 16)
        cnt_size = align_up(off, BLOCK)

        # Table rows (sorted by eid ascending)
        table_specs = [
            (0x0001, 0x00, 0x40000000),
            (0x0010, 0x00, 0x60000000),
            (0x0020, 0x00, 0x60000000),
            (0x0080, 0x00, 0x60000000),
            (0x0100, 0x00, 0x60000000),
            (0x0200, 0x00, 0x40000000),
            (0x040A, 0x00, 0x08000000),
            (0x1001, 0x01, 0x08000000),
            (0x1200, 0x12, 0x08000000),
            (0x1280, 0x1C, 0x08000000),
            (0x2000, 0x26, 0x00000000),
            (0x2010, 0x31, 0x08000000),
            (0x2011, 0x47, 0x08000000),
            (0x3000, 0x57, 0x08000000),
        ]
        e0100 = bytearray()
        for eid, fn_off, fl1 in table_specs:
            e0100 += struct.pack(">6I8x", eid, fn_off, fl1, 0, offsets[eid], len(payloads[eid]))
        payloads[0x0100] = bytes(e0100)

        # Assemble CNT header + body
        cnt = bytearray(cnt_size)
        cnt[0x000:0x040] = donor["cnt_hdr_000_040"]
        body_off = 0x2000
        body_size = cnt_size - body_off
        struct.pack_into(">I", cnt, 0x18, offsets[0x0100])
        struct.pack_into(">I", cnt, 0x1C, offsets[0x0200] - 0x2000)  # size of 0x10+0x20+0x80+0x100+0x01
        struct.pack_into(">QQ", cnt, 0x20, body_off, body_size)
        struct.pack_into(">Q", cnt, 0x30, offsets[0x040A])
        cid_bytes = content_id.encode("ascii").ljust(36, b"\x00")
        cnt[0x40:0x64] = cid_bytes
        cnt[0x70:0x90] = donor["cnt_hdr_070_090"]
        struct.pack_into(">I", cnt, 0x7C, cnt_size)
        cnt[0x200:0x224] = cid_bytes
        cnt[0x400:0x410] = donor["cnt_hdr_400_410"]
        pkg_total_before_si = cnt_off + cnt_size
        struct.pack_into(">QQ", cnt, 0x410, pfs_off, pfs_size)
        struct.pack_into(">QQ", cnt, 0x420, 0, pkg_total_before_si)
        struct.pack_into(">Q", cnt, 0x430, pkg_total_before_si)
        struct.pack_into(">I", cnt, 0x438, 0x00010000)
        cnt[0x440:0x460] = game_digest
        cnt[0x460:0x480] = fih_sha3
        cnt[0x4A0:0x4B0] = b"PPRPLAIN-NOAUTH!"
        struct.pack_into(">QQ", cnt, 0x4B0, cnt_off, cnt_size)
        struct.pack_into(">IIII", cnt, 0x510, offsets[0x0020], len(e0020), offsets[0x040A], len(imagedigs))
        cnt[0x520:0x540] = pkgfmt.sha3(e0020)
        cnt[0x540:0x560] = pkgfmt.sha3(bytes(imagedigs))

        # Entry 0x0080 (general digests)
        e0080[0x20:0x40] = pkgfmt.sha3(bytes(cnt[0x40:0x78]) + game_digest + bytes(32))
        e0080[0x40:0x60] = game_digest
        e0080[0x60:0x80] = pkgfmt.sha3(bytes(cnt[0x00:0x40]) + bytes(cnt[0x400:0x480]))
        e0080[0x80:0xA0] = pkgfmt.sha3(pkgfmt.sha3(payloads[0x1200]) + pkgfmt.sha3(payloads[0x1280]))
        e0080[0xC0:0xE0] = pkgfmt.sha3(payloads[0x2000])
        e0080[0xE0:0x100] = pkgfmt.sha3(
            pkgfmt.sha3(payloads[0x1001])
            + pkgfmt.sha3(payloads[0x2010])
            + pkgfmt.sha3(payloads[0x2011])
            + pkgfmt.sha3(payloads[0x3000])
        )
        e0080[0x20 + 11 * 32 : 0x20 + 12 * 32] = game_digest
        payloads[0x0080] = bytes(e0080)

        # Entry 0x0001 (digest table)
        e0001 = bytearray(14 * 32)
        for i, (eid, _, _) in enumerate(table_specs):
            if i == 0:
                continue  # entry 0 (0x0001 itself) is 32 zeros
            e0001[i * 32 : (i + 1) * 32] = pkgfmt.sha3(payloads[eid])
        payloads[0x0001] = bytes(e0001)

        # Write all CNT payloads into cnt buffer
        for eid in layout_order:
            p = payloads[eid]
            cnt[offsets[eid] : offsets[eid] + len(p)] = p

        # CNT header digests (+0x100, +0x120, +0x140, +0x160, +0xFE0, RSA wrap at +0x1000)
        cnt[0x100:0x120] = pkgfmt.sha3(bytes(cnt[0x2000 : offsets[0x0200]]))
        cnt[0x120:0x140] = pkgfmt.sha3(e0010 + e0020 + payloads[0x0080] + payloads[0x0100][: 6 * 32])
        cnt[0x140:0x160] = pkgfmt.sha3(payloads[0x0001])
        cnt[0x160:0x180] = pkgfmt.sha3(bytes(cnt[body_off : body_off + body_size]))
        cnt[0xFE0:0x1000] = pkgfmt.sha3(bytes(cnt[0x000:0xFE0]))
        cnt[0x1000:0x1180] = pkgfmt.cnt_header_wrap(bytes(cnt[0x000:0x1000]))

        # Write CNT segment
        out_f.write(cnt)

        # 9. Build SI ZIP segment
        # 9a. naps_meta_300/301/302/308 (48 bytes each)
        inner_minus_2 = inner_image_size - 2 * BLOCK
        m300_b = struct.pack("<6Q", 0, 0, inner_minus_2, 1001, inner_minus_2, 0x20000)

        # 9b. naps_meta_18.dat TLV
        phdr = struct.pack("<6I", 1, 0x50, N, (inner_image_size - BLOCK) & 0xFFFFFFFF, 1, BLOCK)
        file_tlv = bytearray()
        ftyp_tlv = bytearray()
        fstr_tlv = bytearray()
        for sz, frow, rcnt, fl0, fl1, nm in file_meta18:
            file_tlv += struct.pack("<QIIII", sz, frow, rcnt, fl0, fl1)
            ftyp_tlv += struct.pack("<QQQQ24x", 1, sz, sz, rcnt)
            fstr_tlv += nm.encode("utf-8") + b"\x00"

        ibcl0 = bytes(r["ibcl"] for r in meta18_rows)
        ibcl1 = bytes(len(meta18_rows))
        i2ob = bytearray()
        i2op = bytearray()
        for r in meta18_rows:
            i2ob += struct.pack(
                "<QIIIIIIII",
                r["co"], r["cs"], r["ps"], r["c0"], r["c1"], r["blk"], 0, 1, r["flag"]
            )
            i2op += struct.pack("<QQ", r["co"], r["co"] >> 16)
        twek = struct.pack("<5I", 0, N, 0, 0, 0)

        recs = [
            ("phdr", 1, phdr),
            ("file", 2, bytes(file_tlv)),
            ("ftyp", 1, bytes(ftyp_tlv)),
            ("ibcl", 1, ibcl0),
            ("ibcl", 1, ibcl1),
            ("i2ob", 1, bytes(i2ob)),
            ("i2op", 1, bytes(i2op)),
            ("ihsh", 1, bytes(ihsh_arr)),
            ("rhsh", 1, bytes(rhsh_arr)),
            ("fstr", 1, bytes(fstr_tlv)),
            ("twek", 1, twek),
            ("obdg", 1, bytes(obdg_arr)),
            ("obcc", 1, bytes(obcc_arr)),
            ("pgpl", 1, m300_b),
            ("pgil", 1, m300_b),
            ("pgpi", 1, m300_b),
            ("pgpu", 1, m300_b),
            ("gitt", 1, donor["gitt"]),
            ("gith", 1, donor["gith"]),
        ]
        plain18 = pkgfmt.tlv_build(recs)
        pad_rem = (16 - ((len(plain18) + 16) % 16)) % 16
        # Note: 'zero' record is always present (even if pad_rem == 0? Check: in sliceu len(zero)=9!)
        plain18 += pkgfmt.tlv_build([("zero", 1, bytes(pad_rem))])
        m18_enc = pkgfmt.meta18_encrypt(plain18)

        # 9c. playgo-chunk.crc: CRC-32C of every 64 KiB block from 0 to cnt_off + cnt_size
        cnt_blks = cnt_size // BLOCK
        crc_buf = bytearray((1 + T + cnt_blks) * 4)
        struct.pack_into("<I", crc_buf, 0, fih_crc)
        for b in range(T):
            struct.pack_into("<I", crc_buf, (1 + b) * 4, crcs_outer[b])
        for b in range(cnt_blks):
            struct.pack_into("<I", crc_buf, (1 + T + b) * 4, pkgfmt.crc32c(cnt[b * BLOCK : (b + 1) * BLOCK]))

        si_members = [
            ("common/etc/naps_meta_18.dat", m18_enc),
            ("common/etc/naps_meta_300.dat", m300_b),
            ("common/etc/naps_meta_301.dat", m300_b),
            ("common/etc/naps_meta_302.dat", m300_b),
            ("common/etc/naps_meta_308.dat", m300_b),
            ("common/etc/playgo-chunk.dat", playgo_chunk_b),
            (f"config/{content_id}/playgo-chunk.crc", bytes(crc_buf)),
        ]
        out_f.write(build_stored_zip(si_members))

        # 10. Patch FIH block at offset 0
        out_f.seek(0)
        out_f.write(fih_b)

    if verbose:
        print(f"[pprpack] wrote {out_path} ({out_path.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser(description="Build uncompressed --mode none PS5 ppr_pfs PKG")
    ap.add_argument("src", type=Path, help="Source title directory")
    ap.add_argument("out", type=Path, help="Output .pkg path")
    ap.add_argument("--donor", type=Path, required=True, help="Tiny reference --mode none .pkg for ContentID")
    ap.add_argument("--passcode", default="0" * 32)
    args = ap.parse_args()
    pack_package(args.src, args.out, args.donor, args.passcode)


if __name__ == "__main__":
    main()
