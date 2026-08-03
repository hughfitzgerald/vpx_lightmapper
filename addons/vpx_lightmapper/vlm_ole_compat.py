#    Copyright (C) 2026
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>

"""
Cross-platform stand-in for the pywin32 / COM Structured Storage and CryptoAPI
calls that vlm_export.py uses to write .vpx files (which are Microsoft
Compound File Binary / OLE2 Structured Storage containers under the hood).

On Windows, vlm_export.py talks directly to the real thing via pythoncom /
win32com / win32crypt. Those wrap actual Win32 COM services (ole32.dll's
StgCreateStorageEx, advapi32.dll's CryptoAPI) -- there's nothing to "pip
install" for them on macOS/Linux because they aren't a packaging gap, they're
an OS service that doesn't exist there.

This module reimplements the narrow slice of that API surface vlm_export.py
actually calls (CreateStorage / CreateStream / Write / Commit, and an MD2
hash context) purely in Python, backed by:
  - A minimal but spec-compliant Compound File Binary (MS-CFB) writer, and
  - pycryptodome for MD2 (verified against the RFC 1319 test vectors).

Import this module under all four of the names vlm_export.py expects
(pythoncom, win32crypt, win32cryptcon, storagecon) -- see the import block in
vlm_export.py. Every name referenced there is defined below.

Design simplification: the Mini FAT / mini-stream mechanism (the optimization
CFB uses to pack small streams below a cutoff size into a shared mini-stream)
is disabled by setting the header's Mini Stream Cutoff Size to 0. This is a
legal, spec-compliant configuration -- readers are required to pull the
cutoff from the header rather than hardcode 4096 (olefile does this; see
olefile.py's self.minisectorcutoff = i32(header, 56)) -- and it means every
stream, however small, is written as an ordinary FAT-chained stream. That
removes an entire (fiddly, hard-to-verify-without-Windows) subsystem from
this implementation without sacrificing spec compliance.
"""

import struct

# ---------------------------------------------------------------------------
# storagecon / win32cryptcon "constants"
#
# vlm_export.py only ever OR's these together and passes them straight
# through to CreateStorage/CreateStream/Commit, which we ignore (we always
# create read-write, direct-mode, non-transacted children and only act on
# Commit() of the *root* storage). So these just need to be distinct bit
# flags, not the real Win32 values.
# ---------------------------------------------------------------------------

STGM_DIRECT = 1 << 0
STGM_TRANSACTED = 1 << 1
STGM_READWRITE = 1 << 2
STGM_SHARE_EXCLUSIVE = 1 << 3
STGM_CREATE = 1 << 4
STGFMT_DOCFILE = 1
STGC_DEFAULT = 0

PROV_RSA_FULL = 1
CRYPT_VERIFYCONTEXT = 1 << 0
CRYPT_NEWKEYSET = 1 << 1
CALG_MD2 = "MD2"
HP_HASHSIZE = "HASHSIZE"
HP_HASHVAL = "HASHVAL"

IID_IStorage = None  # unused placeholder, only ever passed through


# ---------------------------------------------------------------------------
# CryptoAPI stand-in (MD2 only -- that's all this addon ever asks for)
# ---------------------------------------------------------------------------


class _HashObject:
    def __init__(self, alg):
        if alg != CALG_MD2:
            raise NotImplementedError(
                f"vlm_ole_compat only implements MD2, not {alg!r}"
            )
        from Crypto.Hash import MD2

        self._h = MD2.new()

    def CryptHashData(self, data):
        self._h.update(bytes(data))

    def CryptGetHashParam(self, param):
        if param == HP_HASHSIZE:
            return self._h.digest_size
        elif param == HP_HASHVAL:
            return self._h.digest()
        raise NotImplementedError(f"Unsupported hash param {param!r}")

    def CryptDestroyHash(self):
        pass


class _CryptContext:
    def CryptCreateHash(self, alg):
        return _HashObject(alg)

    def CryptReleaseContext(self):
        pass


def CryptAcquireContext(container, provider, prov_type, flags):
    # Real signature takes 4 args (container, provider, prov_type, flags);
    # nothing here needs to touch an actual keystore, so this is a no-op
    # factory.
    return _CryptContext()


# ---------------------------------------------------------------------------
# Structured Storage stand-in
# ---------------------------------------------------------------------------


class _Stream:
    __slots__ = ("data", "name")

    def __init__(self, name):
        self.name = name
        self.data = b""

    def Write(self, data):
        self.data += bytes(data)

    def Commit(self, flags=0):
        pass  # streams are always "direct" mode here; nothing to flush


class _Storage:
    def __init__(self, name):
        self.name = name
        self.children = []  # list of (_Storage | _Stream), insertion order kept for stable output

    def CreateStorage(self, name, mode=0, reserved1=0, reserved2=0):
        sub = _Storage(name)
        self.children.append(sub)
        return sub

    def CreateStream(self, name, mode=0, reserved1=0, reserved2=0):
        st = _Stream(name)
        self.children.append(st)
        return st

    def Commit(self, flags=0):
        pass  # overridden on the root storage returned by StgCreateStorageEx


class _RootStorage(_Storage):
    def __init__(self, path):
        super().__init__("Root Entry")
        self._path = path

    def Commit(self, flags=0):
        write_compound_file(self, self._path)


def StgCreateStorageEx(
    path, mode, fmt, reserved, riid, stg_options=None, reserved2=None
):
    if fmt != STGFMT_DOCFILE:
        raise NotImplementedError(
            "vlm_ole_compat only writes STGFMT_DOCFILE containers"
        )
    return _RootStorage(path)


# ---------------------------------------------------------------------------
# MS-CFB (Compound File Binary) writer
#
# Reference: [MS-CFB] Compound File Binary File Format specification.
# Only the subset needed to produce a valid, minimal container is
# implemented -- see module docstring for the Mini FAT simplification.
# ---------------------------------------------------------------------------

SECTOR_SIZE = 512
FAT_ENTRIES_PER_SECTOR = SECTOR_SIZE // 4  # 128
DIFAT_ENTRIES_IN_HEADER = 109
DIFAT_ENTRIES_PER_SECTOR = (
    FAT_ENTRIES_PER_SECTOR - 1
)  # 127 (last slot is chain pointer)
DIR_ENTRY_SIZE = 128
DIR_ENTRIES_PER_SECTOR = SECTOR_SIZE // DIR_ENTRY_SIZE  # 4

FREESECT = 0xFFFFFFFF
ENDOFCHAIN = 0xFFFFFFFE
FATSECT = 0xFFFFFFFD
DIFSECT = 0xFFFFFFFC
NOSTREAM = 0xFFFFFFFF

STGTY_INVALID = 0
STGTY_STORAGE = 1
STGTY_STREAM = 2
STGTY_ROOT = 5

BLACK = 1


class _DirEntry:
    __slots__ = (
        "child",
        "left",
        "name",
        "node",
        "obj_type",
        "right",
        "size",
        "start_sector",
    )

    def __init__(self, name, obj_type, node):
        self.name = name
        self.obj_type = obj_type
        self.left = NOSTREAM
        self.right = NOSTREAM
        self.child = NOSTREAM
        self.start_sector = ENDOFCHAIN
        self.size = 0
        self.node = node  # back-reference to the _Storage/_Stream this entry represents


def _cfb_sort_key(name):
    # [MS-CFB] 2.6.4: entries are ordered first by name length, then by
    # case-insensitive comparison of the name. Names in this addon are all
    # plain ASCII (GameItem0, Image12, MAC, TableInfo, ...).
    return (len(name), name.upper())


def _build_sibling_tree(entry_ids, entries):
    """Build a balanced binary search tree (by CFB name ordering) over a
    list of directory-entry ids that are children of the same parent, and
    return the id of its root. Balance isn't required for correctness (any
    valid BST is readable), but keeping it balanced is trivial here and
    avoids pathological trees for tables with hundreds of streams."""
    if not entry_ids:
        return NOSTREAM
    ordered = sorted(entry_ids, key=lambda i: _cfb_sort_key(entries[i].name))

    def build(lo, hi):
        if lo > hi:
            return NOSTREAM
        mid = (lo + hi) // 2
        eid = ordered[mid]
        entries[eid].left = build(lo, mid - 1)
        entries[eid].right = build(mid + 1, hi)
        return eid

    return build(0, len(ordered) - 1)


def _flatten(root_storage):
    """Depth-first flatten of the in-memory Storage/Stream tree into a list
    of _DirEntry, with sibling trees and child pointers wired up. Root Entry
    is always assigned id 0, per [MS-CFB] 2.6.1."""
    entries = []

    def make_entry(node, obj_type):
        e = _DirEntry(node.name, obj_type, node)
        entries.append(e)
        return len(entries) - 1

    root_id = make_entry(root_storage, STGTY_ROOT)

    def add_children(storage_id, storage_node):
        child_ids = []
        for child in storage_node.children:
            if isinstance(child, _Storage):
                cid = make_entry(child, STGTY_STORAGE)
                child_ids.append(cid)
                add_children(cid, child)
            else:
                cid = make_entry(child, STGTY_STREAM)
                child_ids.append(cid)
        entries[storage_id].child = _build_sibling_tree(child_ids, entries)

    add_children(root_id, root_storage)
    return entries


def _pack_dir_entry(e):
    name_utf16 = e.name.encode("utf-16-le")
    if len(name_utf16) > 62:
        raise ValueError(f"CFB entry name too long (max 31 chars): {e.name!r}")
    name_field = name_utf16 + b"\x00\x00"
    name_field = name_field + b"\x00" * (64 - len(name_field))
    name_len = len(name_utf16) + 2  # includes null terminator, per spec

    return struct.pack(
        "<64sHBBIII16sIQQIQ",
        name_field,
        name_len,
        e.obj_type,
        BLACK,
        e.left,
        e.right,
        e.child,
        b"\x00" * 16,  # CLSID
        0,  # state bits
        0,  # creation time
        0,  # modified time
        e.start_sector,
        e.size,
    )


MINI_SECTOR_SIZE = 64
MINI_STREAM_CUTOFF_SIZE = 0x1000  # 4096, per [MS-CFB] 2.6.4 -- readers treat any
# other value as a defect and coerce it back to
# this, so it is NOT a configurable knob in
# practice (verified against olefile's own
# "Fixing the mini_stream_cutoff_size" clamp).
MINI_FAT_ENTRIES_PER_SECTOR = SECTOR_SIZE // 4  # 128, same layout as regular FAT


def write_compound_file(root_storage, path):
    entries = _flatten(root_storage)

    # Streams below the cutoff live in the mini stream (packed into 64-byte
    # mini-sectors, addressed via a separate MiniFAT); everything else is
    # stored as an ordinary chain of 512-byte sectors addressed via the FAT.
    mini_entries = [
        e
        for e in entries
        if e.obj_type == STGTY_STREAM and 0 < len(e.node.data) < MINI_STREAM_CUTOFF_SIZE
    ]
    regular_entries = [
        e
        for e in entries
        if e.obj_type == STGTY_STREAM and len(e.node.data) >= MINI_STREAM_CUTOFF_SIZE
    ]

    # --- Build the mini stream blob + MiniFAT chains -----------------------
    ministream_blob = bytearray()
    minifat = []  # grows as we pack mini-sectors; index = mini-sector number

    def alloc_mini_chain(data):
        n = (len(data) + MINI_SECTOR_SIZE - 1) // MINI_SECTOR_SIZE
        padded = bytes(data) + b"\x00" * (n * MINI_SECTOR_SIZE - len(data))
        start = len(minifat)
        for i in range(n):
            minifat.append(start + i + 1 if i < n - 1 else ENDOFCHAIN)
        ministream_blob.extend(padded)
        return start

    for e in mini_entries:
        e.start_sector = alloc_mini_chain(e.node.data)
        e.size = len(e.node.data)

    # --- Lay out ordinary (FAT-chained) sectors: regular streams, the
    #     ministream blob itself, the MiniFAT sectors, then the directory --
    sector_chains = []
    next_sector = 0

    def alloc_chain(data):
        nonlocal next_sector
        if len(data) == 0:
            return ENDOFCHAIN, 0
        n_sectors = (len(data) + SECTOR_SIZE - 1) // SECTOR_SIZE
        padded = bytes(data) + b"\x00" * (n_sectors * SECTOR_SIZE - len(data))
        start = next_sector
        for i in range(n_sectors):
            sector_chains.append(padded[i * SECTOR_SIZE : (i + 1) * SECTOR_SIZE])
        next_sector += n_sectors
        return start, len(data)

    for e in regular_entries:
        e.start_sector, e.size = alloc_chain(e.node.data)
    for e in entries:
        if e.obj_type == STGTY_STREAM and len(e.node.data) == 0:
            e.start_sector, e.size = ENDOFCHAIN, 0
        elif e.obj_type != STGTY_STREAM:
            e.start_sector, e.size = 0, 0

    root_entry = entries[0]
    if ministream_blob:
        root_entry.start_sector, root_entry.size = alloc_chain(bytes(ministream_blob))
    else:
        root_entry.start_sector, root_entry.size = ENDOFCHAIN, 0

    minifat_start = next_sector
    n_minifat_sectors = 0
    if minifat:
        n_minifat_sectors = (
            len(minifat) + MINI_FAT_ENTRIES_PER_SECTOR - 1
        ) // MINI_FAT_ENTRIES_PER_SECTOR
        padded_minifat = minifat + [FREESECT] * (
            n_minifat_sectors * MINI_FAT_ENTRIES_PER_SECTOR - len(minifat)
        )
        for s in range(n_minifat_sectors):
            chunk = padded_minifat[
                s * MINI_FAT_ENTRIES_PER_SECTOR : (s + 1) * MINI_FAT_ENTRIES_PER_SECTOR
            ]
            sector_chains.append(
                struct.pack(f"<{MINI_FAT_ENTRIES_PER_SECTOR}I", *chunk)
            )
        next_sector += n_minifat_sectors

    n_data_sectors = next_sector  # regular streams + ministream blob + minifat sectors

    # --- Lay out directory sectors ----------------------------------------
    dir_start = next_sector
    n_dir_entries_padded = (
        (len(entries) + DIR_ENTRIES_PER_SECTOR - 1) // DIR_ENTRIES_PER_SECTOR
    ) * DIR_ENTRIES_PER_SECTOR
    packed_entries = [_pack_dir_entry(e) for e in entries]
    empty_entry = struct.pack(
        "<64sHBBIII16sIQQIQ",
        b"\x00" * 64,
        0,
        STGTY_INVALID,
        0,
        NOSTREAM,
        NOSTREAM,
        NOSTREAM,
        b"\x00" * 16,
        0,
        0,
        0,
        0,
        0,
    )
    packed_entries += [empty_entry] * (n_dir_entries_padded - len(entries))
    n_dir_sectors = n_dir_entries_padded // DIR_ENTRIES_PER_SECTOR
    for s in range(n_dir_sectors):
        chunk = b"".join(
            packed_entries[
                s * DIR_ENTRIES_PER_SECTOR : (s + 1) * DIR_ENTRIES_PER_SECTOR
            ]
        )
        sector_chains.append(chunk)
    next_sector += n_dir_sectors

    n_pre_fat_sectors = next_sector  # data + directory sectors, before FAT/DIFAT

    # --- Figure out how many FAT / DIFAT sectors we need (fixed point) ----
    n_fat = 1
    while True:
        n_difat = (
            max(0, -(-(n_fat - DIFAT_ENTRIES_IN_HEADER) // DIFAT_ENTRIES_PER_SECTOR))
            if n_fat > DIFAT_ENTRIES_IN_HEADER
            else 0
        )
        total_sectors = n_pre_fat_sectors + n_fat + n_difat
        capacity = n_fat * FAT_ENTRIES_PER_SECTOR
        if capacity >= total_sectors:
            break
        n_fat += 1

    fat_start = next_sector
    difat_start = fat_start + n_fat

    # --- Build the FAT array ----------------------------------------------
    fat = [FREESECT] * (n_fat * FAT_ENTRIES_PER_SECTOR)

    for e in regular_entries:
        n = (e.size + SECTOR_SIZE - 1) // SECTOR_SIZE
        for i in range(n - 1):
            fat[e.start_sector + i] = e.start_sector + i + 1
        fat[e.start_sector + n - 1] = ENDOFCHAIN

    if ministream_blob:
        n = (root_entry.size + SECTOR_SIZE - 1) // SECTOR_SIZE
        for i in range(n - 1):
            fat[root_entry.start_sector + i] = root_entry.start_sector + i + 1
        fat[root_entry.start_sector + n - 1] = ENDOFCHAIN

    for i in range(n_minifat_sectors - 1):
        fat[minifat_start + i] = minifat_start + i + 1
    if n_minifat_sectors > 0:
        fat[minifat_start + n_minifat_sectors - 1] = ENDOFCHAIN

    for i in range(n_dir_sectors - 1):
        fat[dir_start + i] = dir_start + i + 1
    if n_dir_sectors > 0:
        fat[dir_start + n_dir_sectors - 1] = ENDOFCHAIN

    for i in range(n_fat):
        fat[fat_start + i] = FATSECT
    for i in range(n_difat):
        fat[difat_start + i] = DIFSECT

    fat_sector_payloads = []
    for s in range(n_fat):
        chunk = fat[s * FAT_ENTRIES_PER_SECTOR : (s + 1) * FAT_ENTRIES_PER_SECTOR]
        fat_sector_payloads.append(struct.pack(f"<{FAT_ENTRIES_PER_SECTOR}I", *chunk))

    # --- Build DIFAT (header slots + overflow sectors) ---------------------
    fat_sector_locations = list(range(fat_start, fat_start + n_fat))
    header_difat = fat_sector_locations[:DIFAT_ENTRIES_IN_HEADER]
    header_difat += [FREESECT] * (DIFAT_ENTRIES_IN_HEADER - len(header_difat))

    overflow = fat_sector_locations[DIFAT_ENTRIES_IN_HEADER:]
    difat_sector_payloads = []
    for s in range(n_difat):
        chunk = overflow[
            s * DIFAT_ENTRIES_PER_SECTOR : (s + 1) * DIFAT_ENTRIES_PER_SECTOR
        ]
        chunk += [FREESECT] * (DIFAT_ENTRIES_PER_SECTOR - len(chunk))
        next_ptr = (difat_start + s + 1) if s < n_difat - 1 else ENDOFCHAIN
        difat_sector_payloads.append(
            struct.pack(f"<{DIFAT_ENTRIES_PER_SECTOR}I", *chunk)
            + struct.pack("<I", next_ptr)
        )

    # --- Assemble header -----------------------------------------------
    header = struct.pack(
        "<8s16sHHHHH6sIIIIIIIII",
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
        b"\x00" * 16,  # CLSID
        0x003E,  # minor version
        0x0003,  # major version (512-byte sectors)
        0xFFFE,  # byte order
        9,  # sector shift -> 512
        6,  # mini sector shift -> 64 (unused, no minifat)
        b"\x00" * 6,  # reserved
        0,  # number of directory sectors (must be 0 for v3)
        n_fat,
        dir_start,
        0,  # transaction signature
        MINI_STREAM_CUTOFF_SIZE,
        (minifat_start if n_minifat_sectors else ENDOFCHAIN),
        n_minifat_sectors,
        (difat_start if n_difat else ENDOFCHAIN),
        n_difat,
    )
    header += struct.pack(f"<{DIFAT_ENTRIES_IN_HEADER}I", *header_difat)
    assert len(header) == SECTOR_SIZE, len(header)

    with open(path, "wb") as f:
        f.write(header)
        for i in range(n_data_sectors):
            f.write(sector_chains[i])
        for i in range(n_dir_sectors):
            f.write(sector_chains[n_data_sectors + i])
        f.writelines(fat_sector_payloads)
        f.writelines(difat_sector_payloads)
