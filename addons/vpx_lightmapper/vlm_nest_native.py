#    Native (C) island placement for vlm_nest.perform_nesting.
#
#    The C source sits next to this file. At first use it is loaded from a
#    prebuilt library if one is shipped (vlm_nest_native.dll / .so / .dylib),
#    otherwise compiled with the system C compiler into a per-user cache.
#    If neither works, place() returns None and the caller uses the Python loop.
#    Set the environment variable VLM_NATIVE_NEST=0 to force the Python loop.

import ctypes
import hashlib
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
from array import array

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, 'vlm_nest_native.c')
_lib = None
_tried = False


def _lib_ext():
    if sys.platform == 'win32': return '.dll'
    if sys.platform == 'darwin': return '.dylib'
    return '.so'


def _cache_dir():
    try:
        import bpy
        d = bpy.utils.user_resource('CACHE', path='vpx_lightmapper', create=True)
        if d: return d
    except Exception:
        pass
    d = os.path.join(tempfile.gettempdir(), 'vpx_lightmapper')
    os.makedirs(d, exist_ok=True)
    return d


def _compile(src, out):
    cc = os.environ.get('CC') or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if not cc: return False
    tmp = out + '.tmp' + str(os.getpid())
    try:
        r = subprocess.run([cc, '-O2', '-shared', '-fPIC', '-o', tmp, src],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if r.returncode != 0 or not os.path.exists(tmp): return False
        os.replace(tmp, out)
        return True
    except Exception:
        return False
    finally:
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except OSError: pass


def _setup(lib):
    P, I = ctypes.c_void_p, ctypes.c_int
    IP = ctypes.POINTER(ctypes.c_int)
    lib.vn_create.argtypes = [I, I]; lib.vn_create.restype = P
    lib.vn_free.argtypes = [P]; lib.vn_free.restype = None
    lib.vn_npages.argtypes = [P]; lib.vn_npages.restype = I
    lib.vn_page_counts.argtypes = [P, I, IP]; lib.vn_page_counts.restype = I
    lib.vn_page_spans.argtypes = [P, I, IP]; lib.vn_page_spans.restype = None
    lib.vn_place.argtypes = [P, I, IP, IP, IP, IP, I, IP]; lib.vn_place.restype = I
    return lib


def _load():
    global _lib, _tried
    if _tried: return _lib
    _tried = True
    if os.environ.get('VLM_NATIVE_NEST', '1') == '0': return None
    # 1. Prebuilt library shipped with the add-on (the only option on most Windows setups)
    prebuilt = os.path.join(_HERE, 'vlm_nest_native' + _lib_ext())
    candidates = [prebuilt] if os.path.exists(prebuilt) else []
    # 2. Compiled from source into the cache, keyed on the source hash
    if os.path.exists(_SRC):
        with open(_SRC, 'rb') as f:
            digest = hashlib.sha1(f.read()).hexdigest()[:12]
        cached = os.path.join(_cache_dir(), f'vlm_nest_native_{digest}{_lib_ext()}')
        if os.path.exists(cached) or _compile(_SRC, cached):
            candidates.append(cached)
    for path in candidates:
        try:
            _lib = _setup(ctypes.CDLL(path))
            return _lib
        except (OSError, AttributeError):
            continue
    return None


def _ptr(a):
    return ctypes.cast(a.buffer_info()[0], ctypes.POINTER(ctypes.c_int))


def place(islands, tex_w, tex_h, only_one_page, logger=None):
    """Run the placement loop of perform_nesting natively.

    islands must already be sorted the way perform_nesting sorts them.
    Sets island['place'] on each placed island, exactly as the Python loop does.
    Returns (targets, failed) where targets are the Python span lists the rest
    of perform_nesting expects and failed is True on a single-page failure,
    or None if the native code is unavailable (caller runs the Python loop).
    """
    lib = _load()
    if lib is None: return None

    if any(island['masks'] and len(island['masks']) != 4 for island in islands): return None

    # Same filtering and logging as the Python loop
    work = []
    for index, island in enumerate(islands, start=1):
        island_masks = island['masks']
        if not island_masks: continue
        island_w = len(island_masks[0])
        island_h = len(island_masks[1])
        if island_w > tex_w or island_h > tex_h:
            if logger: logger.info(f'. Island #{index:>3}/{len(islands)} size is {island_w}x{island_h} and cannot be placed in a {tex_w}x{tex_h} texture, skipping island')
            continue
        work.append((index, island))
    if not work: return [], False

    # Flatten masks: rot_w / rot_col_off per (island, rotation), col_span_off per column, spans as triples
    rot_w = array('i'); rot_col_off = array('i'); col_span_off = array('i', [0]); spans = array('i')
    n_cols = n_spans = 0
    for _, island in work:
        for mask in island['masks']:
            rot_w.append(len(mask))
            rot_col_off.append(n_cols)
            n_cols += len(mask)
            for col in mask:
                n_spans += len(col)
                col_span_off.append(n_spans)
                spans.extend(itertools.chain.from_iterable(col))
    out = array('i', bytes(4 * 4 * len(work)))

    ctx = lib.vn_create(tex_w, tex_h)
    if not ctx: return None
    try:
        r = lib.vn_place(ctx, len(work), _ptr(rot_w), _ptr(rot_col_off), _ptr(col_span_off), _ptr(spans),
                         1 if only_one_page else 0, _ptr(out))
        if r <= -2:  # error: let the Python loop run (and fail) the usual way
            return None
        n_done = len(work) if r == -1 else r + 1
        for k in range(n_done):
            work[k][1]['place'] = tuple(out[4 * k: 4 * k + 4])
        if r >= 0:
            index, island = work[r]
            if logger: logger.info(f'. Island #{index:>3}/{len(islands)} could not be placed (single page mode) pixcount:{island["pixcount"]:>7}px  from {island["source"][0].name}')
            return [], True

        # Rebuild the Python free-span lists
        targets = []
        counts = array('i', bytes(4 * tex_w))
        for p in range(lib.vn_npages(ctx)):
            total = lib.vn_page_counts(ctx, p, _ptr(counts))
            flat = array('i', bytes(4 * 3 * total))
            if total: lib.vn_page_spans(ctx, p, _ptr(flat))
            triples = list(zip(flat[0::3], flat[1::3], flat[2::3]))
            target, pos = [], 0
            for c in counts:
                target.append(triples[pos:pos + c])
                pos += c
            targets.append(target)
        return targets, False
    finally:
        lib.vn_free(ctx)
