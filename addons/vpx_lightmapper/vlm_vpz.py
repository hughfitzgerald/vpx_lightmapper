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

"""Visual Pinball 10.9 table packs: a folder, or a .vpz file which is the same zipped.

See 'docs/VPZ File Format.md' in the Visual Pinball sources. A pack holds the same
fields as a .vpx file, as JSON properties instead of BIFF records, so the importer and
the exporter are kept unaware of it:

. ``open_table`` returns either an ``olefile.OleFileIO``, or a ``PackSource`` which has
  the same interface and serves the content of the pack as BIFF streams.
. ``create_writer`` returns either a compound file writer, or a ``PackWriter`` which has
  the same interface and turns the BIFF streams back to a pack. It compares them to the
  ones served by the source: what the exporter did not touch is copied verbatim, only the
  modified properties of modified parts are updated. Therefore, everything this add-on
  does not know about is preserved.

New files are written like Visual Pinball does (same properties, order and number
formatting), so that saving the table from Visual Pinball does not alter them.

This module does not use bpy, to be testable outside of Blender.
"""

import filecmp
import functools
import io
import json
import math
import os
import shutil
import struct
import time
import unicodedata
import zipfile
import zlib

import numpy as np

from . import biff_io
from . import vlm_cfb
from .vlm_vpz_fields import FIELDS, FORMAT_VERSION

# Item types, by index (ItemTypeEnum of Visual Pinball)
ITEM_TYPES = ('surface', 'flipper', 'timer', 'plunger', 'textbox', 'bumper', 'trigger', 'light', 'kicker', 'decal',
              'gate', 'spinner', 'ramp', 'table', 'lightcenter', 'dragpoint', 'collection', 'dispreel', 'lightseq',
              'primitive', 'flasher', 'rubber', 'hittarget', 'ball', 'partgroup')
FORMAT_FOLDERS = ('parts', 'collections', 'materials', 'renderprobes', 'images', 'sounds', 'fonts', 'meshes')
BIFF_VERSION = 1090 # Version of the BIFF streams, as Visual Pinball considers it when loading a pack
VPU_PER_METER = 50.0 / (0.0254 * 1.0625)


class PackError(Exception):
    """The pack can not be read or written, with a message meant for the user"""


###########################################################################################
# Paths

def table_path(path):
    """Path of the table for a path picked by the user: file browsers do not allow to pick a
    folder when looking for files, so any of the main files of a pack stands for the pack"""
    if not path:
        return path
    if os.path.basename(path).lower() in ('manifest.json', 'table.json') and os.path.isfile(path):
        path = os.path.dirname(path)
    if os.path.isdir(path):
        path = os.path.normpath(path)
    return path


def is_pack(path):
    return os.path.isdir(path) or path.lower().endswith('.vpz')


def table_exists(path):
    """True for a .vpx or .vpz file, or a folder holding a pack"""
    return os.path.isfile(path) or os.path.isfile(os.path.join(path, 'manifest.json'))


def output_name(input_path):
    """Name of the file or folder written when exporting the given table: same format as the table"""
    name = os.path.basename(os.path.normpath(input_path))
    stem, ext = os.path.splitext(name)
    if os.path.isdir(input_path):
        # The name of a folder may include dots
        return f'{stem} - VLM{ext}' if ext.lower() == '.vpz' else f'{name} - VLM'
    return f'{stem} - VLM.vpz' if ext.lower() == '.vpz' else f'{stem} - VLM.vpx'


def open_table(path, assets=True):
    """Open a table for reading, whatever its format. 'assets' may be disabled to avoid loading
    the meshes and the images when only their names are needed"""
    if is_pack(path):
        return PackSource(path, assets)
    import olefile
    return olefile.OleFileIO(path)


def create_writer(path, source):
    """Create a writer for a table derived from the given one, using the same format"""
    if isinstance(source, PackSource):
        return PackWriter(path, source)
    return vlm_cfb.create_writer(path)


###########################################################################################
# JSON, formatted like nlohmann::json::dump, which is what Visual Pinball uses

def _multiply(a, b):
    # Upper 64 bits of the product, rounded
    return (a[0] * b[0] + (1 << 63)) >> 64, a[1] + b[1] + 64


@functools.lru_cache(maxsize=None)
def _cached_power(index):
    # 10^k as f * 2^e, with f using the full 64 bits
    k = -300 + index * 8
    num, den = (10 ** k, 1) if k >= 0 else (1, 10 ** -k)
    e = num.bit_length() - den.bit_length() - 64
    while True:
        n, d = (num << -e, den) if e < 0 else (num, den << e)
        f = (2 * n + d) // (2 * d)
        if f >= 1 << 64:
            e += 1
        elif f < 1 << 63:
            e -= 1
        else:
            return f, e, k


@functools.lru_cache(maxsize=65536)
def _shortest_digits(value):
    """Digits and exponent of a positive number, from the Grisu2 implementation of nlohmann::json.

    Like Python's repr, the result always reads back as the same number, but in a few cases
    Grisu2 ends with a different last digit, hence this port."""
    bits = struct.unpack('<Q', struct.pack('<d', value))[0]
    exponent, fraction = bits >> 52, bits & ((1 << 52) - 1)
    f, e = (fraction, -1074) if exponent == 0 else (fraction | (1 << 52), exponent - 1075)
    plus = 2 * f + 1, e - 1
    minus = (4 * f - 1, e - 2) if fraction == 0 and exponent > 1 else (2 * f - 1, e - 1)
    shift = 64 - plus[0].bit_length()
    plus = plus[0] << shift, plus[1] - shift
    minus = minus[0] << (minus[1] - plus[1]), plus[1]
    shift = 64 - f.bit_length()
    w = f << shift, e - shift

    k = -60 - plus[1] - 1
    k = int(k * 78913 / (1 << 18)) + (1 if k > 0 else 0)
    cached = _cached_power((300 + k + 7) // 8)
    w, minus, plus = _multiply(w, cached), _multiply(minus, cached), _multiply(plus, cached)
    minus_f, plus_f, exp = minus[0] + 1, plus[0] - 1, -plus[1]
    delta, dist = plus_f - minus_f, plus_f - w[0]

    def rounded(digits, rest, ten):
        while rest < dist and delta - rest >= ten and (rest + ten < dist or dist - rest > rest + ten - dist):
            digits -= 1
            rest += ten
        return str(digits)

    decimal_exponent = -cached[2]
    integral, fractional = plus_f >> exp, plus_f & ((1 << exp) - 1)
    digits = 0
    for n in range(len(str(integral)) - 1, -1, -1):
        d, integral = divmod(integral, 10 ** n)
        digits = digits * 10 + d
        rest = (integral << exp) + fractional
        if rest <= delta:
            return rounded(digits, rest, 10 ** n << exp), decimal_exponent + n
    while True:
        fractional *= 10
        digits = digits * 10 + (fractional >> exp)
        fractional &= (1 << exp) - 1
        decimal_exponent -= 1
        delta *= 10
        dist *= 10
        if fractional <= delta:
            return rounded(digits, fractional, 1 << exp), decimal_exponent


def format_float(value):
    if not math.isfinite(value):
        return 'null'
    sign = '-' if math.copysign(1.0, value) < 0 else ''
    if value == 0:
        return f'{sign}0.0'
    digits, exponent = _shortest_digits(abs(value))
    k = len(digits)
    n = k + exponent
    if k <= n <= 15:
        text = digits + '0' * (n - k) + '.0'
    elif 0 < n <= 15:
        text = f'{digits[:n]}.{digits[n:]}'
    elif -4 < n <= 0:
        text = '0.' + '0' * -n + digits
    else:
        mantissa = digits if k == 1 else f'{digits[0]}.{digits[1:]}'
        text = f'{mantissa}e{"-" if n < 1 else "+"}{abs(n - 1):02d}'
    return sign + text


def dump_json(value, indent=2, level=0):
    """Indented for the documents of a pack, or compact when indent is None (glTF header)"""
    if isinstance(value, (dict, list)):
        opening, closing = '{}' if isinstance(value, dict) else '[]'
        if not value:
            return opening + closing
        if isinstance(value, dict):
            colon = ':' if indent is None else ': '
            items = [f'{json.dumps(k, ensure_ascii=False)}{colon}{dump_json(v, indent, level + 1)}' for k, v in value.items()]
        else:
            items = [dump_json(v, indent, level + 1) for v in value]
        if indent is None:
            return opening + ','.join(items) + closing
        pad = '\n' + ' ' * (indent * (level + 1))
        return opening + pad + (',' + pad).join(items) + '\n' + ' ' * (indent * level) + closing
    if isinstance(value, float):
        return format_float(value)
    return json.dumps(value, ensure_ascii=False)


def _float32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


###########################################################################################
# Meshes: glTF binary files (meters, Y up, right handed) <-> Visual Pinball vertices

_COMPONENTS = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def read_glb(data):
    """Return the vertices (n x 8 floats: position, normal, uv) and the indices of a mesh.

    Like Visual Pinball, only consider the first triangle list, without its node transform"""
    if len(data) < 20 or data[:4] != b'glTF':
        raise PackError('not a binary glTF file')
    gltf, buffer, pos = None, b'', 12
    while pos + 8 <= len(data):
        size, chunk = struct.unpack_from('<I4s', data, pos)
        if chunk == b'JSON':
            gltf = json.loads(data[pos + 8:pos + 8 + size])
        elif chunk == b'BIN\0' and not buffer:
            buffer = data[pos + 8:pos + 8 + size]
        pos += 8 + size
    primitive = next((p for m in (gltf or {}).get('meshes', []) for p in m['primitives'] if p.get('mode', 4) == 4), None)
    if primitive is None:
        raise PackError('no triangle list in the glTF file')

    def accessor(index):
        acc = gltf['accessors'][index]
        view = gltf['bufferViews'][acc['bufferView']]
        dtype, width = np.dtype(_COMPONENTS[acc['componentType']]), _WIDTHS[acc['type']]
        return np.ndarray((acc['count'], width), dtype, buffer, view.get('byteOffset', 0) + acc.get('byteOffset', 0),
                          (view.get('byteStride') or dtype.itemsize * width, dtype.itemsize))

    attributes = primitive['attributes']
    if 'POSITION' not in attributes or 'indices' not in primitive:
        raise PackError('glTF mesh without positions or indices')
    positions = accessor(attributes['POSITION'])
    vertices = np.zeros((len(positions), 8), '<f4')
    vertices[:, :3] = (positions[:, (0, 2, 1)].astype('f8') * VPU_PER_METER).astype('<f4')
    if 'NORMAL' in attributes:
        vertices[:, 3:6] = accessor(attributes['NORMAL'])[:, (0, 2, 1)]
    else:
        vertices[:, 5] = 1.0
    if 'TEXCOORD_0' in attributes:
        uvs = accessor(attributes['TEXCOORD_0'])
        vertices[:, 6] = uvs[:, 0]
        vertices[:, 7] = np.float32(1.0) - uvs[:, 1]
    indices = accessor(primitive['indices']).reshape(-1, 3)[:, (0, 2, 1)]
    return vertices, indices.astype('<u4').reshape(-1)


def write_glb(vertices, indices):
    """Reverse of read_glb, giving the very same file as Visual Pinball"""
    positions = (vertices[:, (0, 2, 1)].astype('f8') / VPU_PER_METER).astype('<f4')
    normals = vertices[:, (3, 5, 4)].astype('<f4')
    uvs = vertices[:, 6:8].astype('<f4')
    uvs[:, 1] = np.float32(1.0) - uvs[:, 1]
    small = len(vertices) <= 65535
    indices = indices.reshape(-1, 3)[:, (0, 2, 1)].astype('<u2' if small else '<u4')
    views, accessors, buffer = [], [], bytearray()
    for data, component, width in ((positions, 5126, 'VEC3'), (normals, 5126, 'VEC3'), (uvs, 5126, 'VEC2'),
                                   (indices, 5123 if small else 5125, 'SCALAR')):
        view = {'buffer': 0, 'byteLength': data.nbytes}
        if buffer:
            view['byteOffset'] = len(buffer)
        accessor = {'bufferView': len(views), 'componentType': component, 'count': data.size if width == 'SCALAR' else len(data)}
        if data is positions:
            # Using the first of equal values, which matters for 0.0 and -0.0
            accessor['max'] = [float(axis[axis.argmax()]) for axis in data.T]
            accessor['min'] = [float(axis[axis.argmin()]) for axis in data.T]
        accessor['type'] = width
        views.append(view)
        accessors.append(accessor)
        buffer += data.tobytes()
    primitive = {'attributes': {'NORMAL': 1, 'POSITION': 0, 'TEXCOORD_0': 2}, 'indices': 3, 'mode': 4}
    header = dump_json({
        'accessors': accessors,
        'asset': {'generator': 'Visual Pinball', 'version': '2.0'},
        'bufferViews': views,
        'buffers': [{'byteLength': len(buffer)}],
        'meshes': [{'name': 'mesh', 'primitives': [primitive]}],
        'nodes': [{'mesh': 0}],
        'scene': 0,
        'scenes': [{'nodes': [0]}]}, indent=None).encode('utf-8')
    header += b' ' * (-len(header) % 4)
    buffer += b'\0' * (-len(buffer) % 4)
    return b''.join((struct.pack('<4sII', b'glTF', 2, 28 + len(header) + len(buffer)),
                     struct.pack('<I4s', len(header), b'JSON'), header,
                     struct.pack('<I4s', len(buffer), b'BIN\0'), buffer))


###########################################################################################
# BIFF records <-> JSON properties

def _get_property(doc, name):
    # Dotted names are used for grouped properties, like 'desktop_view.fov'
    for key in name.split('.'):
        if not isinstance(doc, dict) or key not in doc:
            return None
        doc = doc[key]
    return doc


def _write_field(writer, tag, kind, value):
    tag = tag.encode('ascii')
    if kind == 'Bool':
        writer.write_tagged_u32(tag, 1 if value else 0) # Like Visual Pinball
    elif kind in ('Int', 'UInt'):
        writer.write_tagged_u32(tag, int(value) & 0xFFFFFFFF)
    elif kind == 'Float':
        writer.write_tagged_float(tag, value)
    elif kind == 'String':
        data = str(value).encode('utf-8')
        writer.write_tagged_data(tag, struct.pack('<I', len(data)) + data)
    elif kind == 'WideString':
        writer.write_tagged_wide_string(tag, str(value))
    elif kind in ('Vector2', 'Vector3', 'Vector4'):
        size = int(kind[-1])
        writer.write_tagged_data(tag, struct.pack(f'<{size}f', *(value.get(axis, 0.0) for axis in 'xyzw'[:size])))
    # Other kinds (font, raw data, sub objects) are not used by this add-on, and copied verbatim when exporting


def _decode_field(kind, data):
    if kind == 'Bool':
        return any(data[:4])
    if kind == 'Int':
        return struct.unpack_from('<i', data)[0]
    if kind == 'UInt':
        return struct.unpack_from('<I', data)[0]
    if kind == 'Float':
        return struct.unpack_from('<f', data)[0]
    if kind == 'String':
        try:
            return bytes(data[4:]).decode('utf-8')
        except UnicodeDecodeError:
            return bytes(data[4:]).decode('latin_1')
    if kind == 'WideString':
        return bytes(data[4:]).decode('utf-16-le')
    if kind in ('Vector2', 'Vector3', 'Vector4'):
        return dict(zip('xyzw', struct.unpack_from(f'<{kind[-1]}f', data)))
    raise PackError(f'unsupported field type {kind}')


def _write_fields(writer, kind, doc, skipped=()):
    for tag, name, field_kind in FIELDS[kind]:
        if field_kind != 'DragPoints' and tag not in skipped:
            value = _get_property(doc, name)
            if value is not None:
                _write_field(writer, tag, field_kind, value)


def _read_records(data, start=0):
    """Records of an item, up to its drag points which are always the last ones"""
    records = {}
    br = biff_io.BIFF_reader(data)
    br.pos = start
    while not br.is_eof():
        br.next()
        if br.tag in ('ENDB', 'DPNT'):
            break
        records[br.tag] = br.get(br.bytes_in_record_remaining)
    return records


def _quantize(value, bits):
    n = 1 << bits
    return min(int(min(max(value, 0.0), 1.0) * n), n - 1)


def _legacy_material(doc, name):
    """The material as saved by Visual Pinball for versions older than 10.8, which is what the importer uses"""
    name = name.encode('utf-8')[:31].ljust(32, b'\0')
    edge_alpha = _quantize(doc.get('edge_alpha', 1.0), 7) << 1
    shading = struct.pack(
        '<32sIIIfB3xfB3xfB3xfB3x', name,
        doc.get('base_color', 0xB469FF) & 0xFFFFFFFF, doc.get('glossy_color', 0) & 0xFFFFFFFF, doc.get('clearcoat_color', 0) & 0xFFFFFFFF,
        doc.get('wrap_lighting', 0.0), 1 if doc.get('type', 0) == 1 else 0, doc.get('roughness', 0.0),
        255 - _quantize(doc.get('glossy_image_lerp', 1.0), 8), doc.get('edge', 1.0),
        _quantize(min(max(doc.get('thickness', 0.05), 0.05), 1.0), 8), doc.get('opacity', 1.0),
        edge_alpha | (1 if doc.get('is_opacity_active', False) else 0))
    physics = struct.pack('<32s4f', name, doc.get('elasticity', 0.0), doc.get('elasticity_falloff', 0.0),
                          doc.get('friction', 0.0), doc.get('scatter_angle', 0.0))
    return shading, physics


###########################################################################################
# Reading

def _key(path):
    # Files may have been moved between file systems which differ on case and unicode normalization
    return unicodedata.normalize('NFC', path).casefold()


def sanitize_file_name(name):
    """File name of an item (same rules as Visual Pinball)"""
    name = ''.join('_' if c < ' ' or c in '/\\:*?"<>|' else c for c in name).rstrip('. ')
    return name or '_'


def _stem(path):
    return os.path.splitext(path.rsplit('/', 1)[-1])[0]


def _is_hidden(path):
    return any(part.startswith('.') for part in path.split('/'))


class PackFiles:
    """The files of a pack, in a folder or in a zip. Paths are relative and use '/' separators"""

    def __init__(self, path):
        self.path = path
        self.zip = None
        if os.path.isdir(path):
            self.names = {}
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
                for file in sorted(files):
                    full_path = os.path.join(root, file)
                    name = os.path.relpath(full_path, path).replace(os.sep, '/')
                    self.names[name] = full_path
        else:
            try:
                self.zip = zipfile.ZipFile(path)
            except (OSError, zipfile.BadZipFile) as e:
                raise PackError(f'{path} is not a valid table pack: {e}')
            self.names = {i.filename.replace('\\', '/'): i for i in self.zip.infolist() if not i.is_dir()}
        self.names = {name: self.names[name] for name in sorted(self.names) if not _is_hidden(name)}
        self._by_key = {_key(name): name for name in self.names}

    def close(self):
        if self.zip:
            self.zip.close()

    def find(self, name):
        """The actual name of a file, or None"""
        return name if name in self.names else self._by_key.get(_key(name))

    def list(self, folder, ext=None):
        prefix = f'{folder}/'
        return [n for n in self.names if n.startswith(prefix) and (ext is None or n.endswith(ext))]

    def read(self, name):
        if self.zip:
            return self.zip.read(self.names[name])
        with open(self.names[name], 'rb') as f:
            return f.read()

    def read_json(self, name):
        try:
            doc = json.loads(self.read(name).decode('utf-8-sig'))
        except ValueError as e:
            raise PackError(f'invalid file {name} in {self.path}: {e}')
        if not isinstance(doc, dict):
            raise PackError(f'invalid file {name} in {self.path}: not a JSON object')
        return doc


class PackItem:
    """A named item of a pack (part, material or image)"""

    def __init__(self, file, name, entry, doc, data_file=None):
        self.file = file # JSON file, None for an image without properties
        self.name = name
        self.entry = entry # Name in the lists of table.json
        self.doc = doc
        self.data_file = data_file # Mesh or image


class PackStream:
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data


class PackSource:
    """Serves a pack through the part of the olefile.OleFileIO interface used by this add-on"""

    def __init__(self, path, assets=True):
        self.path = path
        self.assets = assets
        self.files = PackFiles(path)
        try:
            self._load()
        except Exception:
            self.files.close()
            raise

    def _load(self):
        files = self.files
        if not files.find('manifest.json'):
            raise PackError(f'{self.path} is not a table pack (missing manifest.json)')
        manifest = files.read_json(files.find('manifest.json'))
        if manifest.get('file_format') != 'vpinball-pack':
            raise PackError(f'{self.path} is not a table pack (unsupported format {manifest.get("file_format")})')
        if manifest.get('file_version', 0) > FORMAT_VERSION:
            raise PackError(f'{self.path} uses version {manifest.get("file_version")} of the pack format, '
                            f'this add-on only supports version {FORMAT_VERSION}')
        if not files.find('table.json'):
            raise PackError(f'{self.path} is a partial pack: it has no table definition (table.json)')
        self.table = files.read_json(files.find('table.json'))
        self.materials = self._load_list('materials')
        self.parts = self._load_list('parts')
        for part in self.parts:
            if part.doc.get('$type') not in ITEM_TYPES:
                raise PackError(f'unsupported part type "{part.doc.get("$type")}" in {part.file}')
            if part.doc['$type'] == 'primitive' and part.doc.get('use_mesh'):
                part.data_file = files.find(part.doc.get('mesh') or f'meshes/{sanitize_file_name(part.name)}.glb')
                if part.data_file is None:
                    print(f'. Missing mesh file for {part.name}')
        self.images = self._load_images()
        # Script, usually as a separate file
        self.script_file = files.find(self.table.get('vbs_script') or 'script.vbs')
        self.script = files.read(self.script_file) if self.script_file else str(self.table.get('vbs_script', '')).encode('utf-8')
        self._streams = {}

    def _load_list(self, folder):
        # Same rules as Visual Pinball: listed items, followed by the ones which are only found as files
        items, done = [], set()
        for entry in self.table.get(folder, []):
            file = self.files.find(f'{folder}/{sanitize_file_name(entry)}.json')
            if file is None:
                print(f'. Missing file for "{entry}" in {folder}')
            elif file not in done:
                done.add(file)
                items.append((file, entry))
        items.extend((file, _stem(file)) for file in self.files.list(folder, '.json') if file not in done)
        docs = [(file, entry, self.files.read_json(file)) for file, entry in items]
        return [PackItem(file, doc.get('name', entry), entry, doc) for file, entry, doc in docs]

    def _load_images(self):
        names = self.files.list('images')
        data_files = {}
        for name in names:
            if not name.endswith('.json'):
                data_files.setdefault(_key(os.path.splitext(name)[0]), name)
        images, done = [], set()
        for name in names:
            if name.endswith('.json'):
                data_file = data_files.get(_key(os.path.splitext(name)[0]))
                if data_file is None:
                    print(f'. Missing image file for {name}')
                    continue
                done.add(data_file)
                doc = self.files.read_json(name)
                images.append(PackItem(name, doc.get('name', _stem(name)), None, doc, data_file))
        images.extend(PackItem(None, _stem(n), None, {}, n) for n in names if not n.endswith('.json') and n not in done)
        return images

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.files.close()

    def _items(self, path):
        for prefix, items in (('GameStg/GameItem', self.parts), ('GameStg/Image', self.images)):
            if path.startswith(prefix) and path[len(prefix):].isdigit():
                return items, int(path[len(prefix):])
        return None, 0

    def exists(self, path):
        items, index = self._items(path)
        # What is not served here is just copied by the writer
        return index < len(items) if items is not None else path in ('GameStg/Version', 'GameStg/GameData')

    def openstream(self, path):
        items, index = self._items(path)
        if items is self.parts:
            return PackStream(self.part_stream(items[index], self.assets))
        if items is self.images:
            return PackStream(self.image_stream(items[index], self.assets))
        if path == 'GameStg/Version':
            return PackStream(struct.pack('<I', BIFF_VERSION))
        if path == 'GameStg/GameData':
            return PackStream(self.table_stream())
        raise OSError(f'{path} not found in {self.path}')

    def part_stream(self, part, with_mesh=False):
        doc, kind = part.doc, part.doc['$type']
        writer = biff_io.BIFF_writer()
        writer.write_u32(ITEM_TYPES.index(kind))
        writer.write_tagged_wide_string(b'NAME', part.name)
        # Before 10.9, groups were layers: this add-on uses the layer names
        layer = doc.get('part_group', doc.get('named_layer'))
        if layer is not None:
            _write_field(writer, 'LANR', 'String', layer)
        _write_fields(writer, kind, doc, ('NAME', 'LANR', 'GRUP'))
        if with_mesh and part.data_file:
            try:
                vertices, indices = read_glb(self.files.read(part.data_file))
            except (PackError, ValueError, KeyError, IndexError, TypeError) as e:
                raise PackError(f'failed to load {part.data_file}: {e}')
            writer.write_tagged_u32(b'M3VN', len(vertices))
            writer.write_tagged_data(b'M3DX', vertices.tobytes())
            writer.write_tagged_u32(b'M3FN', len(indices))
            writer.write_tagged_data(b'M3DI', indices.astype('<u2' if len(vertices) <= 65535 else '<u4').tobytes())
        for point in doc.get('dragpoints') or []: # Must be last, see _read_records
            writer.write_tagged_empty(b'DPNT')
            point_writer = biff_io.BIFF_writer()
            _write_fields(point_writer, 'dragpoint', point)
            point_writer.close()
            writer.write_data(point_writer.get_data())
        writer.close()
        return writer.get_data()

    def image_stream(self, image, with_data=False):
        name, path = image.name, image.doc.get('import_path', image.data_file)
        writer = biff_io.BIFF_writer()
        _write_field(writer, 'NAME', 'String', name)
        _write_field(writer, 'PATH', 'String', path)
        if with_data:
            data = self.files.read(image.data_file)
            width, height = image.doc.get('width'), image.doc.get('height')
            if not width or not height:
                width, height = _image_size(data)
            writer.write_tagged_u32(b'WDTH', width)
            writer.write_tagged_u32(b'HGHT', height)
            sub_writer = biff_io.BIFF_writer()
            _write_field(sub_writer, 'NAME', 'String', name)
            _write_field(sub_writer, 'PATH', 'String', path)
            sub_writer.write_tagged_u32(b'SIZE', len(data))
            sub_writer.write_tagged_data(b'DATA', data)
            sub_writer.close()
            writer.write_tagged_empty(b'JPEG')
            writer.write_data(sub_writer.get_data())
        writer.close()
        return writer.get_data()

    def table_stream(self):
        writer = biff_io.BIFF_writer()
        _write_fields(writer, 'table', self.table)
        writer.write_tagged_u32(b'SEDT', len(self.parts))
        writer.write_tagged_u32(b'SIMG', len(self.images))
        legacy = [_legacy_material(m.doc, m.name) for m in self.materials]
        writer.write_tagged_u32(b'MASI', len(legacy))
        writer.write_tagged_data(b'MATE', b''.join(shading for shading, _ in legacy))
        writer.write_tagged_data(b'PHMA', b''.join(physics for _, physics in legacy))
        for material in self.materials:
            record = biff_io.BIFF_writer()
            _write_field(record, 'NAME', 'String', material.name)
            _write_fields(record, 'material', material.doc, ('NAME',))
            record.close()
            writer.write_tagged_data(b'MATR', record.get_data())
        # The script is stored as data following the record, and not part of it
        writer.write_tagged_empty(b'CODE')
        writer.write_data(struct.pack('<I', len(self.script)) + self.script)
        writer.close()
        return writer.get_data()


def _is_opaque(data, ext):
    # Same rule as Visual Pinball, which ignores the alpha channel of floating point images
    if ext in ('.exr', '.hdr'):
        return True
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as image:
            return not image.has_transparency_data or image.convert('RGBA').getextrema()[3][0] == 255
    except (OSError, Image.DecompressionBombError):
        return None


def _image_size(data):
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.size
    except OSError:
        return 1, 1


###########################################################################################
# Writing

class _Names:
    """Attribute unique file names, considering case insensitive file systems (same rules as Visual Pinball)"""

    def __init__(self, used):
        self.used = {_key(name) for name in used}

    def unique(self, folder, name, exts):
        base = stem = sanitize_file_name(name)
        index = 2
        while any(_key(f'{folder}/{stem}{ext}') in self.used for ext in exts):
            stem = f'{base}_{index}'
            index += 1
        self.used.update(_key(f'{folder}/{stem}{ext}') for ext in exts)
        return stem


class _PackStorage:
    def __init__(self, streams, name):
        self.streams = streams
        self.name = name

    def create_stream(self, name):
        return _PackOutputStream(self.streams, f'{self.name}/{name}')


class _PackOutputStream:
    def __init__(self, streams, path):
        self.streams = streams
        self.path = path
        self.streams[path] = b''

    def write(self, data):
        self.streams[self.path] += bytes(data)


class PackWriter:
    """Turns the BIFF streams of an exported table to a pack, based on the pack they originate from.

    Nothing is written before commit, which first builds the whole content of the pack."""

    def __init__(self, path, source):
        check_output(path, source.path)
        self.path = path
        self.source = source
        self.streams = {}

    def create_storage(self, name):
        return _PackStorage(self.streams, name)

    def close(self):
        self.streams = {}

    def commit(self):
        source = self.source
        # Everything is copied (either as a source file name or as new data), except the files owned by the
        # items, which are handled below, and the ones that Visual Pinball would not write back
        owned = [f for i in source.parts + source.images + source.materials for f in (i.file, i.data_file) if f]
        self.output = {name: name for name in source.files.names}
        for name in owned:
            self.output.pop(name, None)
        self.names = _Names(self.output)
        self.table = dict(source.table)
        self._write_materials()
        self._write_parts()
        self._write_images()
        self._write_script()
        now = time.strftime('%a %b ') + time.strftime('%d').lstrip('0').rjust(2) + time.strftime(' %H:%M:%S %Y') # asctime
        self.table['date_saved'] = now
        self.output[source.files.find('table.json')] = dump_json(self.table).encode('utf-8')
        manifest = source.files.read_json(source.files.find('manifest.json'))
        manifest['save_date'] = now
        self.output[source.files.find('manifest.json')] = dump_json(manifest).encode('utf-8')
        if source.files.zip or not os.path.isdir(source.path):
            self._save_zip()
        else:
            self._save_folder()

    def _keep(self, item):
        for name in (item.file, item.data_file):
            if name:
                self.output[name] = name
                self.names.used.add(_key(name))

    def _streams(self, prefix):
        index = 0
        while f'GameStg/{prefix}{index}' in self.streams:
            yield self.streams[f'GameStg/{prefix}{index}']
            index += 1

    def _write_materials(self):
        known = {m.name for m in self.source.materials}
        entries = [m.entry for m in self.source.materials]
        for material in self.source.materials:
            self._keep(material)
        br = biff_io.BIFF_reader(self.streams['GameStg/GameData'])
        while not br.is_eof():
            br.next()
            if br.tag != 'MATR':
                if br.tag == 'CODE':
                    br.skip(br.get_u32())
                    br.bytes_in_record_remaining = 0
                else:
                    br.skip_tag()
                continue
            records = _read_records(br.get(br.bytes_in_record_remaining))
            name = _decode_field('String', records['NAME'])
            if name not in known:
                doc = self._new_doc('material', records)
                stem = self.names.unique('materials', name, ('.json',))
                self._add_doc(f'materials/{stem}.json', doc, name)
                entries.append(stem)
        self.table['materials'] = entries

    def _new_doc(self, kind, records):
        doc = {'$type': kind}
        for tag, name, field_kind in FIELDS[kind]:
            if tag != 'NAME' and tag in records:
                doc[name] = _decode_field(field_kind, records[tag])
        return doc

    def _add_doc(self, file, doc, name):
        # The name is only stored if it can not be deduced from the file name
        if _stem(file) != name:
            doc['name'] = name
        self.output[file] = dump_json(doc).encode('utf-8')

    def _write_parts(self):
        source = self.source
        by_name = {part.name: part for part in source.parts}
        kept, added = [], []
        for data in self._streams('GameItem'):
            kind = ITEM_TYPES[struct.unpack_from('<I', data)[0]]
            records = _read_records(data, 4)
            name = _decode_field('WideString', records['NAME'])
            part = by_name.get(name)
            original = source.part_stream(part, source.assets) if part and part.doc['$type'] == kind else None
            original_records = _read_records(original, 4) if original else {}
            # The exporter only changes the value of existing fields: with other fields, this is not the original part but a new
            # one replacing it (when exporting again to an already baked table)
            if records.keys() != original_records.keys():
                added.append((kind, name, records))
                continue
            kept.append(part)
            self._keep(part)
            if data != original:
                self._update_part(part, kind, original_records, records)

        # Before 10.9, groups were layers, created on the fly. Now they are parts
        groups = [part for part in kept if part.doc['$type'] == 'partgroup']
        group_names = {_key(group.name) for group in groups}
        root_groups = [group.name for group in groups if not group.doc.get('part_group')]
        new_groups = []
        for kind, name, records in added:
            if 'LANR' in records:
                group = ''.join(c if c.isascii() and c.isalnum() else '_' for c in _decode_field('String', records['LANR']))
                records['LANR'] = group
                if _key(group) not in group_names:
                    group_names.add(_key(group))
                    root_groups.append(group)
                    new_groups.append(self._add_part({
                        '$type': 'partgroup', 'center': {'x': 0.0, 'y': 0.0}, 'timer_enabled': False, 'timer_interval': 100,
                        'ui_locked': False, 'ui_visible': True, 'player_mode_visibility_mask': 0xFFFF, 'space_reference': 0}, group))
        new_parts = []
        for kind, name, records in added:
            group = records.pop('LANR', None)
            if group is not None:
                layer = root_groups.index(group) if group in root_groups else len(root_groups)
                records['LAYR'] = struct.pack('<I', min(layer, 11))
                records['LANR'] = records['GRUP'] = struct.pack('<I', len(group)) + group.encode('ascii')
            if kind == 'primitive':
                # Properties that this add-on leaves to their default value, or writes the way older versions do
                records.setdefault('LMAP', struct.pack('<I', 0))
                records.setdefault('SLNK', struct.pack('<I', 0))
                if 'DILI' in records:
                    top = struct.unpack('<I', records.pop('DILI'))[0]
                    records['DILT'] = struct.pack('<f', 1.0 if top == 1 else min(top, 255) / 255.0)
            doc = self._new_doc(kind, records)
            if kind == 'primitive' and 'M3VN' in records:
                stem = self.names.unique('meshes', name, ('.glb',))
                self.output[f'meshes/{stem}.glb'] = write_glb(*_read_mesh(records))
                doc['mesh'] = f'meshes/{stem}.glb'
            new_parts.append(self._add_part(doc, name))

        # Visual Pinball lists the groups first
        entries = [part.entry for part in kept]
        n_groups = next((i for i, part in enumerate(kept) if part.doc['$type'] != 'partgroup'), len(kept))
        self.table['parts'] = entries[:n_groups] + new_groups + entries[n_groups:] + new_parts

    def _add_part(self, doc, name):
        stem = self.names.unique('parts', name, ('.json',))
        self._add_doc(f'parts/{stem}.json', doc, name)
        return stem

    def _update_part(self, part, kind, original, records):
        fields = {tag: (name, field_kind) for tag, name, field_kind in FIELDS[kind]}
        doc = dict(part.doc)
        modified = False
        for tag, data in records.items():
            if data == original.get(tag):
                continue
            if tag not in fields or tag in ('NAME', 'LANR'):
                raise PackError(f'unexpected modification of {tag} in {part.name}')
            name, field_kind = fields[tag]
            value = _decode_field(field_kind, data)
            # There are multiple encodings for the same value (booleans)
            if tag not in original or value != _decode_field(field_kind, original[tag]):
                doc[name] = value
                modified = True
        if modified:
            self.output[part.file] = dump_json(doc).encode('utf-8')

    def _write_images(self):
        source = self.source
        originals = {source.image_stream(image, source.assets): image for image in source.images}
        added = []
        for data in self._streams('Image'):
            if data in originals:
                self._keep(originals[data])
            else:
                added.append(data)
        for data in added:
            br = biff_io.BIFF_reader(data)
            records = {}
            while not br.is_eof():
                br.next()
                if br.tag == 'JPEG':
                    # The actual image, as data following the record and not part of it
                    sub = br.child_reader()
                    while not sub.is_eof():
                        sub.next()
                        if sub.tag == 'DATA':
                            records['DATA'] = sub.get(sub.bytes_in_record_remaining)
                        else:
                            sub.skip_tag()
                    br.pos += sub.pos
                    br.bytes_in_record_remaining = 0
                elif br.tag != 'ENDB':
                    records[br.tag] = br.get(br.bytes_in_record_remaining)
            name, path = _decode_field('String', records['NAME']), _decode_field('String', records['PATH'])
            ext = os.path.splitext(path)[1].lower() or '.png'
            stem = self.names.unique('images', name, (ext, '.json'))
            doc = {'$type': 'image'}
            if stem != name:
                doc['name'] = name
            doc['import_path'] = path
            width, height = struct.unpack('<I', records['WDTH'])[0], struct.unpack('<I', records['HGHT'])[0]
            if width and height: # Otherwise, Visual Pinball gets it from the image
                doc['width'], doc['height'] = width, height
            doc['alpha_test'] = _decode_field('Float', records['ALTV'])
            opaque = _is_opaque(records['DATA'], ext)
            if opaque is not None: # Otherwise, also evaluated by Visual Pinball
                doc['opaque'] = opaque
            self.output[f'images/{stem}{ext}'] = records['DATA']
            self.output[f'images/{stem}.json'] = dump_json(doc).encode('utf-8')

    def _write_script(self):
        source = self.source
        br = biff_io.BIFF_reader(self.streams['GameStg/GameData'])
        while not br.is_eof():
            br.next()
            if br.tag == 'CODE':
                script = bytes(br.get(br.get_u32()))
                break
            br.skip_tag()
        else:
            raise PackError('the exported table has no script')
        if b'\r\n' in source.script: # The exporter only uses line feeds, avoid changing every line
            script = script.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if script != source.script:
            file = source.script_file or 'script.vbs'
            self.output[file] = script
            self.table['vbs_script'] = file

    def _save_zip(self):
        temp_path = f'{self.path}.tmp'
        try:
            with zipfile.ZipFile(temp_path, 'w', zipfile.ZIP_DEFLATED) as out:
                for name in sorted(self.output):
                    data = self.output[name]
                    out.writestr(name, self.source.files.read(data) if isinstance(data, str) else data)
            os.replace(temp_path, self.path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _save_folder(self):
        """Update the folder file by file, only touching the ones that changed"""
        for name, data in self.output.items():
            target = os.path.join(self.path, *name.split('/'))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            exists = os.path.isfile(target)
            if isinstance(data, str):
                original = self.source.files.names[data]
                if not exists or not filecmp.cmp(original, target, shallow=False):
                    shutil.copyfile(original, target)
                continue
            if exists:
                with open(target, 'rb') as f:
                    if f.read() == data:
                        continue
            with open(target, 'wb') as f:
                f.write(data)
        # Visual Pinball loads every file found in the folders of the format, even if it is not listed in table.json, so the
        # ones left by a previous export must be removed. Anything else is not ours, and left untouched
        expected = {_key(name) for name in self.output}
        for name, full_path in PackFiles(self.path).names.items():
            if name.split('/')[0] in FORMAT_FOLDERS and '/' in name and _key(name) not in expected and not os.path.islink(full_path):
                os.remove(full_path)


def _read_mesh(records):
    count, n_indices = struct.unpack('<I', records['M3VN'])[0], struct.unpack('<I', records['M3FN'])[0]
    vertices = zlib.decompress(records['M3CX']) if 'M3CX' in records else records['M3DX']
    indices = zlib.decompress(records['M3CI']) if 'M3CI' in records else records['M3DI']
    return (np.frombuffer(vertices, '<f4').reshape(count, 8),
            np.frombuffer(indices, '<u2' if count <= 65535 else '<u4', n_indices))


def check_output(path, source_path):
    """Raise a PackError if exporting to the given path would overwrite something which is not a previous export"""
    if os.path.exists(path) and os.path.samefile(path, source_path):
        raise PackError(f'{path} is the table being exported, it can not be overwritten')
    if os.path.isdir(source_path):
        if os.path.isfile(path):
            raise PackError(f'{path} already exists and is not a folder')
        if os.path.isdir(path) and os.listdir(path):
            try:
                with open(os.path.join(path, 'manifest.json'), encoding='utf-8') as f:
                    valid = json.load(f).get('file_format') == 'vpinball-pack'
            except (OSError, ValueError, AttributeError):
                valid = False
            if not valid:
                raise PackError(f'{path} already exists and is not a table pack')
    elif os.path.isdir(path):
        raise PackError(f'{path} already exists and is a folder')
