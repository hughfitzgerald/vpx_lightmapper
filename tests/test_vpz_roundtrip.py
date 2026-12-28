"""Round trip Visual Pinball packs (.vpz) through the BIFF streams used by the importer and the exporter.

Checks, on a small pack made here and on each pack given as argument (folder or .vpz file, only read):
  1. JSON files and meshes are written byte for byte like Visual Pinball does (given packs only);
  2. exporting without any change gives the same files, except for the save date;
  3. changing, adding and removing items the way the exporter does only affects these;
  4. a zipped pack gives the same content as a folder, and exporting again does not leave stale files.

Run with: python3 tests/test_vpz_roundtrip.py [pack...]
"""

import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import zipfile
import zlib

import numpy as np

from _addon import load

vlm_vpz = load('vlm_vpz')
biff_io = load('biff_io')


def make_pack(path):
    """A pack with the cases that need care: names, unknown properties and files, encodings"""
    def write(name, data):
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data if isinstance(data, bytes) else vlm_vpz.dump_json(data).encode('utf-8'))

    vertices = np.array([[0, 0, 0, 0, 0, 1, 0, 0], [50, 0, 0, 0, 0, 1, 1, 0], [0, 50, 25, 0, 0, 1, 0, 1]], '<f4')
    write('manifest.json', {'$type': 'manifest', 'file_format': 'vpinball-pack', 'file_version': 1, 'name': 'Test', 'save_date': ''})
    write('table.json', {'$type': 'table', 'name': 'Table1', 'left': 0.0, 'top': 0.0, 'right': 952.0, 'bottom': 2162.0, 'friction': 0.25,
                         'image': 'Playfield', 'future_property': [1, 2.5], 'materials': ['Metal'], 'vbs_script': 'script.vbs',
                         'parts': ['Group', 'Wall_1', 'Mesh', 'Bulb']})
    write('script.vbs', "Option Explicit\r\n' \u00e5 \u2026 \u0445\r\nSub Test : End Sub\r\n".encode('utf-8'))
    write('parts/Group.json', {'$type': 'partgroup', 'center': {'x': 0.0, 'y': 0.0}, 'space_reference': 0})
    # Name altered to get a valid file name, not a Latin 1 one, and an integer where a float is expected (hand edited)
    write('parts/Wall_1.json', {'$type': 'surface', 'part_group': 'Group', 'height_top': 50, 'visible': True, 'side_visible': True,
                                'collidable': True, 'image': 'Playfield', 'future_property': {'a': 1}, 'name': 'Wall:1',
                                'dragpoints': [{'center': {'x': float(x), 'y': float(y)}, 'smooth': False, 'auto_texture': True}
                                               for x, y in ((0, 0), (0, 50), (50, 50))]})
    write('parts/Mesh.json', {'$type': 'primitive', 'visible': True, 'image': '\u0445', 'use_mesh': True, 'mesh': 'meshes/Mesh.glb'})
    write('parts/Bulb.json', {'$type': 'light', 'part_group': 'Group', 'bulb_light': False, 'intensity': 1.5})
    write('parts/Unlisted.json', {'$type': 'timer', 'timer_enabled': True, 'timer_interval': -1})
    write('meshes/Mesh.glb', vlm_vpz.write_glb(vertices, np.array([0, 1, 2], '<u4')))
    write('materials/Metal.json', {'$type': 'material', 'type': 1, 'base_color': 0x102030})
    write('images/Playfield.png', b'not really an image')
    write('images/Playfield.json', {'$type': 'image', 'import_path': 'C:\\pf.png', 'width': 10, 'height': 20})
    write('images/\u0445.webp', b'neither')
    write('sounds/Ding.wav', b'sound')
    write('sounds/Ding.json', {'$type': 'sound'})
    write('readme.md', b'extra file')


def files_of(path):
    if os.path.isdir(path):
        return {f.relative_to(path).as_posix(): f.read_bytes() for f in pathlib.Path(path).rglob('*')
                if f.is_file() and not any(p.startswith('.') for p in f.relative_to(path).parts)}
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist() if not n.endswith('/')}


def without_dates(files):
    files = dict(files)
    for name, key in (('manifest.json', 'save_date'), ('table.json', 'date_saved')):
        doc = json.loads(files[name])
        doc.pop(key, None)
        files[name] = doc
    return files


def check_format(files):
    n_json = n_mesh = n_skipped = 0
    for name, data in files.items():
        if name.endswith('.json'):
            assert vlm_vpz.dump_json(json.loads(data)).encode('utf-8') == data, f'{name} is not written like Visual Pinball does'
            n_json += 1
        elif name.endswith('.glb'):
            if b'"targets"' in data[:struct.unpack_from('<I', data, 12)[0]]:
                n_skipped += 1 # Animated meshes are copied, but never written
                continue
            assert vlm_vpz.write_glb(*vlm_vpz.read_glb(data)) == data, f'{name} is not written like Visual Pinball does'
            n_mesh += 1
    print(f'  {n_json} JSON files and {n_mesh} meshes identical once rewritten ({n_skipped} animated meshes skipped)')


def export(src_path, dst_path, parts=lambda name, data: data, images=lambda name, data: data, new_parts=(), new_images=(), table=None):
    with vlm_vpz.open_table(str(src_path), assets=False) as src:
        writer = vlm_vpz.create_writer(str(dst_path), src)
        storage = writer.create_storage('GameStg')
        for prefix, change, items, added in (('GameItem', parts, src.parts, new_parts), ('Image', images, src.images, new_images)):
            data = [change(item.name, bytearray(src.openstream(f'GameStg/{prefix}{i}').read())) for i, item in enumerate(items)]
            assert not src.exists(f'GameStg/{prefix}{len(items)}')
            for i, d in enumerate([d for d in data if d is not None] + list(added)):
                storage.create_stream(f'{prefix}{i}').write(d)
        data = src.openstream('GameStg/GameData').read()
        storage.create_stream('GameData').write(table(data) if table else data)
        writer.commit()
        writer.close()


def new_primitive(name, layer):
    w = biff_io.BIFF_writer()
    w.write_u32(19)
    w.write_tagged_padded_vector(b'VPOS', 1.0, 2.0, 3.0)
    w.write_tagged_wide_string(b'NAME', name)
    w.write_tagged_bool(b'TVIS', True)
    w.write_tagged_bool(b'U3DM', True)
    w.write_tagged_u32(b'DILI', 255)
    w.write_tagged_u32(b'M3VN', 3)
    vertices = zlib.compress(struct.pack('<24f', *range(24)))
    w.write_tagged_u32(b'M3CY', len(vertices))
    w.write_tagged_data(b'M3CX', vertices)
    w.write_tagged_u32(b'M3FN', 3)
    indices = zlib.compress(struct.pack('<3H', 0, 1, 2))
    w.write_tagged_u32(b'M3CJ', len(indices))
    w.write_tagged_data(b'M3CI', indices)
    w.write_tagged_string(b'LANR', layer)
    w.close()
    return w.get_data()


def new_image(name, content):
    w = biff_io.BIFF_writer()
    w.write_tagged_string(b'NAME', name)
    w.write_tagged_string(b'PATH', '/bakes/Nestmap 0.webp')
    w.write_tagged_u32(b'WDTH', 64)
    w.write_tagged_u32(b'HGHT', 32)
    w.write_tagged_empty(b'JPEG')
    s = biff_io.BIFF_writer()
    s.write_tagged_u32(b'SIZE', len(content))
    s.write_tagged_data(b'DATA', content)
    s.close()
    w.write_data(s.get_data())
    w.write_tagged_float(b'ALTV', 1.0)
    w.close()
    return w.get_data()


def check_pack(path, temp):
    original = without_dates(files_of(path))
    folder = os.path.isdir(path)
    out = temp / ('out' if folder else 'out.vpz')

    export(path, out)
    result = without_dates(files_of(out))
    unlisted = {k: v for k, v in result['table.json'].items() if original['table.json'].get(k) != v}
    assert set(unlisted) <= {'parts', 'materials'}, unlisted # Completed with the items only found as files
    original['table.json'].update(unlisted)
    assert result == original, [n for n in {**result, **original} if result.get(n) != original.get(n)][:10]
    print('  unchanged export is identical')

    with vlm_vpz.open_table(str(path), assets=False) as src:
        # Hide a part, remove another one, and replace an image
        hidden = next(p for p in src.parts if p.doc['$type'] == 'primitive' and p.doc.get('visible'))
        removed = next(p for p in src.parts if p.doc['$type'] not in ('primitive', 'partgroup'))
        image = src.images[0]

    def change(name, data):
        if name == removed.name:
            return None
        if name == hidden.name:
            br = biff_io.BIFF_reader(data)
            br.pos = 4
            while br.tag != 'TVIS':
                br.next()
                if br.tag != 'TVIS':
                    br.skip_tag()
            br.put_bool(False)
            return br.data
        return data

    # Also with a stale file, which should be removed since Visual Pinball would load it
    if folder:
        (out / 'parts' / 'Stale.json').write_text('{}')
        (out / 'notes.txt').write_text('kept')
    export(path, out, parts=change, images=lambda name, data: None if name in (image.name, 'VLM.Nestmap0') else data,
           new_parts=[new_primitive('BM_Test', 'VLM.Visuals'), new_primitive('LM_Test', 'VLM.Lightmaps')],
           new_images=[new_image('VLM.Nestmap0', b'pixels')])
    result = without_dates(files_of(out))
    if folder:
        assert result.pop('notes.txt') == b'kept'
    changed = {n for n in {**result, **original} if result.get(n) != original.get(n)}
    expected = {'table.json', hidden.file, removed.file, image.file, image.data_file, 'parts/VLM_Visuals.json', 'parts/VLM_Lightmaps.json',
                'parts/BM_Test.json', 'parts/LM_Test.json', 'meshes/BM_Test.glb', 'meshes/LM_Test.glb', 'images/VLM.Nestmap0.json',
                'images/VLM.Nestmap0.webp'} - {None}
    # The given pack may already be baked
    assert changed <= expected and {hidden.file, removed.file, 'parts/BM_Test.json'} <= changed, changed ^ expected
    before, after = json.loads(original[hidden.file]), json.loads(result[hidden.file])
    assert after.pop('visible') is False and before.pop('visible') is True and before == after
    part = json.loads(result['parts/BM_Test.json'])
    assert (part['part_group'], part['disable_lighting_top'], part['mesh']) == ('VLM_Visuals', 1.0, 'meshes/BM_Test.glb'), part
    names = result['table.json']['parts']
    assert removed.entry not in names and names.index('VLM_Visuals') < names.index('BM_Test')
    print('  changes are limited to the modified items')

    # Export again from the baked pack, replacing a part by a new one with the same name
    again = temp / ('again' if folder else 'again.vpz')
    export(out, again, parts=lambda name, data: None if name == 'BM_Test' else data, new_parts=[new_primitive('BM_Test', 'VLM.Visuals')])
    result_again = without_dates(files_of(again))
    result_again.pop('notes.txt', None)
    assert sorted(result_again['table.json'].pop('parts')) == sorted(result['table.json'].pop('parts'))
    assert result_again == result
    print('  parts are replaced when exporting again')


def main():
    with tempfile.TemporaryDirectory() as temp:
        temp = pathlib.Path(temp)
        make_pack(temp / 'made')
        shutil.make_archive(str(temp / 'made_zip'), 'zip', temp / 'made')
        os.rename(temp / 'made_zip.zip', temp / 'made.vpz')
        packs = [temp / 'made', temp / 'made.vpz'] + [pathlib.Path(p) for p in sys.argv[1:]]
        for i, path in enumerate(packs):
            print(path)
            if i >= 2:
                check_format(files_of(path))
            work = temp / f'work{i}'
            work.mkdir()
            check_pack(path, work)
            shutil.rmtree(work)

        # Never overwrite something else
        (temp / 'other').mkdir()
        (temp / 'other' / 'file').write_text('')
        for target in (temp / 'other', temp / 'made', temp / 'made.vpz'):
            try:
                export(temp / 'made', target)
            except vlm_vpz.PackError as e:
                print(f'refused as expected: {e}')
            else:
                raise AssertionError(f'{target} was overwritten')
        assert vlm_vpz.table_path(str(temp / 'made' / 'manifest.json')) == str(temp / 'made')
        assert vlm_vpz.output_name(str(temp / 'made')) == 'made - VLM'
        assert vlm_vpz.output_name(str(temp / 'made.vpz')) == 'made - VLM.vpz'
        assert vlm_vpz.output_name('/x/My Table v1.2.vpx') == 'My Table v1.2 - VLM.vpx'
    print('OK')


if __name__ == '__main__':
    main()
