#    Copyright (C) 2022  Vincent Bousquet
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

import array
import datetime
import functools
import glob
import logging
import logging.handlers
import math
import os
import pathlib
import re
import string
import unicodedata

import bpy
import gpu
import mathutils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import vlm_collections

logger = logging.getLogger("vlm")
logger.setLevel(logging.DEBUG)


def get_global_scale(context):
    if context.scene.vlmSettings.units_mode == "vpx":
        return 0.01  # VPX units
    else:
        # 50 VP units = 1 1/16" ball = 1.0625" = 2.69875 cm
        return (
            0.01 * 2.69875 / 50
        )  # Metric scale (imperial is performed by blender itself)


def get_eevee_engine_id():
    """Return whichever EEVEE render engine identifier is valid on this Blender build.
    The internal id for the modern (post-4.1) Eevee has not stayed consistent across
    Blender releases -- it has shown up as both 'BLENDER_EEVEE_NEXT' and 'BLENDER_EEVEE'
    depending on version. Rather than guess from a hardcoded bpy.app.version cutoff (which
    breaks as soon as Blender's naming changes again, as it did going into 5.x), ask the
    running Blender what it actually registered and use that.
    """
    valid_ids = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if candidate in valid_ids:
            return candidate
    raise RuntimeError(
        f"No supported EEVEE render engine found on this Blender build (available: {sorted(valid_ids)})"
    )


def get_or_create_compositing_tree(scene):
    """Return the given scene's compositor node tree, creating one if needed.

    Blender 5.0 removed Scene.node_tree entirely -- the compositor tree became
    its own reusable NodeTree datablock, assigned to a scene via
    Scene.compositing_node_group -- and made Scene.use_nodes a no-op (PR#143578,
    PR#143619). This works on both sides of that change: pre-5.0 Blender still
    auto-creates scene.node_tree once use_nodes is set True; 5.0+ requires
    explicitly creating and assigning a CompositorNodeTree ourselves.
    """
    if hasattr(scene, "node_tree"):
        scene.use_nodes = True
        return scene.node_tree
    if scene.compositing_node_group is None:
        scene.compositing_node_group = bpy.data.node_groups.new(
            f"{scene.name} Compositing", "CompositorNodeTree"
        )
    return scene.compositing_node_group


def get_or_create_composite_output_node(tree):
    """Create the compositor tree's terminal 'final output' node.

    Blender 5.0 removed CompositorNodeComposite -- the tree's output is now a
    NodeGroupOutput node instead, whose first input must be a Color-typed
    interface socket (other inputs are ignored). Try the old node type first
    (RuntimeError if it's not a registered type on this Blender, same as any
    other removed node type) and fall back to the new mechanism.
    """
    try:
        return tree.nodes.new("CompositorNodeComposite")
    except RuntimeError:
        if not any(s.in_out == "OUTPUT" for s in tree.interface.items_tree):
            tree.interface.new_socket(
                name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"
            )
        return tree.nodes.new("NodeGroupOutput")


def _resolve_enum_identifier(rna_struct, prop_name, value):
    """Look up the enum identifier on `rna_struct.prop_name` that matches
    `value` case-insensitively, by either identifier or UI name. Returns
    None if the property isn't an enum or no match is found.
    """
    try:
        prop = rna_struct.bl_rna.properties[prop_name]
        enum_items = list(prop.enum_items)
    except (KeyError, AttributeError):
        return None
    key = value.lower()
    by_identifier = {item.identifier.lower(): item.identifier for item in enum_items}
    by_name = {item.name.lower(): item.identifier for item in enum_items}
    return by_identifier.get(key) or by_name.get(key)


def _resolve_enum_from_error(ex, value):
    """Some Blender 5.x node sockets (e.g. NodeSocketMenu, used for the
    compositor Denoise node's "Prefilter" input) build their enum choices
    dynamically per node instance, so they aren't discoverable up front via
    bl_rna.properties[...].enum_items -- _resolve_enum_identifier() finds
    nothing for them. But Blender's assignment error spells out the valid
    identifiers, e.g. 'enum "FAST" not found in (\'None\', \'Fast\',
    \'Accurate\')'. Parse those out and match `value` against them
    case-insensitively.
    """
    match = re.search(r"not found in \(([^)]*)\)", str(ex))
    if not match:
        return None
    candidates = [
        item.strip().strip("'\"") for item in match.group(1).split(",") if item.strip()
    ]
    key = value.lower()
    return next((c for c in candidates if c.lower() == key), None)


def set_node_option(node, prop_name, value, input_name=None):
    """Set a node "option" that may be either a classic bpy property (older
    Blender) or an input socket's default_value -- several compositor node
    options were converted from properties to linkable single-value inputs
    around Blender 4.4-5.0 (e.g. CompositorNodeDenoise.prefilter). Tries the
    property first, falls back to a case-insensitive input-socket name
    match, and logs rather than raising if neither is found, so a Blender
    API change here doesn't take down an entire batch render over one
    quality-tuning knob.
    """
    if hasattr(node, prop_name):
        try:
            setattr(node, prop_name, value)
            return True
        except Exception as ex:
            # Enum properties can differ by identifier casing/name between Blender versions.
            # Example: "Accurate" (UI label) vs "ACCURATE" (enum identifier).
            if isinstance(value, str):
                try:
                    mapped_value = _resolve_enum_identifier(node, prop_name, value)
                    if mapped_value is not None:
                        setattr(node, prop_name, mapped_value)
                        return True
                except Exception:
                    pass
            logger.warning(
                f"Could not set '{prop_name}' on node '{node.bl_idname}' to '{value}': {ex}"
            )
    search_name = (input_name or prop_name).lower()
    for socket in node.inputs:
        if socket.name.lower() == search_name and hasattr(socket, "default_value"):
            try:
                socket.default_value = value
                return True
            except Exception as ex:
                # As with node properties, enum-valued sockets (e.g. the
                # "Prefilter" input replacing CompositorNodeDenoise.prefilter
                # on Blender 5.x) may use different identifiers/casing than
                # the value we were given (e.g. "Fast" vs "FAST").
                if isinstance(value, str):
                    mapped_value = None
                    try:
                        mapped_value = _resolve_enum_identifier(
                            socket, "default_value", value
                        )
                    except Exception:
                        pass
                    if mapped_value is None:
                        # Dynamic per-instance enums (NodeSocketMenu) aren't
                        # visible via bl_rna -- fall back to parsing the
                        # valid identifiers out of Blender's own error.
                        mapped_value = _resolve_enum_from_error(ex, value)
                    if mapped_value is not None:
                        try:
                            socket.default_value = mapped_value
                            return True
                        except Exception:
                            pass
                logger.warning(
                    f"Could not set '{prop_name}' on node '{node.bl_idname}' input '{socket.name}' to '{value}': {ex}"
                )
                return False
    logger.warning(
        f"Could not set '{prop_name}' on node '{node.bl_idname}' (not a property or matching input on this Blender version) -- using the node's default instead"
    )
    return False


def set_enum_option(target, prop_name, values, context=""):
    """Set an enum property using the first value supported by this Blender build."""
    if not hasattr(target, prop_name):
        logger.warning(
            f"Could not set enum '{prop_name}' on '{type(target).__name__}' (property is missing){': ' + context if context else ''}"
        )
        return None

    candidate_values = [values] if isinstance(values, str) else list(values)
    try:
        enum_items = target.bl_rna.properties[prop_name].enum_items
        valid_values = {item.identifier for item in enum_items}
    except Exception:
        valid_values = None

    errors = []
    for value in candidate_values:
        if valid_values is not None and value not in valid_values:
            continue
        try:
            setattr(target, prop_name, value)
            return value
        except Exception as ex:
            errors.append(f"{value}: {ex}")
            continue

    if valid_values is not None:
        for value in candidate_values:
            if value in valid_values:
                continue
            try:
                setattr(target, prop_name, value)
                return value
            except Exception as ex:
                errors.append(f"{value}: {ex}")
                continue

    extra = f" (valid: {sorted(valid_values)})" if valid_values is not None else ""
    error_tail = f"; errors: {errors}" if errors else ""
    logger.warning(
        f"Could not set enum '{prop_name}' to any of {candidate_values} on '{type(target).__name__}'{extra}{': ' + context if context else ''}{error_tail}"
    )
    return getattr(target, prop_name)


def get_lm_threshold():
    """
    The lightmap influence threshold used for pruning uinfluenced lightmap faces (Face
    with a max RGB channel value below this value will be pruned to limit mesh size and overdraw).
    """
    # return 1.0 / (256.0 * 2.0) # Lowest threshold (2 * 1 bit precision) => 0.00195
    return 0.01


def get_render_size(context):
    # render height apply to projected playfield, so upscale accordingly, keeping user defined aspect ratio
    camera = context.scene.camera
    if not camera:
        logger.error("ERROR: missing camera")
        return
    modelview_matrix = camera.matrix_world.normalized().inverted()
    camsize = math.tan(camera.data.angle / 2.0)
    min_u = min_v = 100000000
    max_u = max_v = -100000000
    playfield_width = context.scene.vlmSettings.playfield_width * (2.54 / 100.0)
    playfield_height = context.scene.vlmSettings.playfield_height * (2.54 / 100.0)
    pf = (
        mathutils.Vector((0.0, -playfield_height, 0.0)),
        mathutils.Vector((playfield_width, -playfield_height, 0.0)),
        mathutils.Vector((0, 0.0, 0.0)),
        mathutils.Vector((playfield_width, 0.0, 0.0)),
    )
    for co in pf:
        p1 = modelview_matrix @ Vector((co[0], co[1], co[2], 1))
        if p1.z == 0.0:
            p1.z = 0.00001
        u = (-p1.x * ((1.0 / camsize) / p1.z)) / 2.0
        v = (-p1.y * ((1.0 / camsize) / p1.z)) / 2.0
        min_v = min(min_v, v)
        max_v = max(max_v, v)
        min_u = min(min_u, u)
        max_u = max(max_u, u)
    u_size = max_u - min_u
    v_size = max_v - min_v
    if v_size <= 0.0:
        logger.error("ERROR: invalid view")
        return
    ar = context.scene.render.resolution_x / context.scene.render.resolution_y
    rh = round(
        context.scene.vlmSettings.render_height
        * context.scene.vlmSettings.render_ratio
        / (100.0 * v_size)
    )
    rw = round(rh * ar)
    print(
        f". Render size computed to {int(rw)}x{int(rh)} for an expected playfield render of {round(u_size * rw)}x{round(v_size * rh)}, target playfield height was {round(context.scene.vlmSettings.render_height * context.scene.vlmSettings.render_ratio / 100.0)}"
    )
    return (int(rw), int(rh))


def get_render_proj_ar(context):
    render_size = get_render_size(context)
    if render_size is None:
        return None
    opt_render_width, opt_render_height = render_size
    return opt_render_width / opt_render_height


def update_render_size(op, context):
    context.scene.render.pixel_aspect_x = 1
    context.scene.render.pixel_aspect_y = 1
    render_size = get_render_size(context)
    if render_size is None:
        # No camera yet (e.g. scene not set up/imported yet): nothing to size the render to
        return
    opt_render_width, opt_render_height = render_size
    context.scene.render.resolution_x = opt_render_width
    context.scene.render.resolution_y = opt_render_height


def run_with_logger(op):
    # file_handler = logging.FileHandler(bpy.path.abspath("//vlm.log"))
    file_handler = logging.handlers.RotatingFileHandler(
        bpy.path.abspath("//vlm.log"), maxBytes=(1024 * 1024 * 4), backupCount=3
    )
    stream_handler = logging.StreamHandler()
    try:
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        return op()
    except Exception as e:
        logger.exception(e)  # logs the full traceback, not just the message
        return {"CANCELLED"}
    finally:
        logger.removeHandler(file_handler)
        logger.removeHandler(stream_handler)
        file_handler.close()


# 3D tri area ABC is half the length of AB cross product AC
def tri_area(co1, co2, co3):
    return (co2 - co1).cross(co3 - co1).length / 2.0


# Adapted from Blender source code:
# https://developer.blender.org/diffusion/B/browse/master/source/blender/editors/uvedit/uvedit_unwrap_ops.c
# https://developer.blender.org/diffusion/B/browse/master/source/blender/blenlib/intern/uvproject.c
# ar is x/y render resolution, including pixel aspect ratio
def project_uv(camera, obj, ar, uv_layer=None):
    if camera.type != "CAMERA":
        raise Exception(f"Object {camera.name} is not a camera.")
    mesh = obj.data
    obj_mat = obj.matrix_world
    modelview_matrix = camera.matrix_world.normalized().inverted()
    if ar > 1.0:
        xasp = 1.0
        yasp = ar
    else:
        xasp = 1.0 / ar
        yasp = 1.0
    shiftx = 0.5 - (camera.data.shift_x * xasp)
    shifty = 0.5 - (camera.data.shift_y * yasp)
    camsize = math.tan(camera.data.angle / 2.0)
    if uv_layer is None:
        uv_layer = mesh.uv_layers.active
    for face in mesh.polygons:
        y_mirror = 1.0
        for loop_idx in face.loop_indices:
            co = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            p1 = (
                modelview_matrix @ obj_mat @ Vector((co[0], y_mirror * co[1], co[2], 1))
            )
            if p1.z == 0.0:
                p1.z = 0.00001
            u = shiftx + xasp * (-p1.x * ((1.0 / camsize) / p1.z)) / 2.0
            v = shifty + yasp * (-p1.y * ((1.0 / camsize) / p1.z)) / 2.0
            uv_layer.data[loop_idx].uv = (u, v)


def fixSlash(filepath: str) -> str:
    """convert \\\\+ to /"""
    filepath = re.sub(r"\\+", "/", filepath)
    filepath = re.sub(r"\/+", "/", filepath)
    return filepath


def get_assetlib_path():
    return fixSlash(os.path.dirname(__file__)) + "/assets/"


def get_library_path():
    # os.path.join(os.path.dirname(os.path.abspath(__file__)), "/assets/VPXMeshes.blend")
    return fixSlash(os.path.dirname(__file__)) + "/assets/VPXMeshes.blend"


def get_vpx_item(context, vpx_name, vpx_subpart, single=False):
    """
    Search the complete scene for objects linked to the given vpx object/subpart
    Depending on single argument, returns a list of the found objects, eventually empty if none found
    or the first found element (or None if not found)
    """
    if single:
        return next(
            (
                o
                for o in context.scene.objects
                if vpx_name in o.vlmSettings.vpx_object.split(";")
                and o.vlmSettings.vpx_subpart == vpx_subpart
            ),
            None,
        )
    else:
        return [
            o
            for o in context.scene.objects
            if vpx_name in o.vlmSettings.vpx_object.split(";")
            and o.vlmSettings.vpx_subpart == vpx_subpart
        ]


def load_library():
    """Append core meshes (without linking them in order to dispose the unused ones after import)
    and core shader node groups (with fake user to avoid loosing them)
    """
    librarypath = get_library_path()
    if not os.path.isfile(librarypath):
        print(f"{librarypath} does not exist")
    with bpy.data.libraries.load(librarypath, link=False) as (data_from, data_to):
        data_to.objects = [
            name for name in data_from.objects if name.startswith("VPX.Core.")
        ]
        data_to.images = [
            name for name in data_from.images if name.startswith("VPX.Core.")
        ]
        data_to.materials = [
            name for name in data_from.materials if name.startswith("VPX.Core.Mat.")
        ]
        data_to.node_groups = (
            "VLM.BakeInfo",
            "VPX.Material",
            "VPX.Flasher",
            "VPX.Light",
        )


def clean_filename(filename):
    whitelist = "-_.() %s%s" % (string.ascii_letters, string.digits)

    # keep only valid ascii chars
    cleaned_filename = (
        unicodedata.normalize("NFKD", filename).encode("ASCII", "ignore").decode()
    )

    # keep only whitelisted chars
    cleaned_filename = "".join(c for c in cleaned_filename if c in whitelist)
    char_limit = 255
    if len(cleaned_filename) > char_limit:
        print(
            f"Warning, filename truncated because it was over {char_limit}. Filenames may no longer be unique"
        )
    return cleaned_filename[:char_limit]


def push_render_settings(set_raw):
    state = (
        bpy.context.scene.render.use_border,
        bpy.context.scene.render.use_crop_to_border,
        bpy.context.scene.render.border_min_x,
        bpy.context.scene.render.border_max_x,
        bpy.context.scene.render.border_min_y,
        bpy.context.scene.render.border_max_y,
        bpy.context.scene.view_settings.view_transform,
        bpy.context.scene.view_settings.look,
        bpy.context.scene.render.pixel_aspect_x,
        bpy.context.scene.render.pixel_aspect_y,
        bpy.context.scene.render.engine,
        bpy.context.scene.render.film_transparent,
        bpy.context.scene.eevee.taa_render_samples,
        bpy.context.scene.render.image_settings.file_format,
        bpy.context.scene.render.image_settings.color_mode,
        bpy.context.scene.render.image_settings.color_depth,
        bpy.context.scene.cycles.samples,
        bpy.context.scene.cycles.use_denoising,
        bpy.context.scene.render.image_settings.exr_codec,
        bpy.context.scene.render.bake.use_clear,
        bpy.context.scene.render.bake.use_selected_to_active,
        bpy.context.scene.use_nodes,
        bpy.context.scene.render.resolution_x,
        bpy.context.scene.render.resolution_y,
        bpy.context.view_layer.use_pass_combined,
        bpy.context.view_layer.use_pass_object_index,
        bpy.context.scene.render.bake.cage_extrusion,
        bpy.context.scene.view_settings.exposure,
        bpy.context.scene.view_settings.gamma,
    )
    if set_raw:
        bpy.context.scene.view_settings.view_transform = "Raw"
        bpy.context.scene.view_settings.look = "None"
    return state


def pop_render_settings(state):
    bpy.context.scene.render.use_border = state[0]
    bpy.context.scene.render.use_crop_to_border = state[1]
    bpy.context.scene.render.border_min_x = state[2]
    bpy.context.scene.render.border_max_x = state[3]
    bpy.context.scene.render.border_min_y = state[4]
    bpy.context.scene.render.border_max_y = state[5]
    bpy.context.scene.view_settings.view_transform = state[6]
    bpy.context.scene.view_settings.look = state[7]
    bpy.context.scene.render.pixel_aspect_x = state[8]
    bpy.context.scene.render.pixel_aspect_y = state[9]
    bpy.context.scene.render.engine = state[10]
    bpy.context.scene.render.film_transparent = state[11]
    bpy.context.scene.eevee.taa_render_samples = state[12]
    bpy.context.scene.render.image_settings.file_format = state[13]
    bpy.context.scene.render.image_settings.color_mode = state[14]
    bpy.context.scene.render.image_settings.color_depth = state[15]
    bpy.context.scene.cycles.samples = state[16]
    bpy.context.scene.cycles.use_denoising = state[17]
    bpy.context.scene.render.image_settings.exr_codec = state[18]
    bpy.context.scene.render.bake.use_clear = state[19]
    bpy.context.scene.render.bake.use_selected_to_active = state[20]
    bpy.context.scene.use_nodes = state[21]
    bpy.context.scene.render.resolution_x = state[22]
    bpy.context.scene.render.resolution_y = state[23]
    bpy.context.view_layer.use_pass_combined = state[24]
    bpy.context.view_layer.use_pass_object_index = state[25]
    bpy.context.scene.render.bake.cage_extrusion = state[26]
    bpy.context.scene.view_settings.exposure = state[27]
    bpy.context.scene.view_settings.gamma = state[28]


def apply_split_normals(me):
    # Write the blender internal smoothing (computed from use_smooth flags/sharp edges) as explicit
    # custom split (per loop) normals, then flatten the mesh so this custom data is what defines the
    # shading from now on (independent of any later use_smooth/sharp edge changes).
    cl_nors = array.array("f", [0.0] * (len(me.loops) * 3))
    if bpy.app.version < (4, 1, 0):
        # calc_normals_split()/loops[].normal were removed in 4.1, replaced by the always up to date
        # corner_normals collection (see below)
        me.calc_normals_split()
        me.loops.foreach_get("normal", cl_nors)
    else:
        me.corner_normals.foreach_get("vector", cl_nors)
    me.polygons.foreach_set("use_smooth", [False] * len(me.polygons))
    nors_split_set = tuple(zip(*(iter(cl_nors),) * 3))
    set_custom_split_normals(me, nors_split_set)


def set_custom_split_normals(mesh, normals):
    """Apply custom per-loop split normals, compatible with both the pre and post 4.1 normals API
    (use_auto_smooth was removed in Blender 4.1: custom split normals are used automatically whenever
    present, there is nothing else to enable)."""
    mesh.normals_split_custom_set(normals)
    if bpy.app.version < (4, 1, 0):
        mesh.use_auto_smooth = True


def set_custom_split_normals_from_vertices(mesh, normals):
    """Same as set_custom_split_normals but taking one normal per vertex instead of per loop."""
    mesh.normals_split_custom_set_from_vertices(normals)
    if bpy.app.version < (4, 1, 0):
        mesh.use_auto_smooth = True


def get_bakepath(context, type="ROOT"):
    if context.blend_data.filepath == "":
        return None
    if type == "RENDERS":
        return f"//{os.path.splitext(bpy.path.basename(context.blend_data.filepath))[0]} - Bakes/Renders/"
    elif type == "MASKS":
        return f"//{os.path.splitext(bpy.path.basename(context.blend_data.filepath))[0]} - Bakes/Object Masks/"
    elif type == "EXPORT":
        return f"//{os.path.splitext(bpy.path.basename(context.blend_data.filepath))[0]} - Bakes/Export/"
    return f"//{os.path.splitext(bpy.path.basename(context.blend_data.filepath))[0]} - Bakes/"


def get_packmap_bakepath(context, mat):
    light = mat.get("VLM.Light")
    render = mat.get("VLM.Render")
    bakepath = get_bakepath(context, type="RENDERS")
    if bakepath is None or render is None or light is None:
        return None
    path = (
        f"{bakepath}{light} - Group {render}.exr"
        if isinstance(render, int)
        else f"{bakepath}{light} - Bake - {render}.exr"
    )
    return resolve_existing_render_path(path)


def get_packmap_normalmappath(context, mat):
    render = mat.get("VLM.Render")
    bakepath = get_bakepath(context, type="RENDERS")
    if bakepath is None or render is None:
        return None
    path = (
        f"{bakepath}NormalMap - Group {render}.exr"
        if isinstance(render, int)
        else f"{bakepath}NormalMap - Bake - {render}.exr"
    )
    return resolve_existing_render_path(path)


def resolve_existing_render_path(path):
    """Resolve Blender frame-suffixed render output names to an existing file path.

    Blender File Output node naming varies by version and format, e.g.
    - foo.exr
    - foo.exr0001
    - foo.exr0001.exr
    Return the first existing candidate (most recent if multiple), otherwise
    the original path unchanged.
    """
    if not path:
        return path

    abs_path = bpy.path.abspath(path)
    if os.path.exists(abs_path):
        return path

    root, ext = os.path.splitext(abs_path)
    candidates = []
    if os.path.exists(root):
        candidates.append(root)
    if ext.lower() != ".exr":
        if candidates:
            resolved_abs = candidates[0]
            resolved_rel = bpy.path.relpath(resolved_abs)
            logger.warning(
                f"Resolved missing render path '{path}' to existing file '{resolved_rel}'"
            )
            return resolved_rel
        return path

    candidates.extend(glob.glob(f"{abs_path}[0-9][0-9][0-9][0-9]"))
    candidates.extend(glob.glob(f"{abs_path}[0-9][0-9][0-9][0-9].exr"))
    candidates.extend(glob.glob(f"{root}[0-9][0-9][0-9][0-9]{ext}"))

    if not candidates:
        return path

    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    resolved_abs = candidates[0]
    resolved_rel = bpy.path.relpath(resolved_abs)
    logger.warning(
        f"Resolved missing render path '{path}' to existing file '{resolved_rel}'"
    )
    return resolved_rel


def render_output_base_path(render_path):
    """Return a Blender-safe base filepath for render output, without extension."""
    abs_path = bpy.path.abspath(render_path)
    root, ext = os.path.splitext(abs_path)
    return bpy.path.relpath(root if ext else abs_path)


def set_selected_and_active(context, obj):
    bpy.ops.object.select_all(action="DESELECT")
    context.view_layer.objects.active = obj
    obj.select_set(True)


def strip_vlm(name):
    if name.startswith("VLM."):
        return name[4:]
    return name


def format_time(length_in_seconds):
    return str(datetime.timedelta(seconds=length_in_seconds)).split(".")[0]


def image_by_path(path):
    for image in bpy.data.images:
        if image.filepath == path:
            return image
    return None


def get_image_or_black(path, black_is_none=False):
    existing = image_by_path(path)
    if existing:
        return ("existing", existing)
    elif os.path.exists(bpy.path.abspath(path)):
        return ("loaded", bpy.data.images.load(path, check_existing=False))
    elif black_is_none:
        return ("black", None)
    else:
        black_image = bpy.data.images.get("VLM.NoTex")
        if not black_image:
            black_image = bpy.data.images.new("VLM.NoTex", 1, 1)
            black_image.generated_type = "BLANK"
        return ("black", black_image)


def image_has_packed_data(image):
    if getattr(image, "packed_file", None) is not None:
        return True
    packed_files = getattr(image, "packed_files", None)
    if packed_files is None:
        return False
    try:
        return len(packed_files) > 0
    except TypeError:
        return bool(packed_files)


def is_path_based_image_source(image):
    return image.source in {"FILE", "SEQUENCE", "MOVIE", "TILED"}


def packed_image_has_decoded_data(image):
    """Best-effort check that a packed image can provide usable pixel data."""
    try:
        if getattr(image, "has_data", False):
            try:
                _ = image.pixels[0]
                return True
            except Exception:
                return False
    except Exception:
        pass

    try:
        width, height = image.size
        if width <= 0 or height <= 0:
            return False
        _ = image.pixels[0]
        return True
    except Exception:
        return False


def get_missing_image_path_reason(image):
    path = (
        image.filepath_from_user()
        if hasattr(image, "filepath_from_user")
        else image.filepath
    )
    if not path or not str(path).strip():
        return "<empty>", "empty path"
    abs_path = bpy.path.abspath(path)
    if os.path.isdir(abs_path):
        return path, "path is a directory"
    if not os.path.isfile(abs_path):
        return path, "missing file"
    return None, None


def log_missing_file_images(max_items=20):
    """Log path-based images that have an empty or missing filepath.

    Cycles reports these as generic "Image file  does not exist" warnings,
    so emit a precise list once before render to make troubleshooting easier.
    """
    missing = []
    packed_without_path = []
    for image in bpy.data.images:
        if not is_path_based_image_source(image):
            continue
        has_packed_data = image_has_packed_data(image)
        path, reason = get_missing_image_path_reason(image)
        if reason == "empty path":
            if has_packed_data:
                packed_without_path.append(image.name)
            else:
                missing.append((image.name, "<empty>", "empty path"))
            continue
        if reason and not has_packed_data:
            missing.append((image.name, path, reason))

    if packed_without_path:
        logger.info(
            f"Detected {len(packed_without_path)} packed image datablock(s) with empty file path (expected for embedded VPX textures)."
        )

    if not missing:
        return

    logger.warning(
        f"Detected {len(missing)} image datablock(s) with empty/missing file paths. This is non-fatal but can render as black textures."
    )
    for name, path, reason in missing[:max_items]:
        logger.warning(f". Missing image [{reason}]: {name} -> {path}")
    if len(missing) > max_items:
        logger.warning(
            f". ... and {len(missing) - max_items} more missing images (truncated list)"
        )


def sanitize_missing_file_images(max_items=20, validate_packed=False):
    """Convert missing path-based images to generated placeholders.

    This avoids Cycles file-load failures during rendering for existing projects
    where some VPX textures were imported as images but have no readable
    external file and no packed payload.
    """
    converted = []
    for image in bpy.data.images:
        if not is_path_based_image_source(image):
            continue
        has_packed_data = image_has_packed_data(image)
        path, reason = get_missing_image_path_reason(image)
        if not reason:
            continue

        # Non-FILE sources (movie/sequence/udim) still rely on external paths at render time,
        # so treat missing/empty paths as invalid even when some packed payload exists.
        if image.source in {"SEQUENCE", "MOVIE", "TILED"}:
            original_source = image.source
            image.source = "GENERATED"
            image.generated_type = "BLANK"
            image.generated_color = (0.0, 0.0, 0.0, 1.0)
            converted.append(
                (
                    image.name,
                    path,
                    f"{reason}; unsupported missing path for source={original_source}",
                )
            )
            continue

        if has_packed_data:
            if not validate_packed:
                continue
            if packed_image_has_decoded_data(image):
                continue
            reason = f"{reason}; packed image has no decoded data"

        if reason:
            image.source = "GENERATED"
            image.generated_type = "BLANK"
            image.generated_color = (0.0, 0.0, 0.0, 1.0)
            converted.append((image.name, path, reason))

    if converted:
        logger.warning(
            f"Converted {len(converted)} missing path-based image(s) to generated placeholders to avoid Cycles load errors."
        )
        for name, path, reason in converted[:max_items]:
            logger.warning(
                f". Placeholder image: {name} (was FILE path: {path}; reason: {reason})"
            )
        if len(converted) > max_items:
            logger.warning(
                f". ... and {len(converted) - max_items} more converted images (truncated list)"
            )
    return len(converted)


def _iter_node_trees_with_owner():
    for material in bpy.data.materials:
        if getattr(material, "use_nodes", False) and getattr(
            material, "node_tree", None
        ):
            yield f"Material:{material.name}", material.node_tree
    for world in bpy.data.worlds:
        if getattr(world, "use_nodes", False) and getattr(world, "node_tree", None):
            yield f"World:{world.name}", world.node_tree
    for light in bpy.data.lights:
        if getattr(light, "use_nodes", False) and getattr(light, "node_tree", None):
            yield f"Light:{light.name}", light.node_tree
    for node_group in bpy.data.node_groups:
        if getattr(node_group, "nodes", None) is not None:
            yield f"NodeGroup:{node_group.name}", node_group


def sanitize_unassigned_image_nodes(max_items=20):
    """Assign a black placeholder image to image-capable nodes with no image set."""
    black_image = bpy.data.images.get("VLM.NoTex")
    if black_image is None:
        black_image = bpy.data.images.new("VLM.NoTex", 1, 1)
        black_image.generated_type = "BLANK"
        black_image.generated_color = (0.0, 0.0, 0.0, 1.0)

    fixed_nodes = []
    for owner_name, node_tree in _iter_node_trees_with_owner():
        for node in node_tree.nodes:
            if not hasattr(node, "image"):
                continue
            try:
                image = node.image
            except Exception:
                continue
            if image is None:
                try:
                    node.image = black_image
                    fixed_nodes.append(
                        (owner_name, node.name, getattr(node, "bl_idname", "<unknown>"))
                    )
                except Exception:
                    continue

    if fixed_nodes:
        logger.warning(
            f"Assigned placeholder image to {len(fixed_nodes)} unassigned image node(s) to avoid Cycles empty-path load errors."
        )
        for owner_name, node_name, node_type in fixed_nodes[:max_items]:
            logger.warning(
                f". Placeholder node image: {owner_name} / {node_name} ({node_type})"
            )
        if len(fixed_nodes) > max_items:
            logger.warning(
                f". ... and {len(fixed_nodes) - max_items} more unassigned nodes (truncated list)"
            )
    return len(fixed_nodes)


def mkpath(path):
    pathlib.Path(bpy.path.abspath(path)).mkdir(parents=True, exist_ok=True)


def is_rgb_led(objects):
    n_objects = len(objects)
    if n_objects == 0 or not objects[0].vlmSettings.is_rgb_led:
        return False
    colors = [o.data.color for o in objects if o.type == "LIGHT"]
    n_colors = len(colors)
    if n_colors != n_objects:
        print(
            f". Lights are marked as RGB Led but use colored emitter which are baked with their colors instead of full white (Lights: {[o.name for o in objects]})."
        )
        return True
    if n_objects == 1:
        return True
    base_color = functools.reduce(
        lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2]), colors
    )
    base_color = (
        base_color[0] / n_colors,
        base_color[1] / n_colors,
        base_color[2] / n_colors,
    )
    max_dif = max(
        map(
            lambda a: (
                mathutils.Vector(
                    (a[0] - base_color[0], a[1] - base_color[1], a[2] - base_color[2])
                ).length_squared
            ),
            colors,
        )
    )
    threshold = 0.1
    if max_dif >= threshold * threshold:
        print(
            f". Lights are marked as RGB Led but use different colors (Lights: {[o.name for o in objects]})."
        )
    return True


def get_lightings(context):
    """Return the list of lighting situations to be rendered as dictionary of tuples
    (name, is lightmap, light collection, lights, custom data)
    """
    light_scenarios = []
    light_cols = vlm_collections.get_collection(
        context.scene.collection, "VLM.Lights", create=False
    )
    if light_cols is None:
        return light_scenarios
    for light_col in (l for l in light_cols.children if not l.hide_render):
        lights = light_col.all_objects
        if light_col.vlmSettings.light_mode == "solid":  # Base solid bake
            light_scenarios.append([light_col.name, False, light_col, lights])
        elif (
            light_col.vlmSettings.light_mode == "group"
        ):  # Lightmap of a group of lights
            light_scenarios.append([light_col.name, True, light_col, lights])
        elif (
            light_col.vlmSettings.light_mode == "split"
        ):  # Lightmaps for multiple VPX lights
            for vpx_lights in {
                tuple(sorted(set(l.vlmSettings.vpx_object.split(";")))) for l in lights
            }:
                light_group = [
                    l
                    for l in lights
                    if tuple(sorted(set(l.vlmSettings.vpx_object.split(";"))))
                    == vpx_lights
                ]
                name = f"{light_col.name}-{vpx_lights[0]}"
                light_scenarios.append([name, True, light_col, light_group])
    # Sort by scenario name, starting by scenarios with custom world
    return sorted(
        light_scenarios,
        key=lambda scenario: (
            f"0{scenario[0]}" if scenario[2].vlmSettings.world else f"1{scenario[0]}"
        ),
    )


def get_n_lightings(context):
    return len(get_lightings(context))


def get_n_render_groups(context):
    n = 0
    bake_col = vlm_collections.get_collection(
        context.scene.collection, "VLM.Bake", create=False
    )
    if bake_col is not None:
        for obj in bake_col.all_objects:
            n = max(n, obj.vlmSettings.render_group + 1)
    return n


def render_mask(context, width, height, target_image, view_matrix, projection_matrix):
    """Uses Blender's internal renderer to render the active scene as an opacity mask
    to the given image (not saved)
    """
    offscreen = gpu.types.GPUOffScreen(width, height)
    area = next((a for a in context.screen.areas if a.type == "VIEW_3D"), None)
    space = area.spaces.active
    state = [
        space.overlay.show_floor,
        space.overlay.show_overlays,
        space.shading.background_type,
        space.shading.background_color,
        space.shading.light,
        space.shading.color_type,
        space.shading.single_color,
        space.shading.type,
        space.shading.render_pass,
    ]
    space.overlay.show_floor = False
    space.overlay.show_overlays = False
    space.shading.background_type = "VIEWPORT"
    space.shading.background_color = (0, 0, 0)
    space.shading.light = "FLAT"
    space.shading.color_type = "SINGLE"
    space.shading.single_color = (1, 0, 0)
    space.shading.type = "SOLID"
    with offscreen.bind():
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=(0.0, 0.0, 0.0, 0.0))
        offscreen.draw_view3d(
            context.scene,
            context.view_layer,
            space,
            area.regions[-1],
            view_matrix,
            projection_matrix,
            do_color_management=False,
        )
        vert_out = gpu.types.GPUStageInterfaceInfo("vlm_translucency_iface")
        vert_out.smooth("VEC2", "uvInterp")

        shader_info = gpu.types.GPUShaderCreateInfo()
        shader_info.sampler(0, "FLOAT_2D", "image")
        shader_info.vertex_in(0, "VEC2", "position")
        shader_info.vertex_in(1, "VEC2", "uv")
        shader_info.vertex_out(vert_out)
        shader_info.fragment_out(0, "VEC4", "FragColor")
        shader_info.vertex_source(
            "void main(){  uvInterp = uv;  gl_Position = vec4(position, 0.0, 1.0);}"
        )
        shader_info.fragment_source(
            "void main()"
            "{"
            "  vec4 t = texture(image, uvInterp);"
            "  FragColor = vec4(0.0, 0.0, 0.0, 2.1 * t.r);"
            "}"
        )
        bw_shader = gpu.shader.create_from_info(shader_info)
        del vert_out
        del shader_info
        bw_shader.bind()
        bw_shader.uniform_sampler("image", offscreen.texture_color)
        batch_for_shader(
            bw_shader,
            "TRI_FAN",
            {
                "position": ((-1, -1), (1, -1), (1, 1), (-1, 1)),
                "uv": ((0, 0), (1, 0), (1, 1), (0, 1)),
            },
        ).draw(bw_shader)
        buffer = gpu.state.active_framebuffer_get().read_color(
            0, 0, width, height, 4, 0, "UBYTE"
        )
    offscreen.free()
    space.overlay.show_floor = state[0]
    space.overlay.show_overlays = state[1]
    space.shading.background_type = state[2]
    space.shading.background_color = state[3]
    space.shading.light = state[4]
    if state[5] != "":
        space.shading.color_type = state[5]
    space.shading.single_color = state[6]
    space.shading.type = state[7]

    target_image.scale(width, height)
    buffer.dimensions = width * height * 4
    target_image.pixels = [v / 255 for v in buffer]


def render_blueprint(context, height, is_solid):
    image_name = "blueprint"
    playfield_width = context.scene.vlmSettings.playfield_width * (2.54 / 100.0)
    playfield_height = context.scene.vlmSettings.playfield_height * (2.54 / 100.0)
    view_matrix = mathutils.Matrix.LocRotScale(
        mathutils.Vector((-1.0, 1.0, 0)),
        None,
        mathutils.Vector((2.0 / playfield_width, 2.0 / playfield_height, 0.1)),
    )
    projection_matrix = mathutils.Matrix.OrthoProjection("XY", 4)
    width = int(height * playfield_width / playfield_height)
    offscreen = gpu.types.GPUOffScreen(width, height)
    area = next((a for a in context.screen.areas if a.type == "VIEW_3D"), None)
    space = area.spaces.active
    state = [
        space.overlay.show_floor,
        space.overlay.show_overlays,
        space.shading.background_type,
        space.shading.background_color,
        space.shading.light,
        space.shading.color_type,
        space.shading.single_color,
        space.shading.type,
        space.shading.render_pass,
        # show_xray,
        # show_xray_wireframe
    ]
    space.overlay.show_floor = False
    space.overlay.show_overlays = False
    space.shading.background_type = "VIEWPORT"
    space.shading.background_color = (1, 1, 1)
    space.shading.light = "FLAT"
    space.shading.color_type = "SINGLE"
    space.shading.single_color = (0, 0, 0)
    # space.shading.show_xray = True
    # space.shading.show_xray_wireframe = True
    if is_solid:
        space.shading.type = "SOLID"
    else:
        space.shading.type = "WIREFRAME"
    with offscreen.bind():
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=(0.0, 0.0, 0.0, 0.0))
        offscreen.draw_view3d(
            context.scene,
            context.view_layer,
            space,
            area.regions[-1],
            view_matrix,
            projection_matrix,
            do_color_management=False,
        )
        buffer = fb.read_color(0, 0, width, height, 4, 0, "UBYTE")
    offscreen.free()
    space.shading.type = state[7]
    space.overlay.show_floor = state[0]
    space.overlay.show_overlays = state[1]
    space.shading.background_type = state[2]
    space.shading.background_color = state[3]
    space.shading.light = state[4]
    if state[5] != "":
        space.shading.color_type = state[5]
    space.shading.single_color = state[6]
    # space.shading.show_xray = state[8]
    # space.shading.show_xray_wireframe = state[9]

    if image_name not in bpy.data.images:
        bpy.data.images.new(image_name, width, height)
    image = bpy.data.images[image_name]
    image.scale(width, height)

    buffer.dimensions = width * height * 4
    image.pixels = [v / 255 for v in buffer]
