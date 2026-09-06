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

import math
import os
import re
import time

import bpy
import mathutils
from mathutils import Vector
from PIL import Image  # External dependency

from . import vlm_collections, vlm_utils

logger = vlm_utils.logger


def project_point(proj, p):
    p1 = proj @ Vector(
        (p.x, p.y, p.z, 1)
    )  # projected coordinates (range [-1, 1]x[-1, 1])
    if p1.w <= 0:
        return Vector((1, 1))
    return Vector(
        ((1 + p1.x / p1.w) / 2, (1 - p1.y / p1.w) / 2)
    )  # pixel coordinates (range [0, 1]x[0, 1])


def get_light_influence_radius(light):
    """Evaluate the radius of influence of the given object (light or emissive mesh)
    If evaluation fails, return (None, None) otherwise, returns (center, radius)
    Computed based on mesures on real renders, per radius, for 1/10/100/1000 energy
    """
    if not light.vlmSettings.enable_aoi:
        return (None, None)
    if light.type == "LIGHT":
        emission_strength = 0
        has_emission = False
        if getattr(light.data, "node_tree", None):
            for n in [
                n
                for n in light.data.node_tree.nodes
                if n.bl_idname == "ShaderNodeEmission"
            ]:
                if n.inputs["Strength"].is_linked:
                    return (None, None)  # Strength is not a constant (Unsupported)
                has_emission = True
                emission_strength += n.inputs["Strength"].default_value
        if not has_emission:
            emission_strength = 1
        if light.data.type == "POINT" or light.data.type == "SPOT":
            radius = light.data.shadow_soft_size
            power = emission_strength * light.data.energy
            threshold = vlm_utils.get_lm_threshold()
            aoi_radius = math.sqrt(0.0254 * power / threshold)
            return (light.matrix_world @ mathutils.Vector((0, 0, 0)), aoi_radius)
    elif light.type == "MESH" or light.type == "CURVE":
        mesh_aois = {
            0.01: [0.240, 0.252, 0.409, 0.625],
            0.05: [0.613, 1.202, 2.223, 4.530],
            0.10: [0.961, 1.790, 3.436, 6.140],
        }
        emission = radius = 0
        for mat in light.data.materials:
            for n in [
                n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeEmission"
            ]:
                if n.inputs["Strength"].is_linked:
                    return (None, None)  # Strength is not a constant (Unsupported)
                emission += n.inputs["Strength"].default_value
        if emission > 0:
            p = math.log10(emission)
            if p < 3:
                i = math.floor(p)
                a = p - i
                center = mathutils.Vector((0, 0, 0))
                for corner in light.bound_box:
                    center = center + light.matrix_world @ mathutils.Vector(corner)
                center = center * (1.0 / len(light.bound_box))
                for corner in light.bound_box:
                    l = (light.matrix_world @ mathutils.Vector(corner) - center).length
                    radius = max(radius, l)
                if radius <= 0.01:
                    r = 0.01
                elif radius <= 0.05:
                    r = 0.05
                else:
                    r = 0.10
                aoi_radius = (1 - a) * mesh_aois[r][i] + a * mesh_aois[r][i + 1]
                # logger.info(f'M {light.name:>20} {radius} {r} {i} {a} => {aoi_radius}')
                return (center, aoi_radius)
    return (None, None)


def get_light_influence(scene, depsgraph, camera, light, group_mask):
    """Compute area of influence of the given light
    If a group mask is provided, the AOI is filtered against it
    The implementation use a 2D ellipsoid influence bound computed by projecting a 3D sphere bound
    """
    if not group_mask:
        w = scene.render.resolution_x
        h = scene.render.resolution_y
        mask = None
    else:
        w, h, mask = group_mask

    center, radius = get_light_influence_radius(light)
    if center is None:
        return (0, 1, 0, 1)

    modelview_matrix = camera.matrix_world.inverted()
    projection_matrix = camera.calc_matrix_camera(
        depsgraph,
        x=scene.render.resolution_x,
        y=scene.render.resolution_y,
        scale_x=scene.render.pixel_aspect_x,
        scale_y=scene.render.pixel_aspect_y,
    )
    proj = projection_matrix @ modelview_matrix

    aoi = (
        max(0, project_point(proj, center + Vector((-radius, 0, 0))).x),
        min(1, project_point(proj, center + Vector((radius, 0, 0))).x),
        max(
            0,
            project_point(
                proj, center + camera.rotation_quaternion @ Vector((0, radius, 0))
            ).y,
        ),
        min(
            1,
            project_point(
                proj, center + camera.rotation_quaternion @ Vector((0, -radius, 0))
            ).y,
        ),
    )

    if aoi[1] <= aoi[0] or aoi[3] <= aoi[2]:
        return None

    if (
        not mask
    ):  # No mask, just return the bounds of the area of influence of the light
        return aoi

    min_x = min(w - 1, max(0, int(math.floor(aoi[0] * (w - 1)))))
    max_x = min(w - 1, max(0, int(math.ceil(aoi[1] * (w - 1)))))
    min_y = min(h - 1, max(0, int(math.floor(aoi[2] * (h - 1)))))
    max_y = min(h - 1, max(0, int(math.ceil(aoi[3] * (h - 1)))))
    light_center = project_point(proj, center)
    light_center.x *= w - 1
    light_center.y *= h - 1
    alpha_y = (max_y - min_y) / (max_x - min_x)
    max_r2 = (max_x - min_x) * (max_x - min_x) / 4
    opt_min_x, opt_max_x, opt_min_y, opt_max_y = (w - 1, 0, h - 1, 0)
    influenced = False
    for y in range(min_y, max_y + 1):
        py = (y + 0.5 - light_center.y) * alpha_y
        py2 = py * py
        for x in range(min_x, max_x + 1):
            px = x + 0.5 - light_center.x
            if (
                px * px + py2 < max_r2 and mask[x + y * w] > 0
            ):  # inside the influence elipsoid, with an influenced object
                influenced = True
                opt_min_x, opt_max_x, opt_min_y, opt_max_y = (
                    min(x, opt_min_x),
                    max(x, opt_max_x),
                    min(y, opt_min_y),
                    max(y, opt_max_y),
                )
    if influenced and opt_min_x < opt_max_x and opt_min_y < opt_max_y:
        return (
            float(opt_min_x) / (w - 1),
            float(opt_max_x) / (w - 1),
            float(opt_min_y) / (h - 1),
            float(opt_max_y) / (h - 1),
        )
    else:
        return None


def check_min_render_size(scene):
    w = scene.render.border_max_x - scene.render.border_min_x
    if int(w * scene.render.resolution_x) < 1:
        return False
    h = scene.render.border_max_y - scene.render.border_min_y
    if int(h * scene.render.resolution_y) < 1:
        return False
    return True


def get_node_socket(sockets, socket_name, fallback_index=0):
    """Return a node socket by name, falling back to index for API compatibility."""
    socket = sockets.get(socket_name)
    if socket is not None:
        return socket
    if len(sockets) > fallback_index:
        return sockets[fallback_index]
    raise KeyError(
        f"Socket '{socket_name}' not found and collection has no fallback index {fallback_index}"
    )


def get_output_file_slot(node, slot_name="Image"):
    """Return the first writable file-output slot across Blender API variants,
    creating one if the node doesn't have one yet.

    Blender 5.x replaced CompositorNodeOutputFile's file_slots/layer_slots/slots
    collections with a dynamic-socket file_output_items collection: creating an
    item is what creates the node's real (linkable) input socket -- a fresh node
    otherwise only exposes a placeholder NodeSocketVirtual, and linking into that
    placeholder from Python produces a dead link (NodeLink.is_valid == False)
    rather than extending it the way the node editor UI does when a wire is
    dragged onto it. See get_output_file_input_socket() for the socket side of
    this.

    The node also defaults to Multi-Layer EXR media type, which packs every item
    into ONE file as prefixed sub-channels (e.g. "Image.R" instead of "R").
    Blender's own image loader can no longer read that back on this Blender
    version (Image.source lost its MULTILAYER value in 5.0), so force IMAGE
    media type, which makes each item save as its own ordinary flat file that
    round-trips through bpy.data.images.load() correctly.
    """
    slot_collections = []
    for attr_name in ("file_slots", "layer_slots", "slots"):
        slots = getattr(node, attr_name, None)
        if slots is not None:
            slot_collections.append(slots)

    for slots in slot_collections:
        if len(slots) == 0 and hasattr(slots, "new"):
            try:
                slots.new(slot_name)
            except TypeError:
                # Some slot collections use a no-argument constructor.
                slots.new()
        if len(slots) > 0:
            return slots[0]

    items = getattr(node, "file_output_items", None)
    if items is not None:
        if hasattr(node, "format") and hasattr(node.format, "media_type"):
            node.format.media_type = "IMAGE"
        if len(items) > 0:
            return items[0]
        return items.new(name=slot_name, socket_type="RGBA")

    return None


def get_output_file_input_socket(node, slot_name="Image"):
    """Return the linkable input socket for a File Output node's (only) slot,
    creating the underlying slot/item first if needed. Use this instead of
    indexing node.inputs directly -- on Blender 5.x the node starts with only a
    non-linkable placeholder socket until get_output_file_slot() creates a real
    one (see its docstring).
    """
    get_output_file_slot(node, slot_name)
    if getattr(node, "file_output_items", None) is not None:
        return node.inputs[0]  # the item get_output_file_slot() just ensured exists
    return get_node_socket(node.inputs, slot_name)


def configure_output_file_slot(node, path):
    """Configure output filename on File Output node for this Blender version."""
    slot = get_output_file_slot(node)
    if slot is not None:
        if hasattr(slot, "path"):
            slot.path = path
            if hasattr(slot, "use_node_format"):
                slot.use_node_format = True
            return True
        if hasattr(slot, "name"):
            # Blender 5.x file_output_items (media_type=IMAGE, forced above in
            # get_output_file_slot): the final filename is
            # "{node.file_name}{item.name}{format extension}", so route the
            # full requested filename through the item name and keep the
            # node-level prefix empty to match it exactly.
            if hasattr(node, "file_name"):
                node.file_name = ""
            slot.name = path
            return True
    if hasattr(node, "file_name"):
        node.file_name = path
        return True
    logger.warning(
        f"Could not configure file output slot on node '{node.bl_idname}'. Render output filename may use Blender defaults."
    )
    return False


def configure_output_file_directory(node, path):
    """Configure output directory on File Output node for this Blender version."""
    if hasattr(node, "base_path"):
        node.base_path = path
        return True
    if hasattr(node, "directory"):
        node.directory = path
        return True
    logger.warning(f"Could not configure output directory on node '{node.bl_idname}'.")
    return False


def supports_output_file_node_api(node):
    """Return whether this Blender build exposes the APIs used by batch output."""
    has_directory = hasattr(node, "base_path") or hasattr(node, "directory")
    has_name_target = get_output_file_slot(node) is not None or hasattr(
        node, "file_name"
    )
    if not has_directory or not has_name_target:
        prop_ids = [p.identifier for p in node.bl_rna.properties if p.identifier]
        logger.warning(
            ". CompositorNodeOutputFile compatibility dump: "
            f"has_directory={has_directory}, has_name_target={has_name_target}, "
            f"properties={sorted(prop_ids)}"
        )
    return has_directory and has_name_target


def ensure_render_file_exists(render_path, scene, render_step_label, recover=True):
    """Ensure an expected render file exists; try saving Render Result as fallback."""
    resolved = vlm_utils.resolve_existing_render_path(render_path)
    if os.path.exists(bpy.path.abspath(resolved)):
        return resolved

    if not recover:
        raise RuntimeError(
            f"Expected render output file is missing after {render_step_label}: {render_path}"
        )

    render_result = bpy.data.images.get("Render Result")
    if render_result is not None:
        abs_render_path = bpy.path.abspath(render_path)
        os.makedirs(os.path.dirname(abs_render_path), exist_ok=True)
        try:
            render_result.save_render(abs_render_path, scene=scene)
            resolved = vlm_utils.resolve_existing_render_path(render_path)
            if os.path.exists(bpy.path.abspath(resolved)):
                logger.warning(
                    f". Missing output after {render_step_label}; recovered by saving Render Result to {resolved}"
                )
                return resolved
        except Exception as ex:
            logger.warning(
                f". Could not recover missing output after {render_step_label} by saving Render Result: {ex}"
            )

        # Some Blender builds reject save_render for Render Result in specific mode combinations.
        try:
            render_result.save(filepath=abs_render_path)
            resolved = vlm_utils.resolve_existing_render_path(render_path)
            if os.path.exists(bpy.path.abspath(resolved)):
                logger.warning(
                    f". Missing output after {render_step_label}; recovered by direct image save to {resolved}"
                )
                return resolved
        except Exception as ex:
            logger.warning(
                f". Direct Render Result save also failed after {render_step_label}: {ex}"
            )

    raise RuntimeError(
        f"Expected render output file is missing after {render_step_label}: {render_path}"
    )


def setup_light_scenario(scene, depsgraph, camera, scenario, group_mask, render_col):
    """Apply a light scenario for rendering, returning the previous state and a lambda to restore it"""
    name, is_lightmap, light_col, lights = scenario
    prev_world = scene.world
    if is_lightmap:
        scene.render.use_border = True
        scene.world = light_col.vlmSettings.world
        scene.render.image_settings.color_mode = "RGB"
        if light_col.vlmSettings.world:
            scene.render.border_min_x = 0
            scene.render.border_max_x = 1
            scene.render.border_min_y = 0
            scene.render.border_max_y = 1
        else:
            influence = None
            for light in lights:
                light_influence = get_light_influence(
                    scene, depsgraph, camera, light, group_mask
                )
                if light_influence:
                    if influence:
                        min_x, max_x, min_y, max_y = influence
                        min_x2, max_x2, min_y2, max_y2 = light_influence
                        influence = (
                            min(min_x, min_x2),
                            max(max_x, max_x2),
                            min(min_y, min_y2),
                            max(max_y, max_y2),
                        )
                    else:
                        influence = light_influence
            if not influence:
                return None, None
            min_x, max_x, min_y, max_y = influence
            scene.render.border_min_x = min_x
            scene.render.border_max_x = max_x
            scene.render.border_min_y = 1 - max_y
            scene.render.border_max_y = 1 - min_y
            logger.info(
                f". light scenario '{name}' influence area computed to: {influence}"
            )
            if not check_min_render_size(scene):
                logger.info(
                    f". light scenario '{name}' has no render region, skipping (influence area: {influence})"
                )
                return None, None
        if vlm_utils.is_rgb_led(lights):
            colored_lights = [o for o in lights if o.type == "LIGHT"]
            prev_colors = [o.data.color for o in colored_lights]
            for o in colored_lights:
                o.data.color = (1.0, 1.0, 1.0)
            initial_state = (2, lights, colored_lights, prev_colors)
        else:
            initial_state = (1, lights)
    else:
        scene.render.use_border = False
        scene.world = light_col.vlmSettings.world
        scene.render.image_settings.color_mode = "RGBA"
        initial_state = (0, lights)
    for light in lights:
        render_col.objects.link(light)
    return initial_state, lambda initial_state: restore_light_setup(
        initial_state, render_col, lights, scene, prev_world
    )


def restore_light_setup(initial_state, render_col, lights, scene, prev_world):
    """Restore state after setting up a light scenario for rendering"""
    scene.world = prev_world
    for light in lights:
        render_col.objects.unlink(light)
    if initial_state[0] == 2:  # RGB led, restore colors
        for obj, color in zip(initial_state[2], initial_state[3]):
            obj.data.color = color


def render_all_groups(op, context):
    """Render all render groups for all lighting situations"""
    if context.blend_data.filepath == "":
        op.report({"ERROR"}, "You must save your project before rendering")
        return {"CANCELLED"}

    bake_col = vlm_collections.get_collection(
        context.scene.collection, "VLM.Bake", create=False
    )
    if not bake_col:
        op.report({"ERROR"}, "No 'VLM.Bake' collection to process")
        return {"CANCELLED"}

    light_col = vlm_collections.get_collection(
        context.scene.collection, "VLM.Lights", create=False
    )
    if not light_col:
        op.report({"ERROR"}, "No 'VLM.Lights' collection to process")
        return {"CANCELLED"}

    camera_object = context.scene.camera
    if not camera_object:
        op.report({"ERROR"}, "Bake camera is missing")
        return {"CANCELLED"}

    vlm_utils.sanitize_unassigned_image_nodes()
    logger.info(". VLM render compatibility patch active: missing-image sanitizer v2")
    converted_missing_images = vlm_utils.sanitize_missing_file_images(
        validate_packed=True
    )
    if converted_missing_images == 0:
        logger.info(". No missing path-based images detected before render start")
    vlm_utils.log_missing_file_images()

    start_time = time.time()
    bakepath = vlm_utils.get_bakepath(context, type="RENDERS")
    vlm_utils.mkpath(bakepath)
    opt_render_width, opt_render_height = vlm_utils.get_render_size(context)
    opt_ar = opt_render_width / opt_render_height
    if context.scene.vlmSettings.max_lighting == 0:
        max_scenarios_in_batch = 1024
    else:
        max_scenarios_in_batch = int(
            context.scene.vlmSettings.max_lighting * 4096 / opt_render_height
        )
    opt_force_render = False  # Force rendering even if cache is available
    n_render_groups = vlm_utils.get_n_render_groups(context)
    light_scenarios = vlm_utils.get_lightings(context)
    bake_info_group = bpy.data.node_groups.get("VLM.BakeInfo")
    # Whether batch rendering is usable is decided at runtime below via
    # supports_output_file_node_api() (a cheap probe against a throwaway node)
    # and, per group, by verifying the files it claims to have written are
    # actually readable back (this flips batch_output_unreliable to True and
    # falls back to legacy per-scenario rendering for the rest of the bake) --
    # rather than by a hardcoded Blender version cutoff, which breaks as soon
    # as a Blender build fixes or re-breaks the underlying compositor API.
    batch_output_unreliable = False

    denoise_prefilter = context.scene.vlmSettings.denoise_prefilter
    denoise_prefilter = {
        "None": "NONE",
        "Fast": "FAST",
        "Accurate": "ACCURATE",
    }.get(denoise_prefilter, denoise_prefilter)

    # Create temp render scene, using the user render settings setup
    scene = bpy.data.scenes.new("VLM.Tmp Render Scene")
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    for prop in context.scene.render.bl_rna.properties:
        if not prop.is_readonly and prop.identifier not in {"rna_type", ""}:
            setattr(
                scene.render,
                prop.identifier,
                getattr(context.scene.render, prop.identifier),
            )
    for prop in context.scene.cycles.bl_rna.properties:
        if not prop.is_readonly and prop.identifier not in {"rna_type", "denoiser", ""}:
            setattr(
                scene.cycles,
                prop.identifier,
                getattr(context.scene.cycles, prop.identifier),
            )
    scene.render.engine = "CYCLES"
    scene.render.use_border = False
    scene.render.use_crop_to_border = False
    scene.render.resolution_x = opt_render_width
    scene.render.resolution_y = opt_render_height
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_layers[0].use_pass_z = False
    if hasattr(scene, "node_tree"):
        scene.use_nodes = False

    # Setup the scene with all the bake objects with indirect render influence
    indirect_col = bpy.data.collections.new("Indirect")
    render_col = bpy.data.collections.new("Render")
    scene.collection.children.link(indirect_col)
    scene.collection.children.link(render_col)
    vlm_collections.find_layer_collection(
        vlm_collections.get_synced_layer_collection_root(context, scene), indirect_col
    ).indirect_only = True
    for obj in bake_col.all_objects:
        if not obj.vlmSettings.hide_from_others:
            indirect_col.objects.link(obj)

    # Load the group masks to filter out the obviously non influenced scenarios
    mask_path = vlm_utils.get_bakepath(context, type="MASKS")
    group_masks = []
    for i in range(n_render_groups):
        im = Image.open(
            bpy.path.abspath(f"{mask_path}Mask - Group {i} (Padded LD).png")
        )
        group_masks.append((im.size[0], im.size[1], im.tobytes("raw", "L")))

    # Prepare and report stats
    n_lighting_situations = len(light_scenarios)
    n_render_performed = n_skipped = n_existing = 0
    n_bake_objects = len(
        [obj for obj in bake_col.all_objects if obj.vlmSettings.use_bake]
    )
    n_total_render = (n_render_groups + n_bake_objects) * n_lighting_situations + (
        n_bake_objects * 2
    )
    logger.info(
        f"\nEvaluating {n_total_render} renders ({n_render_groups} render groups and {n_bake_objects} bakes for {n_lighting_situations} lighting situations, {n_bake_objects * 2} normal & albedo maps)"
    )

    # Perform the actual rendering of all the passes
    if bake_info_group:
        bake_info_group.nodes["IsBake"].outputs["Value"].default_value = 1.0
    for group_index, group_mask in enumerate(group_masks):
        is_already_done = True
        for scenario in light_scenarios:
            name, is_lightmap, light_col, lights = scenario
            render_path = f"{bakepath}{name} - Group {group_index}.exr"
            if opt_force_render or not os.path.exists(bpy.path.abspath(render_path)):
                is_already_done = False
                break
        if is_already_done:
            logger.info(
                f". Skipping group {group_index} since all scenarios are already rendered and cached"
            )
            n_existing += len(light_scenarios)
            continue

        objects = [
            obj
            for obj in bake_col.all_objects
            if obj.vlmSettings.render_group == group_index
            and not obj.vlmSettings.use_bake
        ]
        n_objects = len(objects)
        for obj in objects:
            if not obj.vlmSettings.hide_from_others:
                indirect_col.objects.unlink(obj)
            if obj.vlmSettings.bake_mask:
                render_col.objects.link(obj.vlmSettings.bake_mask)
            render_col.objects.link(obj)

        #########
        # Blender 3.2+ batch light pass rendering
        #
        # In Blender 3.2, we can render multiple lights at once and save there data separately using light groups for way faster rendering.
        # This needs to use the compositor to performs denoising and save to split file outputs.
        logger.info(
            f"\n. Processing batch render for group #{group_index + 1}/{n_render_groups}"
        )
        if batch_output_unreliable:
            scenarios_to_process = None
        elif (
            max_scenarios_in_batch <= 1
        ):  # do not use batch rendering if doing a single scenario since it would be less efficient due to the compositor denoising
            scenarios_to_process = None
        else:
            scenarios_to_process = []
            for scenario in light_scenarios:
                name, is_lightmap, light_col, lights = scenario
                if not is_lightmap or light_col.vlmSettings.world:
                    scenario_influence = (0, 1, 0, 1)
                else:
                    scenario_influence = None
                    for light in lights:
                        light_influence = get_light_influence(
                            scene,
                            context.view_layer.depsgraph,
                            camera_object,
                            light,
                            group_mask,
                        )
                        if light_influence:
                            if scenario_influence:
                                min_x, max_x, min_y, max_y = scenario_influence
                                min_x2, max_x2, min_y2, max_y2 = light_influence
                                scenario_influence = (
                                    min(min_x, min_x2),
                                    max(max_x, max_x2),
                                    min(min_y, min_y2),
                                    max(max_y, max_y2),
                                )
                            else:
                                scenario_influence = light_influence
                if scenario_influence:
                    scenarios_to_process.append((scenario, scenario_influence))

            # Blender compositor Output File node API changed significantly in 5.x.
            # If required properties are missing, fall back to the legacy per-scenario render path.
            if scenarios_to_process:
                comp_tree = vlm_utils.get_or_create_compositing_tree(scene)
                test_node = comp_tree.nodes.new("CompositorNodeOutputFile")
                if not supports_output_file_node_api(test_node):
                    logger.warning(
                        ". Batch light-pass rendering is unavailable on this Blender build (File Output node is missing expected slot/base_path APIs). Falling back to per-scenario rendering for compatibility."
                    )
                    scenarios_to_process = None
                comp_tree.nodes.remove(test_node)
        while scenarios_to_process:
            prev_world = scene.world
            render_world = None
            n_scenarios = 0
            scene.view_layers[0].cycles.denoising_store_passes = True
            scene.render.use_file_extension = False
            # Re-enable compositing for this batch pass -- a prior pass (or the
            # legacy per-scenario path) may have turned it off, see the
            # use_compositing = False cleanup below.
            scene.render.use_compositing = True

            comp_tree = vlm_utils.get_or_create_compositing_tree(scene)
            nodes = comp_tree.nodes
            links = comp_tree.links
            nodes.clear()
            links.clear()
            rl = nodes.new("CompositorNodeRLayers")
            rl.scene = scene
            rl.location.x = -200
            dec = max_scenarios_in_batch / 2.0
            batch = []
            influence = None
            remaining_scenarios = []
            scenarios_to_select = scenarios_to_process.copy()

            def sortByInfluenceArea(x):
                scenario, scenario_influence = x
                min_x, max_x, min_y, max_y = scenario_influence
                return (max_x - min_x) * (max_y - min_y)

            scenarios_to_select.sort(
                key=sortByInfluenceArea
            )  # Start with the smaller scenarios (to optimize render area size, since smaller have possiblities to be grouped together)
            while len(batch) < max_scenarios_in_batch and scenarios_to_select:
                scenario, scenario_influence = scenarios_to_select.pop(0)
                name, is_lightmap, light_col, lights = scenario
                # Light pass does not work with emitter meshes (consider the scenario as processed for the batch since it will be processed later)
                if next((l for l in lights if l.type != "LIGHT"), None):
                    continue
                # One world bake maximum per batch
                if light_col.vlmSettings.world != None:
                    if render_world is None:
                        render_world = light_col.vlmSettings.world
                        render_world.lightgroup = name
                    else:
                        remaining_scenarios.append(scenario)
                        continue
                # Do not re-render existing cached renders
                render_path = f"{bakepath}{name} - Group {group_index}.exr"
                if not opt_force_render and os.path.exists(
                    bpy.path.abspath(render_path)
                ):
                    logger.info(
                        f". Skipping scenario {name} for group {group_index} since it is already rendered and cached"
                    )
                    n_existing += 1
                    continue
                # Only render if the scenario influence the objects in the group
                if not scenario_influence:
                    # Reported during normal render
                    # logger.info(f'. Skipping scenario {name} since it is not influencing group {group_index}')
                    # n_skipped += 1
                    continue

                # Compute Overall scenario influence
                if influence:
                    min_x, max_x, min_y, max_y = influence
                    min_x2, max_x2, min_y2, max_y2 = scenario_influence
                    influence = (
                        min(min_x, min_x2),
                        max(max_x, max_x2),
                        min(min_y, min_y2),
                        max(max_y, max_y2),
                    )
                else:
                    influence = scenario_influence

                # Append scenario to render scene and batch
                scene.view_layers[0].lightgroups.add(name=name.replace(".", "_"))
                initial_state = (0, None)
                if vlm_utils.is_rgb_led(lights):
                    colored_lights = [o for o in lights if o.type == "LIGHT"]
                    prev_colors = [o.data.color for o in colored_lights]
                    for o in colored_lights:
                        o.data.color = (1.0, 1.0, 1.0)
                    initial_state = (1, zip(colored_lights, prev_colors))
                for light in lights:
                    light.lightgroup = name.replace(".", "_")
                    render_col.objects.link(light)
                denoise = nodes.new("CompositorNodeDenoise")
                vlm_utils.set_node_option(
                    denoise, "prefilter", denoise_prefilter, input_name="Prefilter"
                )
                denoise.location.x = 200
                denoise.location.y = -(i - dec) * 200
                links.new(rl.outputs["Denoising Normal"], denoise.inputs["Normal"])
                links.new(rl.outputs["Denoising Albedo"], denoise.inputs["Albedo"])
                out = nodes.new("CompositorNodeOutputFile")
                out.location.x = 600
                out.location.y = -(i - dec) * 200
                out_input = get_output_file_input_socket(out)
                if is_lightmap:
                    links.new(denoise.outputs["Image"], out_input)
                else:
                    alpha = nodes.new("CompositorNodeSetAlpha")
                    alpha.location.x = 400
                    alpha.location.y = -(i - dec) * 200
                    links.new(denoise.outputs["Image"], alpha.inputs["Image"])
                    links.new(rl.outputs["Alpha"], alpha.inputs["Alpha"])
                    links.new(alpha.outputs["Image"], out_input)
                batch.append(
                    (scenario, denoise, out, initial_state, scenario_influence)
                )

                # Sort remaining scenarios to priorize the ones that will lead to the smaller render area, or if the result is the same area, choose the smallest ones
                def sortkey(x):
                    scenario, scenario_influence = x
                    min_x, max_x, min_y, max_y = influence
                    min_x2, max_x2, min_y2, max_y2 = scenario_influence
                    min_x3, max_x3, min_y3, max_y3 = (
                        min(min_x, min_x2),
                        max(max_x, max_x2),
                        min(min_y, min_y2),
                        max(max_y, max_y2),
                    )
                    return (max_x3 - min_x3) * (max_y3 - min_y3) * 100 - (
                        max_x2 - min_x2
                    ) * (max_y2 - min_y2)

                scenarios_to_select.sort(key=sortkey)

            remaining_scenarios.extend(scenarios_to_select)
            if not batch:
                scenarios_to_process = remaining_scenarios
                continue

            scene.world = render_world

            for scenario, denoise, out, initial_state, scenario_influence in batch:
                name, is_lightmap, light_col, lights = scenario
                links.new(
                    rl.outputs[f"Combined_{name.replace('.', '_')}"], denoise.inputs[0]
                )
                configure_output_file_directory(out, f"{bakepath}")
                configure_output_file_slot(out, f"{name} - Group {group_index}.exr")
                vlm_utils.set_enum_option(
                    out.format,
                    "file_format",
                    ("OPEN_EXR", "OPEN_EXR_MULTILAYER"),
                    context="batch output file format",
                )
                out.format.color_mode = "RGB" if is_lightmap else "RGBA"
                vlm_utils.set_enum_option(
                    out.format,
                    "exr_codec",
                    ("ZIP", "DWAA", "NONE"),
                    context="batch output EXR codec",
                )  # Lossless compression on ZIP
                vlm_utils.set_enum_option(
                    out.format,
                    "color_depth",
                    ("16", "32"),
                    context="batch output color depth",
                )
                logger.info(
                    f". Scenario {name} selected, render area: {scenario_influence}"
                )

            elapsed = time.time() - start_time
            msg = f". Rendering group #{group_index + 1}/{n_render_groups} ({n_objects} objects) for {len(batch)} lighting scenarios (render area: {(influence[1] - influence[0]) * (influence[3] - influence[2]):5.2%} {influence}). Progress is {((n_skipped + n_render_performed + n_existing) / n_total_render):5.2%}, elapsed: {vlm_utils.format_time(elapsed)}"
            if elapsed > 0 and n_render_performed > 0:
                elapsed_per_render = elapsed / n_render_performed
                remaining_render = n_total_render - (
                    n_skipped + n_render_performed + n_existing
                )
                msg = f"{msg}, remaining: {vlm_utils.format_time(remaining_render * elapsed_per_render)} for {remaining_render} renders"
            logger.info(msg)

            # Setup AOI
            if influence != (0, 1, 0, 1):
                min_x, max_x, min_y, max_y = influence
                scene.render.use_border = True
                scene.render.border_min_x = min_x
                scene.render.border_max_x = max_x
                scene.render.border_min_y = 1 - max_y
                scene.render.border_max_y = 1 - min_y
            else:
                scene.render.use_border = False

            vlm_utils.sanitize_missing_file_images()
            bpy.ops.render.render(write_still=False, scene=scene.name)
            n_render_performed += len(batch)

            # Rename files since blender will append a render index number to the filename
            for file in os.listdir(bpy.path.abspath(f"{bakepath}")):
                out_name = None
                match = re.fullmatch(r"(.*\.exr)\d\d\d\d", file)
                if match:
                    out_name = match[1]
                else:
                    match = re.fullmatch(r"(.*\.exr)\d\d\d\d\.exr", file)
                    if match:
                        out_name = match[1]
                if out_name:
                    outRenderFileName = bpy.path.abspath(f"{bakepath}{out_name}")
                    if os.path.exists(outRenderFileName):
                        os.remove(outRenderFileName)
                    os.rename(bpy.path.abspath(f"{bakepath}{file}"), outRenderFileName)

            missing_batch_outputs = []
            for scenario, denoise, out, initial_state, scenario_influence in batch:
                name, is_lightmap, light_col, lights = scenario
                try:
                    ensure_render_file_exists(
                        f"{bakepath}{name} - Group {group_index}.exr",
                        scene,
                        f"batch group {group_index} scenario {name}",
                        recover=False,
                    )
                except RuntimeError:
                    missing_batch_outputs.append(name)

            if missing_batch_outputs:
                logger.warning(
                    f". Batch output node did not write {len(missing_batch_outputs)} file(s) for group #{group_index + 1}. Falling back to legacy per-scenario rendering for this and following groups. Missing examples: {missing_batch_outputs[:5]}"
                )
                batch_output_unreliable = True
                scenarios_to_process = None

            for scenario, denoise, out, initial_state, scenario_influence in batch:
                name, is_lightmap, light_col, lights = scenario
                for light in lights:
                    render_col.objects.unlink(light)
                if initial_state[0] == 1:
                    for o, c in initial_state[1]:
                        o.data.color = c
                with bpy.context.temp_override(scene=scene):
                    bpy.ops.scene.view_layer_remove_lightgroup()
            nodes.clear()
            links.clear()
            if hasattr(scene, "node_tree"):
                # Pre-5.0: this actually disables compositing.
                scene.use_nodes = False
            if hasattr(scene, "compositing_node_group"):
                # Blender 5.0+: Scene.use_nodes became a no-op (compositing is
                # now driven by whether a CompositorNodeTree is assigned via
                # Scene.compositing_node_group, see get_or_create_compositing_tree()).
                # Leaving the now-emptied group assigned still runs every
                # subsequent render through a live-but-empty compositor, which
                # yields a "Render Result" with no pixel data instead of the
                # plain scene render -- so fully detach it here, matching the
                # never-composited state the legacy per-scenario path expects.
                scene.compositing_node_group = None
            scene.render.use_compositing = False
            scene.world = prev_world
            scene.view_layers[0].cycles.denoising_store_passes = False
            scene.render.use_border = False

            if scenarios_to_process is None:
                scenarios_to_process = None
            else:
                scenarios_to_process = remaining_scenarios

        #########
        # Default rendering
        #
        # Light pass batch rendering does not support emitter mesh, so we use the legacy per light scenario rendering to process them
        for i, scenario in enumerate(light_scenarios, start=1):
            name, is_lightmap, light_col, lights = scenario
            render_path = f"{bakepath}{scenario[0]} - Group {group_index}.exr"
            if opt_force_render or not os.path.exists(bpy.path.abspath(render_path)):
                state, restore_func = setup_light_scenario(
                    scene,
                    context.view_layer.depsgraph,
                    camera_object,
                    scenario,
                    group_mask,
                    render_col,
                )
                elapsed = time.time() - start_time
                msg = f". Rendering group #{group_index + 1}/{n_render_groups} ({n_objects} objects) for '{scenario[0]}' ({i}/{n_lighting_situations}). Progress is {((n_skipped + n_render_performed + n_existing) / n_total_render):5.2%}, elapsed: {vlm_utils.format_time(elapsed)}"
                if elapsed > 0 and n_render_performed > 0:
                    elapsed_per_render = elapsed / n_render_performed
                    remaining_render = n_total_render - (
                        n_skipped + n_render_performed + n_existing
                    )
                    msg = f"{msg}, remaining: {vlm_utils.format_time(remaining_render * elapsed_per_render)} for {remaining_render} renders"
                if state:
                    logger.info(msg)
                    abs_render_path = bpy.path.abspath(render_path)
                    os.makedirs(os.path.dirname(abs_render_path), exist_ok=True)
                    scene.render.filepath = abs_render_path
                    scene.render.use_file_extension = False
                    vlm_utils.set_enum_option(
                        scene.render.image_settings,
                        "file_format",
                        ("OPEN_EXR", "OPEN_EXR_MULTILAYER"),
                        context="legacy scenario render format",
                    )
                    scene.render.image_settings.color_mode = (
                        "RGB" if is_lightmap else "RGBA"
                    )
                    vlm_utils.set_enum_option(
                        scene.render.image_settings,
                        "exr_codec",
                        ("ZIP", "DWAA", "NONE"),
                        context="legacy scenario EXR codec",
                    )
                    vlm_utils.set_enum_option(
                        scene.render.image_settings,
                        "color_depth",
                        ("16", "32"),
                        context="legacy scenario color depth",
                    )
                    vlm_utils.sanitize_missing_file_images()
                    render_result = bpy.ops.render.render(
                        write_still=True, scene=scene.name
                    )
                    logger.info(
                        f". Legacy render operator returned: {sorted(render_result) if isinstance(render_result, set) else render_result}"
                    )
                    ensure_render_file_exists(
                        render_path,
                        scene,
                        f"legacy group {group_index} scenario {scenario[0]}",
                    )
                    restore_func(state)
                    logger.info("\n")
                    n_render_performed += 1
                else:
                    logger.info(f"{msg} - Skipped (no influence)")
                    n_skipped += 1

        for obj in objects:
            if not obj.vlmSettings.hide_from_others:
                indirect_col.objects.link(obj)
            if obj.vlmSettings.bake_mask:
                render_col.objects.unlink(obj.vlmSettings.bake_mask)
            render_col.objects.unlink(obj)

    #########
    # Traditional UV unwrapped baking
    #
    # Baking using rendering and projective texture gives (surprisingly) good results in most situations but it will look wrong for some
    # objects that will need traditional baking. This is especially true for movable parts like spinners, flipper bats,...
    # These objects will be processed with traditional bake which requires them to be UV unwrapped

    # Create temp render scene for rendering object masks & influence map & denoising

    temp_denoise_scene = bpy.data.scenes.new(name="VLM.Tmp Denoise Scene")
    temp_denoise_scene.render.use_compositing = True
    denoise_nodetree = vlm_utils.get_or_create_compositing_tree(temp_denoise_scene)
    denoise_nodes = denoise_nodetree.nodes
    denoise_links = denoise_nodetree.links
    denoise_nodes.clear()
    denoise_image_node = denoise_nodes.new(type="CompositorNodeImage")
    denoise_image_node.location = (0, 0)
    denoise_normal_map_node = denoise_nodes.new(type="CompositorNodeImage")
    denoise_normal_map_node.location = (0, 300)
    denoise_albedo_map_node = denoise_nodes.new(type="CompositorNodeImage")
    denoise_albedo_map_node.location = (0, 600)
    denoise_node = denoise_nodes.new(type="CompositorNodeDenoise")
    vlm_utils.set_node_option(
        denoise_node, "prefilter", denoise_prefilter, input_name="Prefilter"
    )
    denoise_node.location = (300, 0)
    denoise_viewer_node = denoise_nodes.new(type="CompositorNodeViewer")
    denoise_viewer_node.location = (600, 0)
    denoise_file_output_node = denoise_nodes.new(type="CompositorNodeOutputFile")
    denoise_file_output_node.location = (600, -300)
    configure_output_file_directory(denoise_file_output_node, bpy.path.abspath(""))
    # Must run before the format is configured below: on Blender 5.x this is
    # what creates the node's (only) file_output_items entry and switches its
    # media_type to IMAGE, which is what makes "OPEN_EXR" a settable
    # file_format at all (a still-empty, default Multi-Layer EXR node only
    # accepts 'OPEN_EXR_MULTILAYER', silently rejecting every candidate here
    # otherwise and leaving file_format at Blender's true default of PNG).
    denoise_file_output_socket = get_output_file_input_socket(denoise_file_output_node)
    vlm_utils.set_enum_option(
        denoise_file_output_node.format,
        "file_format",
        ("OPEN_EXR", "OPEN_EXR_MULTILAYER"),
        context="denoise output file format",
    )
    vlm_utils.set_enum_option(
        denoise_file_output_node.format,
        "exr_codec",
        ("ZIP", "DWAA", "NONE"),
        context="denoise output EXR codec",
    )
    vlm_utils.set_enum_option(
        denoise_file_output_node.format,
        "color_depth",
        ("16", "32"),
        context="denoise output color depth",
    )
    denoise_links.new(denoise_image_node.outputs["Image"], denoise_node.inputs["Image"])
    denoise_links.new(
        denoise_node.outputs["Image"], denoise_viewer_node.inputs["Image"]
    )
    denoise_links.new(
        denoise_node.outputs["Image"],
        denoise_file_output_socket,
    )
    denoise_links.new(
        denoise_normal_map_node.outputs["Image"], denoise_node.inputs["Normal"]
    )
    denoise_links.new(
        denoise_albedo_map_node.outputs["Image"], denoise_node.inputs["Albedo"]
    )

    opt_mask_size = 1024  # Height used for the object masks
    opt_mask_pad = math.ceil(opt_mask_size * 2 / opt_render_height)
    mask_scene = bpy.data.scenes.new("VLM.Tmp Mask Scene")
    mask_scene.collection.objects.link(camera_object)
    mask_scene.camera = camera_object
    mask_scene.render.engine = vlm_utils.get_eevee_engine_id()
    mask_scene.render.film_transparent = True
    mask_scene.render.pixel_aspect_x = context.scene.render.pixel_aspect_x
    mask_scene.render.image_settings.color_depth = "8"
    mask_scene.eevee.taa_render_samples = 1
    mask_scene.view_settings.view_transform = "Raw"
    mask_scene.view_settings.look = "None"
    mask_scene.world = None
    if hasattr(mask_scene, "node_tree"):
        mask_scene.use_nodes = False

    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    if bake_info_group:
        bake_info_group.nodes["IsBake"].outputs["Value"].default_value = 2.0
    for obj in [obj for obj in bake_col.all_objects if obj.vlmSettings.use_bake]:
        if obj.vlmSettings.bake_mask:
            render_col.objects.link(obj.vlmSettings.bake_mask)
        if not obj.vlmSettings.hide_from_others:
            indirect_col.objects.unlink(obj)

        # Create a duplicate and apply modifiers since they can generate/modify the UV map
        dup = obj.copy()
        dup.data = dup.data.copy()

        render_col.objects.link(dup)
        with context.temp_override(active_object=dup, selected_objects=[dup]):
            for modifier in dup.modifiers:
                if modifier.show_render:
                    try:
                        bpy.ops.object.modifier_apply(modifier=modifier.name)
                    except:
                        logger.info(
                            f". ERROR {obj.name} has an invalid modifier which was not applied"
                        )
            dup.modifiers.clear()

        elapsed = time.time() - start_time

        # Render object mask (or load from cache if available)
        mask_scene.render.resolution_y = opt_mask_size
        mask_scene.render.resolution_x = int(opt_mask_size * opt_ar)
        mask_scene.render.image_settings.file_format = "PNG"
        mask_scene.render.image_settings.color_mode = "RGBA"
        mask_scene.render.filepath = (
            f"{mask_path}{vlm_utils.clean_filename(obj.name)}.png"
        )
        need_render = not os.path.exists(bpy.path.abspath(mask_scene.render.filepath))
        if not need_render:
            im = Image.open(bpy.path.abspath(mask_scene.render.filepath))
            need_render = (
                im.size[0] != mask_scene.render.resolution_x
                or im.size[1] != mask_scene.render.resolution_y
            )
        if need_render:
            mask_scene.collection.objects.link(dup)
            bpy.ops.render.render(write_still=True, scene=mask_scene.name)
            mask_scene.collection.objects.unlink(dup)
            im = Image.open(bpy.path.abspath(mask_scene.render.filepath))
        for p in range(opt_mask_pad):
            im.alpha_composite(im, (0, 1))
            im.alpha_composite(im, (0, -1))
            im.alpha_composite(im, (1, 0))
            im.alpha_composite(im, (-1, 0))
        obj_mask = (im.size[0], im.size[1], im.tobytes("raw", "A"))

        # Bake object for each lighting scenario
        render_ratio = context.scene.vlmSettings.render_ratio / 100.0
        bake_img = bpy.data.images.get("Bake")
        if not bake_img:
            bake_img = bpy.data.images.new(
                "Bake",
                int(dup.vlmSettings.bake_width * render_ratio),
                int(dup.vlmSettings.bake_height * render_ratio),
                alpha=True,
                float_buffer=True,
            )
        bake_img_albedo = bpy.data.images.get("Bake_Albedo")
        if not bake_img_albedo:
            bake_img_albedo = bpy.data.images.new(
                "Bake_Albedo",
                int(dup.vlmSettings.bake_width * render_ratio),
                int(dup.vlmSettings.bake_height * render_ratio),
                alpha=True,
                float_buffer=True,
            )
        bake_img_normal = bpy.data.images.get("Bake_Normal")
        if not bake_img_normal:
            bake_img_normal = bpy.data.images.new(
                "Bake_Normal",
                int(dup.vlmSettings.bake_width * render_ratio),
                int(dup.vlmSettings.bake_height * render_ratio),
                alpha=True,
                float_buffer=True,
            )
        mask_scene.render.resolution_x = opt_render_width
        mask_scene.render.resolution_y = opt_render_height
        for mat in dup.data.materials:
            node_uvmap = mat.node_tree.nodes.get("VLM_UVMapNode")
            if not node_uvmap:
                node_uvmap = mat.node_tree.nodes.new(type="ShaderNodeAttribute")
                node_uvmap.attribute_name = "UVMap"
                node_uvmap.name = "VLM_UVMapNode"

            ti = mat.node_tree.nodes.get("VLM_BakeImage")
            if not ti:
                ti = mat.node_tree.nodes.new("ShaderNodeTexImage")
                ti.name = "VLM_BakeImage"

            ti_albedo = mat.node_tree.nodes.get("VLM_AlbedoImage")
            if not ti_albedo:
                ti_albedo = mat.node_tree.nodes.new("ShaderNodeTexImage")
                ti_albedo.name = "VLM_AlbedoImage"

            ti_normal = mat.node_tree.nodes.get("VLM_NormalImage")
            if not ti_normal:
                ti_normal = mat.node_tree.nodes.new("ShaderNodeTexImage")
                ti_normal.name = "VLM_NormalImage"

            ti.image = bake_img
            ti_albedo.image = bake_img_albedo
            ti_normal.image = bake_img_normal

            if not any(link.to_node == ti for link in node_uvmap.outputs[0].links):
                mat.node_tree.links.new(node_uvmap.outputs[0], ti.inputs[0])

            if not any(
                link.to_node == ti_albedo for link in node_uvmap.outputs[0].links
            ):
                mat.node_tree.links.new(node_uvmap.outputs[0], ti_albedo.inputs[0])

            if not any(
                link.to_node == ti_normal for link in node_uvmap.outputs[0].links
            ):
                mat.node_tree.links.new(node_uvmap.outputs[0], ti_normal.inputs[0])

            mat.node_tree.nodes.active = ti_normal

        dup.data.uv_layers["UVMap"].active = True

        render_path_nm = f"{bakepath}NormalMap - Bake - {obj.name}.exr"
        if opt_force_render or not os.path.exists(bpy.path.abspath(render_path_nm)):
            elapsed = time.time() - start_time
            msg = f". Baking '{obj.name}' normal map. Progress is {((n_skipped + n_render_performed + n_existing) / n_total_render):5.2%}, elapsed: {vlm_utils.format_time(elapsed)}"
            if elapsed > 0 and n_render_performed > 0:
                elapsed_per_render = elapsed / n_render_performed
                remaining_render = n_total_render - (
                    n_skipped + n_render_performed + n_existing
                )
                msg = f"{msg}, remaining: {vlm_utils.format_time(remaining_render * elapsed_per_render)} for {remaining_render} renders"
            logger.info(msg)
            if bake_info_group and "IsNormalMap" in bake_info_group.nodes:
                bake_info_group.nodes["IsNormalMap"].outputs[
                    "Value"
                ].default_value = 1.0
            scene.render.filepath = render_path_nm
            vlm_utils.set_enum_option(
                scene.render.image_settings,
                "file_format",
                ("OPEN_EXR", "OPEN_EXR_MULTILAYER"),
                context="normal map bake format",
            )
            scene.render.image_settings.color_mode = "RGB"
            vlm_utils.set_enum_option(
                scene.render.image_settings,
                "exr_codec",
                ("ZIP", "DWAA", "NONE"),
                context="normal map bake EXR codec",
            )  # Lossless compression on ZIP
            vlm_utils.set_enum_option(
                scene.render.image_settings,
                "color_depth",
                ("16", "32"),
                context="normal map bake color depth",
            )
            # context needs an active, linked, not hidden, mesh
            with context.temp_override(
                scene=scene, active_object=dup, selected_objects=[dup]
            ):
                bpy.ops.object.bake(
                    type="NORMAL",
                    normal_space="OBJECT",
                    normal_r="POS_X",
                    normal_g="NEG_Y",
                    normal_b="NEG_Z",
                    margin=context.scene.vlmSettings.padding,
                    use_selected_to_active=False,
                    use_clear=True,
                )
                if dup.vlmSettings.bake_normalmap:
                    bake_img_normal.save_render(
                        bpy.path.abspath(render_path_nm), scene=scene
                    )
            logger.info("\n")
            n_render_performed += 1
            if bake_info_group and "IsNormalMap" in bake_info_group.nodes:
                bake_info_group.nodes["IsNormalMap"].outputs[
                    "Value"
                ].default_value = 0.0
        else:
            logger.info(
                f"Baking {obj.name} normal map. - Skipped since it is already rendered and cached"
            )
            n_existing += 1

        render_path_diffuse = f"{bakepath}DiffuseColor - Bake - {obj.name}.exr"

        elapsed = time.time() - start_time
        msg = f". Baking '{obj.name}' diffuse color (albedo). Progress is {((n_skipped + n_render_performed + n_existing) / n_total_render):5.2%}, elapsed: {vlm_utils.format_time(elapsed)}"
        if elapsed > 0 and n_render_performed > 0:
            elapsed_per_render = elapsed / n_render_performed
            remaining_render = n_total_render - (
                n_skipped + n_render_performed + n_existing
            )
            msg = f"{msg}, remaining: {vlm_utils.format_time(remaining_render * elapsed_per_render)} for {remaining_render} renders"
        logger.info(msg)

        if bake_info_group and "IsDiffuse" in bake_info_group.nodes:
            bake_info_group.nodes["IsDiffuse"].outputs["Value"].default_value = 1.0

        scene.render.filepath = render_path_diffuse
        vlm_utils.set_enum_option(
            scene.render.image_settings,
            "file_format",
            ("OPEN_EXR", "OPEN_EXR_MULTILAYER"),
            context="diffuse bake format",
        )
        scene.render.image_settings.color_mode = "RGB"
        vlm_utils.set_enum_option(
            scene.render.image_settings,
            "exr_codec",
            ("ZIP", "DWAA", "NONE"),
            context="diffuse bake EXR codec",
        )  # Lossless compression on ZIP
        vlm_utils.set_enum_option(
            scene.render.image_settings,
            "color_depth",
            ("16", "32"),
            context="diffuse bake color depth",
        )

        for mat in dup.data.materials:
            mat.node_tree.nodes.active = mat.node_tree.nodes.get("VLM_AlbedoImage")

        with context.temp_override(
            scene=scene, active_object=dup, selected_objects=[dup]
        ):
            bpy.context.view_layer.use_pass_diffuse_color = True
            bpy.ops.object.bake(
                type="DIFFUSE",
                pass_filter={"COLOR"},
                use_selected_to_active=False,
                use_clear=True,
                margin=context.scene.vlmSettings.padding,
            )

        logger.info("\n")
        n_render_performed += 1

        # Reset Bake Info Group after bake if applicable
        if bake_info_group and "IsDiffuse" in bake_info_group.nodes:
            bake_info_group.nodes["IsDiffuse"].outputs["Value"].default_value = 0.0

        for mat in dup.data.materials:
            mat.node_tree.nodes.active = mat.node_tree.nodes.get("VLM_BakeImage")

        for i, scenario in enumerate(light_scenarios, start=1):
            name, is_lightmap, light_col, lights = scenario
            render_path = f"{bakepath}{scenario[0]} - Bake - {obj.name}.exr"
            influence_path = f"{bakepath}{scenario[0]} - Influence - {obj.name}.exr"
            msg = f". Baking '{obj.name}' for '{scenario[0]}' ({i}/{n_lighting_situations}). Progress is {((n_skipped + n_render_performed + n_existing) / n_total_render):5.2%}, elapsed: {vlm_utils.format_time(elapsed)}"

            light_linking_collections = []

            for light_obj in light_col.all_objects:
                if hasattr(light_obj, "light_linking"):
                    receiver_collection = light_obj.light_linking.receiver_collection
                    if receiver_collection:
                        for index, link_obj in enumerate(
                            receiver_collection.all_objects
                        ):
                            if (
                                link_obj.name == obj.name
                                and dup.name not in receiver_collection.all_objects
                            ):
                                logger.info(
                                    f"Linking light for {obj.name} to Recevier Collection {receiver_collection.name}"
                                )
                                light_linking_collections.append(receiver_collection)
                                receiver_collection.objects.link(dup)
                                receiver_collection.collection_objects[
                                    -1
                                ].light_linking.link_state = (
                                    receiver_collection.collection_objects[
                                        index
                                    ].light_linking.link_state
                                )

                blocker_collection = light_obj.light_linking.blocker_collection
                if blocker_collection:
                    for index, link_obj in enumerate(receiver_collection.all_objects):
                        if (
                            link_obj.name == obj.name
                            and dup.name not in blocker_collection.all_objects
                        ):
                            logger.info(
                                f"Linking light for {obj.name} to Blocker Collection {blocker_collection.name}"
                            )
                            light_linking_collections.append(blocker_collection)
                            blocker_collection.objects.link(dup)
                            blocker_collection.collection_objects[
                                -1
                            ].light_linking.link_state = (
                                blocker_collection.collection_objects[
                                    index
                                ].light_linking.link_state
                            )

            if (
                opt_force_render
                or not os.path.exists(bpy.path.abspath(render_path))
                or not os.path.exists(bpy.path.abspath(influence_path))
            ):
                state, restore_func = setup_light_scenario(
                    scene,
                    context.view_layer.depsgraph,
                    camera_object,
                    scenario,
                    obj_mask,
                    render_col,
                )
                elapsed = time.time() - start_time
                if elapsed > 0 and n_render_performed > 0:
                    elapsed_per_render = elapsed / n_render_performed
                    remaining_render = n_total_render - (
                        n_skipped + n_render_performed + n_existing
                    )
                    msg = f"{msg}, remaining: {vlm_utils.format_time(remaining_render * elapsed_per_render)} for {remaining_render} renders"
                if state:
                    logger.info(msg)
                    scene.render.filepath = render_path
                    vlm_utils.set_enum_option(
                        scene.render.image_settings,
                        "file_format",
                        ("OPEN_EXR", "OPEN_EXR_MULTILAYER"),
                        context="uv bake scenario format",
                    )
                    scene.render.image_settings.color_mode = (
                        "RGB" if is_lightmap else "RGBA"
                    )
                    vlm_utils.set_enum_option(
                        scene.render.image_settings,
                        "exr_codec",
                        ("ZIP", "DWAA", "NONE"),
                        context="uv bake scenario EXR codec",
                    )
                    vlm_utils.set_enum_option(
                        scene.render.image_settings,
                        "color_depth",
                        ("16", "32"),
                        context="uv bake scenario color depth",
                    )
                    # Bake texture (context needs an active, linked, not hidden, mesh)
                    with context.temp_override(
                        scene=scene, active_object=dup, selected_objects=[dup]
                    ):
                        scene.render.bake.view_from = "ACTIVE_CAMERA"
                        scene.cycles.use_denoising = False
                        # Load the rendered image (make sure to set the correct path to the rendered image)
                        bpy.ops.object.bake(
                            type="COMBINED",
                            margin=context.scene.vlmSettings.padding,
                            use_selected_to_active=False,
                            use_clear=True,
                        )
                        # bake_img.save_render(bpy.path.abspath(render_path), scene=scene)

                    with context.temp_override(scene=temp_denoise_scene):
                        denoise_file_output_node.format.color_mode = (
                            "RGB" if is_lightmap else "RGBA"
                        )
                        render_path_denoise = (
                            f"{bakepath}{scenario[0]} - Bake - {obj.name}"
                        )
                        denoise_image_node.image = bake_img

                        denoise_normal_map_node.image = bake_img_normal
                        denoise_albedo_map_node.image = bake_img_albedo

                        configure_output_file_directory(
                            denoise_file_output_node,
                            os.path.dirname(bpy.path.relpath(render_path_denoise)),
                        )
                        configure_output_file_slot(
                            denoise_file_output_node,
                            os.path.basename(bpy.path.relpath(render_path_denoise)),
                        )
                        bpy.ops.render.render(use_viewport=False, write_still=False)
                        # Pre-5.0 Blender's file_slots API appends a frame-number
                        # suffix even for this single-frame render; Blender 5.x's
                        # file_output_items API (media_type=IMAGE, set by
                        # configure_output_file_slot() above) writes the exact
                        # requested name directly, with no suffix to rename away.
                        numbered_path = bpy.path.abspath(f"{render_path_denoise}0001.exr")
                        final_path = bpy.path.abspath(f"{render_path_denoise}.exr")
                        if os.path.exists(numbered_path):
                            if os.path.exists(final_path):
                                os.remove(final_path)
                            os.rename(numbered_path, final_path)
                        ensure_render_file_exists(
                            f"{render_path_denoise}.exr",
                            temp_denoise_scene,
                            f"UV bake denoise for '{obj.name}' scenario '{scenario[0]}'",
                            recover=False,
                        )

                    restore_func(state)
                    # Render for influence map
                    dup2 = dup.copy()
                    dup2.data = dup2.data.copy()
                    for poly in dup2.data.polygons:
                        poly.material_index = 0
                    dup2.data.materials.clear()
                    mat = bpy.data.materials.new(name)
                    mat.use_nodes = True
                    nodes = mat.node_tree.nodes
                    nodes.clear()
                    links = mat.node_tree.links
                    node_emission = nodes.new("ShaderNodeEmission")
                    node_transparent = nodes.new("ShaderNodeBsdfTransparent")
                    node_add = nodes.new("ShaderNodeAddShader")
                    node_output = nodes.new(type="ShaderNodeOutputMaterial")
                    node_tex = nodes.new(type="ShaderNodeTexImage")
                    node_tex.image = bake_img
                    node_uvmap = nodes.new(type="ShaderNodeUVMap")
                    node_uvmap.uv_map = "UVMap"
                    links.new(node_uvmap.outputs[0], node_tex.inputs[0])
                    links.new(node_tex.outputs[0], node_emission.inputs[0])
                    links.new(node_tex.outputs[1], node_emission.inputs[1])
                    links.new(node_emission.outputs[0], node_add.inputs[0])
                    links.new(node_transparent.outputs[0], node_add.inputs[1])
                    links.new(node_add.outputs[0], node_output.inputs[0])
                    mat.blend_method = "BLEND"
                    dup2.data.materials.append(mat)
                    mask_scene.render.filepath = influence_path
                    mask_scene.collection.objects.link(dup2)
                    vlm_utils.set_enum_option(
                        mask_scene.render.image_settings,
                        "file_format",
                        ("OPEN_EXR", "OPEN_EXR_MULTILAYER"),
                        context="influence map format",
                    )
                    mask_scene.render.image_settings.color_mode = "RGB"
                    vlm_utils.set_enum_option(
                        mask_scene.render.image_settings,
                        "exr_codec",
                        ("DWAA", "ZIP", "NONE"),
                        context="influence map EXR codec",
                    )
                    vlm_utils.set_enum_option(
                        mask_scene.render.image_settings,
                        "color_depth",
                        ("16", "32"),
                        context="influence map color depth",
                    )
                    bpy.ops.render.render(write_still=True, scene=mask_scene.name)
                    mask_scene.collection.objects.unlink(dup2)
                    mask_scene.render.image_settings.file_format = "PNG"
                    bpy.data.materials.remove(mat)
                    logger.info("\n")
                    n_render_performed += 1
                    with context.temp_override(
                        active_object=dup2, selected_objects=[dup2]
                    ):
                        bpy.ops.object.delete()
                else:
                    logger.info(f"{msg} - Skipped (no influence)")
                    n_skipped += 1
            else:
                logger.info(f"{msg} - Skipped since it is already rendered and cached")
                n_existing += 1

            for light_collection in light_linking_collections:
                light_collection.objects.unlink(dup)

        for mat in dup.data.materials:
            node = mat.node_tree.nodes.get("VLM_UVMapNode")
            if node:
                mat.node_tree.nodes.remove(node)
            node = mat.node_tree.nodes.get("VLM_BakeImage")
            if node:
                mat.node_tree.nodes.remove(node)
            node = mat.node_tree.nodes.get("VLM_AlbedoImage")
            if node:
                mat.node_tree.nodes.remove(node)
            node = mat.node_tree.nodes.get("VLM_NormalImage")
            if node:
                mat.node_tree.nodes.remove(node)

        bpy.data.images.remove(bake_img)
        bpy.data.images.remove(bake_img_albedo)
        bpy.data.images.remove(bake_img_normal)

        if not obj.vlmSettings.hide_from_others:
            indirect_col.objects.link(obj)

        if obj.vlmSettings.bake_mask:
            render_col.objects.unlink(obj.vlmSettings.bake_mask)

        with context.temp_override(active_object=dup, selected_objects=[dup]):
            bpy.ops.object.delete()

    if bake_info_group:
        bake_info_group.nodes["IsBake"].outputs["Value"].default_value = 0.0
    bpy.data.scenes.remove(scene)
    bpy.data.scenes.remove(mask_scene)
    bpy.data.scenes.remove(temp_denoise_scene)
    bpy.data.collections.remove(bpy.data.collections["Indirect"])
    bpy.data.collections.remove(bpy.data.collections["Render"])
    length = time.time() - start_time
    logger.info(
        f"\nRendering finished in a total time of {vlm_utils.format_time(length)}"
    )
    if n_existing > 0:
        logger.info(
            f". {n_existing:>3} renders were skipped since they were already existing"
        )
    if n_skipped > 0:
        logger.info(
            f". {n_skipped:>3} renders were skipped since objects were outside of lights influence"
        )
    if n_render_performed > 0:
        logger.info(
            f". {n_render_performed:>3} renders were computed ({vlm_utils.format_time(length / n_render_performed)} per render)"
        )

    return {"FINISHED"}
