"""Render an Open3D pick_mesh_view.py camera JSON with Blender Cycles."""
import argparse
import sys
import json
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_cutaway import ceiling_face_mask, clip_ceiling_mesh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('view', type=Path)
parser.add_argument('--mesh', type=Path)
parser.add_argument('--output', type=Path)
parser.add_argument('--transparent', action='store_true')
parser.add_argument('--vertex-colors', action='store_true', help='Use saved mesh vertex colors as the material base color')
parser.add_argument('--images-only', action='store_true', help='Save only the PNG, without a settings sidecar')
parser.add_argument('--point-radius', type=float, default=0.01, help='Display radius for point-cloud inputs, in mesh units')
parser.add_argument('--lighting-mode', choices=['physical', 'no-shadows', 'ao', 'studio', 'unlit'], default='physical', help='Physical lighting, diagnostics, or unlit vertex colors with Standard color management')
parser.add_argument('--two-sided-lighting', action='store_true', help='Use geometric normals facing each incoming ray; avoids inverted/interpolated normals on thin UDF sheets')
parser.add_argument('--soft-lighting', action='store_true', help='Use broad frontal fill and gentler shadows')
parser.add_argument('--exposure', type=float, default=-0.4, help='Exposure adjustment in stops')
parser.add_argument('--overhead-light', action='store_true', help='Use one broad overhead area light with the neutral world')
parser.add_argument('--overhead-power', type=float, default=500.0)
parser.add_argument('--multi-fill', action='store_true', help='Add broad room and camera fill lights to lift shadows')
parser.add_argument('--device', choices=['OPTIX', 'CPU'], default='OPTIX')
parser.add_argument('--near-clip', type=float, default=0.01, help='Camera near clip in mesh units')
args = parser.parse_args()
if not np.isfinite(args.point_radius) or args.point_radius <= 0:
    parser.error('--point-radius must be finite and positive')
if args.near_clip <= 0:
    parser.error('--near-clip must be positive')
view = json.loads(args.view.read_text())
mesh_path = args.mesh or args.view.parent/'test_mesh.ply'
output = args.output or args.view.with_name(args.view.stem+'_render.png')
preprocessing_path = mesh_path.with_suffix('.json')
preprocessing = json.loads(preprocessing_path.read_text()) if preprocessing_path.exists() else None
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.ply_import(filepath=str(mesh_path.resolve()))
obj = bpy.context.object
obj.matrix_world = Matrix(view['mesh_matrix_world'])
cut = view.get('ceiling_cut', {})
ceiling_removed_faces = 0
ceiling_removed_points = 0
point_cloud_input = len(obj.data.polygons) == 0
input_vertices = len(obj.data.vertices)
print(f'Render input: {input_vertices} vertices / {len(obj.data.polygons)} faces; point cloud={point_cloud_input}', flush=True)
if cut.get('enabled', False):
    if cut.get('coordinate_frame') != 'world_z' or cut.get('method') not in ('remove_triangles_above_height', 'clip_triangles_at_height'):
        raise ValueError('Unsupported saved ceiling cut')
    vertices = np.empty(len(obj.data.vertices)*3, dtype=np.float64)
    obj.data.vertices.foreach_get('co', vertices)
    vertices = vertices.reshape(-1, 3)
    if point_cloud_input:
        transform = np.asarray(view['mesh_matrix_world'])
        keep = vertices @ transform[2, :3] + transform[2, 3] <= cut['height']
        if not keep.any():
            raise ValueError('Ceiling cut would remove the entire point cloud')
        ceiling_removed_points = int((~keep).sum())
        obj.data.clear_geometry()
        obj.data.from_pydata(vertices[keep].tolist(), [], [])
    else:
        sizes = np.empty(len(obj.data.polygons), dtype=np.int32)
        obj.data.polygons.foreach_get('loop_total', sizes)
        if not np.all(sizes == 3):
            raise ValueError('Ceiling removal expects a triangulated mesh')
        faces = np.empty(len(obj.data.loops), dtype=np.int32)
        obj.data.loops.foreach_get('vertex_index', faces)
        faces = faces.reshape(-1, 3)
        keep = ceiling_face_mask(vertices, faces, view['mesh_matrix_world'], cut['height'])
        colors = None
        if args.vertex_colors:
            attributes = obj.data.color_attributes
            if not len(attributes):
                raise ValueError('Vertex-color rendering requested but mesh has no color attribute')
            attribute = attributes.active_color or attributes[0]
            rgba = np.empty(len(attribute.data)*4, dtype=np.float32)
            attribute.data.foreach_get('color', rgba)
            rgba = rgba.reshape(-1, 4)
            if attribute.domain == 'POINT':
                colors = rgba[:, :3]
            elif attribute.domain == 'CORNER':
                colors = np.zeros((len(vertices), 3), dtype=np.float64)
                counts = np.zeros(len(vertices), dtype=np.int64)
                np.add.at(colors, faces.ravel(), rgba[:, :3])
                np.add.at(counts, faces.ravel(), 1)
                colors /= np.maximum(counts, 1)[:, None]
            else:
                raise ValueError(f'Unsupported color domain: {attribute.domain}')
        clipped = clip_ceiling_mesh(vertices, faces, view['mesh_matrix_world'], cut['height'], vertex_colors=colors)
        clipped_vertices, clipped_faces = clipped[:2]
        if not len(clipped_faces):
            raise ValueError('Ceiling cut would remove the entire mesh; raise the cut height')
        ceiling_removed_faces = int((~keep).sum())
        obj.data.clear_geometry()
        obj.data.from_pydata(clipped_vertices.tolist(), [], clipped_faces.tolist())
        if colors is not None:
            for attribute in list(obj.data.color_attributes):
                obj.data.color_attributes.remove(attribute)
            attribute = obj.data.color_attributes.new(name='Color', type='FLOAT_COLOR', domain='POINT')
            rgba = np.ones((len(clipped_vertices), 4), dtype=np.float32)
            rgba[:, :3] = clipped[2]
            attribute.data.foreach_set('color', rgba.ravel())
    obj.data.update()
    print(f'Ceiling cut: removed {ceiling_removed_faces} triangles / {ceiling_removed_points} points at world Z={cut["height"]:.3f}', flush=True)
obj.data.polygons.foreach_set('use_smooth',np.ones(len(obj.data.polygons),dtype=bool))
mat = bpy.data.materials.new('Medium grey')
mat.use_nodes = True
shader = mat.node_tree.nodes.get('Principled BSDF')
shader.inputs['Base Color'].default_value = (0.24,0.24,0.24,1)
shader.inputs['Roughness'].default_value = 0.85
if args.vertex_colors:
    attributes = obj.data.color_attributes
    if not attributes:
        raise ValueError('Vertex-color rendering requested but mesh has no color attribute')
    color = mat.node_tree.nodes.new('ShaderNodeVertexColor')
    color.layer_name = attributes.active_color.name if attributes.active_color else attributes[0].name
    mat.node_tree.links.new(color.outputs['Color'], shader.inputs['Base Color'])
if args.two_sided_lighting:
    # Face normals avoid cancellation across thin sheets and non-manifold edges.
    # Orient per ray so the same diffuse material lights both sides, including
    # indirect rays. No duplicate faces, emission, or geometry changes are needed.
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    geometry = nodes.new('ShaderNodeNewGeometry')
    dot = nodes.new('ShaderNodeVectorMath')
    dot.operation = 'DOT_PRODUCT'
    links.new(geometry.outputs['True Normal'], dot.inputs[0])
    links.new(geometry.outputs['Incoming'], dot.inputs[1])
    sign = nodes.new('ShaderNodeMath')
    sign.operation = 'SIGN'
    links.new(dot.outputs['Value'], sign.inputs[0])
    orient = nodes.new('ShaderNodeVectorMath')
    orient.operation = 'SCALE'
    links.new(geometry.outputs['True Normal'], orient.inputs[0])
    links.new(sign.outputs[0], orient.inputs['Scale'])
    links.new(orient.outputs['Vector'], shader.inputs['Normal'])
    mat.use_backface_culling = False
obj.data.materials.clear()
obj.data.materials.append(mat)
if point_cloud_input:
    # Display the saved points directly. Instancing is render-only: no surface
    # reconstruction, resampling, smoothing, or source-file changes.
    group = bpy.data.node_groups.new('Point cloud display spheres', 'GeometryNodeTree')
    group.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    group.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes, links = group.nodes, group.links
    incoming = nodes.new('NodeGroupInput')
    outgoing = nodes.new('NodeGroupOutput')
    points = nodes.new('GeometryNodeMeshToPoints')
    points.mode = 'VERTICES'
    sphere = nodes.new('GeometryNodeMeshIcoSphere')
    sphere.inputs['Radius'].default_value = args.point_radius
    sphere.inputs['Subdivisions'].default_value = 1
    material = nodes.new('GeometryNodeSetMaterial')
    material.inputs['Material'].default_value = mat
    instances = nodes.new('GeometryNodeInstanceOnPoints')
    links.new(incoming.outputs['Geometry'], points.inputs['Mesh'])
    links.new(sphere.outputs['Mesh'], material.inputs['Geometry'])
    links.new(material.outputs['Geometry'], instances.inputs['Instance'])
    links.new(points.outputs['Points'], instances.inputs['Points'])
    links.new(instances.outputs['Instances'], outgoing.inputs['Geometry'])
    modifier = obj.modifiers.new('Render saved points', 'NODES')
    modifier.node_group = group
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
scene.cycles.use_denoising = True
if args.soft_lighting:
    scene.cycles.max_bounces = 12
    scene.cycles.diffuse_bounces = 8
gpus = []
if args.device == 'CPU':
    scene.cycles.device = 'CPU'
else:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    gpus = [d for d in prefs.devices if d.type == 'OPTIX']
    if not gpus:
        raise RuntimeError('No OptiX GPU available')
    for device in prefs.devices:
        device.use = device.type == 'OPTIX'
    scene.cycles.device = 'GPU'
scene.world = bpy.data.worlds.new('Soft neutral world')
scene.world.use_nodes = True
background = scene.world.node_tree.nodes['Background']
background.inputs['Color'].default_value = (0.8,0.8,0.8,1)
background.inputs['Strength'].default_value = 0.55 if args.soft_lighting else 0.35
scene.view_settings.view_transform = 'AgX'
if args.lighting_mode == 'unlit':
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.gamma = 1.0
scene.view_settings.exposure = args.exposure
width,height = view['width'],view['height']
k = np.asarray(view['intrinsic_matrix'])
fx,fy,cx,cy = k[0,0],k[1,1],k[0,2],k[1,2]
scene.render.resolution_x = width
scene.render.resolution_y = height
scene.render.resolution_percentage = 100
scene.render.pixel_aspect_x = 1
scene.render.pixel_aspect_y = float(fx/fy)
bpy.ops.object.camera_add()
cam = bpy.context.object
cam.matrix_world = Matrix(view['blender_camera_matrix_world'])
cam.data.type = 'PERSP'
cam.data.sensor_fit = 'HORIZONTAL'
cam.data.sensor_width = 36
cam.data.lens = float(fx*36/width)
# Open3D pixel centers are indexed from zero; Blender's frame uses pixel edges.
cam.data.shift_x = float((width/2-(cx+0.5))/width)
cam.data.shift_y = float(((cy+0.5)-height/2)*fx/fy/width)
cam.data.clip_start = args.near_clip
cam.data.clip_end = 1000
if view.get('camera_type', 'PERSP') == 'ORTHO':
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = float(view['ortho_scale'])
scene.camera = cam
bpy.context.view_layer.update()
# Check image-space framing against Open3D's calibration before rendering.
from bpy_extras.object_utils import world_to_camera_view
for local in [(0,0,3),(1,0.5,4),(-0.4,-0.2,2)]:
    world = cam.matrix_world @ Vector((local[0],-local[1],-local[2]))
    projected = world_to_camera_view(scene,cam,world)
    actual = np.array([projected.x*width-0.5,(1-projected.y)*height-0.5])
    if cam.data.type == 'ORTHO':
        expected = np.array([width*local[0]/cam.data.ortho_scale+cx,
                             width*local[1]/cam.data.ortho_scale+cy])
    else:
        expected = np.array([fx*local[0]/local[2]+cx,fy*local[1]/local[2]+cy])
    assert np.max(np.abs(actual-expected)) < 0.01,(actual,expected)
print('Saved camera reprojection verified within 0.01 pixels',flush=True)

def area(name, location, target, power, size):
    bpy.ops.object.light_add(type='AREA',location=location)
    light = bpy.context.object
    light.name = name
    light.data.energy = power
    light.data.shape = 'DISK'
    light.data.size = size
    light.rotation_euler = (Vector(target)-light.location).to_track_quat('-Z','Y').to_euler()

position = cam.matrix_world.translation
forward = -cam.matrix_world.col[2].to_3d()
if not args.overhead_light:
    area('Soft camera fill',position+Vector((0,0,0.2)),position+forward*4,
         200 if args.soft_lighting else 120, 5 if args.soft_lighting else 2.5)
coords = np.asarray(view.get('lighting_bounds_world', [list(obj.matrix_world@Vector(c)) for c in obj.bound_box]))
center = (coords.min(0)+coords.max(0))/2
if args.overhead_light:
    # Keep the light inside the room instead of above its opaque ceiling.
    target = position + forward * 0.75
    location = view.get('overhead_light_position_world', [target.x, target.y, float(position.z) + 0.25])
    area('Broad overhead light', location,
         (location[0], location[1], float(coords[:,2].min())), args.overhead_power, 3.0)
else:
    area('Ceiling fill',(center[0],center[1],coords[:,2].max()-0.2),(center[0],center[1],coords[:,2].min()),
         80 if args.soft_lighting else 250, 5 if args.soft_lighting else 3)
if args.soft_lighting:
    # A small diffuse emission contribution lifts deep creases without changing
    # the mesh geometry or eliminating the shape cues from the area lights.
    shader.inputs['Emission Color'].default_value = (0.24,0.24,0.24,1)
    shader.inputs['Emission Strength'].default_value = 0.12
if args.multi_fill:
    right = cam.matrix_world.col[0].to_3d()
    up = cam.matrix_world.col[1].to_3d()
    target = position + forward*3
    # Place the softboxes just inside the viewing direction rather than
    # behind the camera, which can put lights outside the enclosing walls.
    for name, offset, power, size in [
        ('Broad frontal fill',forward*0.45,450,3.0),
        ('Left fill',forward*0.6-right*0.6+up*0.15,200,2.5),
        ('Right fill',forward*0.6+right*0.6+up*0.15,200,2.5),
        ('Upper fill',forward*0.6+up*0.35,150,2.5),
    ]:
        area(name,position+offset,target,power,size)
    # Spread ceiling illumination over the room instead of one strong key.
    for i, fraction in enumerate([0.25,0.5,0.75]):
        location = coords.min(0)+(coords.max(0)-coords.min(0))*fraction
        location[2] = coords[:,2].max()-0.3
        area(f'Room fill {i+1}',location,(location[0],location[1],coords[:,2].min()),120,2.5)
if args.lighting_mode == 'no-shadows':
    obj.visible_shadow = False
elif args.lighting_mode in ('ao', 'studio', 'unlit'):
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    emission = nodes.new('ShaderNodeEmission')
    emission.inputs['Color'].default_value = (0.24, 0.24, 0.24, 1)
    if args.lighting_mode == 'unlit':
        if args.vertex_colors:
            links.new(color.outputs['Color'], emission.inputs['Color'])
        emission.inputs['Strength'].default_value = 1.0
    elif args.lighting_mode == 'ao':
        ao = nodes.new('ShaderNodeAmbientOcclusion')
        ao.inputs['Color'].default_value = (0.24, 0.24, 0.24, 1)
        if args.vertex_colors:
            links.new(color.outputs['Color'], ao.inputs['Color'])
        ao.inputs['Distance'].default_value = 0.05
        links.new(ao.outputs['Color'], emission.inputs['Color'])
    else:
        # Viewer-style headlight: two-sided diffuse shading with an ambient
        # floor. Emission evaluates the shading function without traced shadows.
        geometry = nodes.new('ShaderNodeNewGeometry')
        dot = nodes.new('ShaderNodeVectorMath')
        dot.operation = 'DOT_PRODUCT'
        links.new(geometry.outputs['Normal'], dot.inputs[0])
        links.new(geometry.outputs['Incoming'], dot.inputs[1])
        absolute = nodes.new('ShaderNodeMath')
        absolute.operation = 'ABSOLUTE'
        links.new(dot.outputs['Value'], absolute.inputs[0])
        strength = nodes.new('ShaderNodeMath')
        strength.operation = 'MULTIPLY_ADD'
        strength.inputs[1].default_value = 0.65
        strength.inputs[2].default_value = 0.35
        links.new(absolute.outputs[0], strength.inputs[0])
        links.new(strength.outputs[0], emission.inputs['Strength'])
    links.new(emission.outputs[0], nodes.get('Material Output').inputs['Surface'])
scene.render.film_transparent = args.transparent
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA' if args.transparent else 'RGB'
scene.render.filepath = str(output.resolve())
output.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.render.render(write_still=True)
if not args.images_only:
    output.with_suffix('.settings.json').write_text(json.dumps({
        'view_source':str(args.view),'mesh':str(mesh_path),'camera_matrix_world':[list(r) for r in cam.matrix_world],
        'resolution':[width,height],'lens_mm':cam.data.lens,'grey_linear':0.24,
        'camera_type':cam.data.type,'ortho_scale':cam.data.ortho_scale if cam.data.type == 'ORTHO' else None,
        'transparent_background':args.transparent,'samples':64,'smooth_shading':True, 'near_clip':args.near_clip, 'render_device':args.device,
        'soft_lighting':args.soft_lighting,
        'vertex_colors':args.vertex_colors,
        'exposure':args.exposure,
        'multi_fill':args.multi_fill, 'overhead_light':args.overhead_light, 'overhead_power':args.overhead_power if args.overhead_light else None,
        'lighting_mode':args.lighting_mode,
        'ceiling_cut':cut, 'ceiling_cut_implementation':'clip_triangles_at_height', 'ceiling_removed_faces':ceiling_removed_faces, 'ceiling_removed_points':ceiling_removed_points,
        'mesh_matrix_world':view['mesh_matrix_world'], 'lighting_bounds_world':coords.tolist(),
        'input_geometry':'point_cloud' if point_cloud_input else 'triangle_mesh',
        'input_vertices':input_vertices, 'point_radius':args.point_radius if point_cloud_input else None,
        'two_sided_lighting':args.two_sided_lighting,
        'shading_normals':'ray_facing_geometric' if args.two_sided_lighting else 'smooth',
        'geometry_modified':bool(preprocessing) or bool(ceiling_removed_faces or ceiling_removed_points), 'preprocessing':preprocessing,'gpu':[d.name for d in gpus],
    },indent=2)+'\n')
print(output,flush=True)
