# Appended to assets/parametric_kit.py only for fresh P6 builds.
# Reuse the base kit's +Y coordinates, stable seeds, supplies and object ownership.
# ruff: noqa: F821

def _part(name, verts, faces, materials, anchor, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for material in materials:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = anchor
    obj['coworld_id'] = anchor['coworld_id']
    collection.objects.link(obj)
    return obj


def sweep_profile(name, centers, radii, mat, anchor, collection, sides=10, horizontal=False):
    """Closed round sweep in local metres. Use a non-reversing spine and positive radii."""
    points = [Vector(p) for p in centers]
    if len(points) < 2 or len(points) != len(radii) or min(radii) <= 0 or not 3 <= sides <= 64:
        raise ValueError('invalid sweep profile')
    vertices, faces = [], []
    tangent = None
    for i, p in enumerate(points):
        axis = (points[min(i+1, len(points)-1)] - points[max(i-1, 0)]).normalized()
        if horizontal:
            axis = Vector((0,1,0))
        if not axis.length:
            raise ValueError('degenerate spine')
        if tangent is None or abs(tangent.dot(axis)) > .999:
            tangent = axis.orthogonal().normalized()
        bitangent = axis.cross(tangent).normalized()
        tangent = bitangent.cross(axis)
        for j in range(sides):
            a = math.tau * j / sides
            vertices.append(p + radii[i] * (math.cos(a) * tangent + math.sin(a) * bitangent))
            if i:
                k = (i-1)*sides
                u, v = k+j, k+(j+1)%sides
                faces.append((u, v, v+sides, u+sides))
    faces.extend([tuple(reversed(range(sides))), tuple(range(len(vertices)-sides, len(vertices)))])
    return _part(name, vertices, faces, [mat], anchor, collection)


def lathe(name, profile, mat, anchor, collection, sides=16):
    """Revolve ascending (height, radius) pairs around local Y."""
    return sweep_profile(name, [(0,y,0) for y,_ in profile], [r for _,r in profile],
                         mat, anchor, collection, sides)


def bevelled_panel(name, dims, center, mat, anchor, collection, radius=.01):
    obj = _add_box(name, dims, center, mat, anchor, collection, anchor['coworld_id'])
    mod = obj.modifiers.new('Edge relief', 'BEVEL')
    mod.width = min(radius, min(dims)*.18)
    mod.segments = 2
    return obj


def branch_network(name, trunk_points, trunk_radii, branches, mat, anchor, collection, sides=8):
    """Build a tapered main stem/trunk plus child branch sweeps in local +Y metres."""
    parts = [sweep_profile(name + '_trunk', trunk_points, trunk_radii, mat, anchor, collection, sides)]
    branch_sides = max(5, min(sides, 6))
    for i, (pts, rads) in enumerate(branches):
        parts.append(sweep_profile(f'{name}_branch{i}', pts, rads, mat, anchor, collection, branch_sides))
    return parts


def window_recess(
    name,
    center,
    width,
    height,
    depth,
    wall_side,
    frame_mat,
    glass_mat,
    anchor,
    collection,
    *,
    sill=True,
    lintel=True,
    mullions=1,
    shutter_mat=None,
):
    """Build a recessed glazed opening strictly inside (width, height, depth) around center."""
    nid = anchor['coworld_id']
    cx, cy, cz = center
    side = 1.0 if wall_side >= 0 else -1.0
    w = max(0.06, float(width))
    h = max(0.06, float(height))
    d = max(0.02, float(depth))
    opening_w = w * 0.64 if shutter_mat is not None else w
    t = max(0.02, min(opening_w, h) * 0.08)
    parts = []
    # Glazed pane set behind the outer frame plane, strictly inside [-d/2, +d/2].
    parts.append(_add_box(name + '_pane', (max(0.02, opening_w - t), max(0.02, h - t), d * 0.30),
                          (cx, cy, cz - side * d * 0.25), glass_mat, anchor, collection, nid))
    # Jambs + top/bottom surround strictly inside (opening_w, h, d).
    for sign, tag in ((-1, 'l'), (1, 'r')):
        parts.append(_add_box(f'{name}_jamb_{tag}', (t, h, d * 0.70),
                              (cx + sign * (opening_w - t) * 0.5, cy, cz), frame_mat, anchor, collection, nid))
    if sill:
        parts.append(_add_box(name + '_sill', (opening_w, t * 0.9, d),
                              (cx, cy - h * 0.5 + t * 0.45, cz), frame_mat, anchor, collection, nid))
    if lintel:
        parts.append(_add_box(name + '_lintel', (opening_w, t * 0.85, d * 0.90),
                              (cx, cy + h * 0.5 - t * 0.425, cz + side * d * 0.05), frame_mat, anchor, collection, nid))
    for i in range(max(0, int(mullions))):
        frac = (i + 1) / (int(mullions) + 1)
        parts.append(_add_box(f'{name}_bar_{i}', (max(0.02, opening_w - 2 * t), t * 0.45, d * 0.40),
                              (cx, cy + (frac - 0.5) * (h - 2 * t), cz + side * d * 0.05),
                              frame_mat, anchor, collection, nid))
    if shutter_mat is not None:
        sw = w * 0.16
        for sign, tag in ((-1, 'l'), (1, 'r')):
            parts.append(_add_box(f'{name}_shutter_{tag}', (sw, h * 0.94, d * 0.40),
                                  (cx + sign * (w * 0.5 - sw * 0.5), cy, cz + side * d * 0.20),
                                  shutter_mat, anchor, collection, nid))
    return parts


def trim_moulding(name, span_xyz, center, mat, anchor, collection, *, profile='stepped', tiers=2):
    """Build layered architectural cornice, plinth or fascia moulding strictly inside span_xyz."""
    nid = anchor['coworld_id']
    sx, sy, sz = [max(0.01, float(v)) for v in span_xyz]
    cx, cy, cz = center
    count = max(1, min(4, int(tiers)))
    if profile == 'bevelled' or count == 1:
        return [bevelled_panel(name, (sx, sy, sz), (cx, cy, cz), mat, anchor, collection, radius=min(sx, sy, sz) * 0.15)]
    parts = []
    step_h = sy / count
    for i in range(count):
        inset = 1.0 - 0.08 * (count - 1 - i)
        y = cy - sy * 0.5 + step_h * (i + 0.5)
        parts.append(_add_box(f'{name}_t{i}', (sx * inset, step_h, sz * inset),
                              (cx, y, cz), mat, anchor, collection, nid))
    return parts


def scatter_surface(
    name,
    bounds_min,
    bounds_max,
    count,
    item_size,
    mat,
    anchor,
    collection,
    *,
    seed_salt='scatter',
    shape='pebble',
    jitter=0.35,
):
    """Deterministically scatter grounded surface details inside [bounds_min, bounds_max] as one mesh."""
    nid = anchor['coworld_id']
    n = max(1, min(64, int(count)))
    bx0, by0, bz0 = [float(v) for v in bounds_min]
    bx1, by1, bz1 = [float(v) for v in bounds_max]
    ix, iy, iz = [max(0.01, float(v)) for v in item_size]
    bm = bmesh.new()
    try:
        for i in range(n):
            u = instance_seed(nid, f'{seed_salt}-x-{i}')
            v = instance_seed(nid, f'{seed_salt}-z-{i}')
            s = instance_rand(nid, f'{seed_salt}-s-{i}', max(0.35, 1.0 - jitter), 1.0 + jitter)
            sx = min(ix * s, bx1 - bx0) if bx1 > bx0 else ix * s
            sy = min(iy * s, by1 - by0) if by1 > by0 else iy * s
            sz = min(iz * s, bz1 - bz0) if bz1 > bz0 else iz * s
            x = (bx0 + sx * 0.5) + max(0.0, (bx1 - bx0) - sx) * u
            z = (bz0 + sz * 0.5) + max(0.0, (bz1 - bz0) - sz) * v
            y = by0 + sy * 0.5
            if shape == 'pebble':
                verts = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)['verts']
                for vert in verts:
                    vert.co = Vector((x + vert.co.x * sx, y + vert.co.y * sy, z + vert.co.z * sz))
            else:
                verts = bmesh.ops.create_cube(bm, size=1.0)['verts']
                for vert in verts:
                    vert.co = Vector((x + vert.co.x * sx, y + vert.co.y * sy, z + vert.co.z * sz))
        bm.verts.index_update()
        return _part(
            name,
            [v.co[:] for v in bm.verts],
            [tuple(v.index for v in f.verts) for f in bm.faces],
            [mat],
            anchor,
            collection,
        )
    finally:
        bm.free()


def foliage_cluster(name, lobes, mats, anchor, collection):
    """Many seeded, faceted leaf masses in one mesh, with per-lobe material slots."""
    bm = bmesh.new()
    try:
        for i, (center, radii) in enumerate(lobes):
            verts = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1)['verts']
            for j,v in enumerate(verts):
                scale = instance_rand(name, f'lobe-{i}-{j}', .83, 1.)
                v.co = Vector([x+r*c*scale for x,r,c in zip(center,radii,v.co)])
                for face in v.link_faces:
                    face.material_index = i % len(mats)
        bm.verts.index_update()
        obj = _part(name, [v.co[:] for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces],
                    mats, anchor, collection)
        for poly, f in zip(obj.data.polygons, bm.faces):
            poly.material_index = f.material_index
        return obj
    finally:
        bm.free()


def material_weathering(mat, grain_xyz, relief=.006):
    """Shape the editable noise and bump of a kit material in object metres."""
    nt = mat.node_tree
    noise = next((n for n in nt.nodes if n.type=='TEX_NOISE'),None)
    if not noise or not noise.inputs['Vector'].links:
        return
    source=noise.inputs['Vector'].links[0].from_socket
    stretch=nt.nodes.new('ShaderNodeVectorMath')
    stretch.operation='MULTIPLY'
    stretch.inputs[1].default_value=grain_xyz
    stretch.label='Grain in object space'
    nt.links.new(source,stretch.inputs[0])
    nt.links.new(stretch.outputs[0],noise.inputs['Vector'])
    for n in nt.nodes:
        if n.type=='BUMP':
            n.inputs['Distance'].default_value=relief


def _sprays(anchor, collection, size, lobes, leaves, per_lobe=54):
    # Each spray sits partly inside a lobe. Group leaf blades into one editable mesh.
    nid=anchor['coworld_id']
    verts,faces=[],[]
    for i,(center,radii) in enumerate(lobes):
        for j in range(per_lobe):
            a=math.tau*instance_seed(nid,f'angle-{i}-{j}')
            y=instance_rand(nid,f'splay-{i}-{j}',-.88,.88)
            radial=math.sqrt(1-y*y)
            axis=Vector((math.cos(a)*radial,y,math.sin(a)*radial))
            mid=Vector(center)+Vector([.93*r*t for r,t in zip(radii,axis)])
            tip=Vector([.27*r*t for r,t in zip(radii,axis)])
            side=axis.orthogonal().normalized()*min(radii)*.18
            if j%2:
                side=axis.cross(side)
            k=len(verts)
            for pos in (mid-tip,mid+side,mid+tip,mid-side,mid+side.cross(axis)*.32):
                verts.append(tuple(min(hi,max(lo,x)) for x,lo,hi in
                                   zip(pos,(-size[0]*.499,0,-size[2]*.499),(size[0]*.499,size[1],size[2]*.499))))
            faces.extend((k+t,k+(t+1)%4,k+4) for t in range(4))
    obj=_part(nid+'_leaves',verts,faces,leaves,anchor,collection)
    for poly in obj.data.polygons:
        poly.material_index=(poly.index//4)%len(leaves)


def _tree(anchor, collection, size, leaf, bark, color, level, projection, density, roughness):
    nid = anchor['coworld_id']
    w,h,d = size
    # Seeded per-instance variation inward within the approved envelope prevents uniform copy-paste trees.
    crown_h = h * instance_rand(nid, 'crown_h', .87, 1.0)
    crown_w = w * instance_rand(nid, 'crown_w', .84, 1.0)
    crown_d = d * instance_rand(nid, 'crown_d', .84, 1.0)
    r = min(crown_w, crown_d, crown_h) * instance_rand(nid, 'trunk_r', .046, .058)
    material_weathering(bark,(3.1,.32,3.1),.012)
    bend_x = instance_rand(nid, 'lean_x', -.065, .065)
    bend_z = instance_rand(nid, 'lean_z', -.065, .065)
    # Keep the root segment strictly vertical so the base sweep ring stays flat at y = 0.
    trunk_pts = [
        (0, 0, 0),
        (0, crown_h * .16, 0),
        (bend_x * crown_w, crown_h * .44, bend_z * crown_d),
        (bend_x * crown_w * .45, crown_h * .78, bend_z * crown_d * .45),
    ]
    trunk_rads = [r*1.55, r, r*.78, r*.27]
    leaves = [leaf] + [
        make_varied_pbr_material(
            nid + f'_tone{j}',
            color,
            instance_id=f'{nid}_leaf_{j}',
            roughness=roughness,
            metallic=0.0,
            bump_strength=0.09,
            color_jitter=0.14,
        )
        for j in range(3)
    ]

    def _bounded_lobe(center, radii):
        cx, cy, cz = center
        rx, ry, rz = radii
        rx = min(rx, w * .49)
        ry = min(ry, h * .45)
        rz = min(rz, d * .49)
        cx = max(-w * .495 + rx, min(w * .495 - rx, cx))
        cz = max(-d * .495 + rz, min(d * .495 - rz, cz))
        cy = max(ry + h * .02, min(h * .995 - ry, cy))
        return ((cx, cy, cz), (rx, ry, rz))

    lobes = [
        _bounded_lobe(
            (bend_x * crown_w * .35, .80 * crown_h, bend_z * crown_d * .35),
            (.23 * crown_w, .19 * crown_h, .23 * crown_d),
        )
    ]
    branches = []
    count = max(4, round({'economy': 6, 'standard': 10, 'hero': 15}[level] * density * instance_rand(nid, 'bcnt', .88, 1.12)))
    for i in range(count):
        a = i * 2.39996 + math.tau * instance_seed(nid, 'branch') + instance_rand(nid, f'ang{i}', -.22, .22)
        spread = projection * instance_rand(nid, f'span{i}', .18, .29)
        x, z = crown_w * math.cos(a) * spread, crown_d * math.sin(a) * spread
        y = crown_h * (.48 + .32 * i / count + instance_rand(nid, f'height{i}', -.045, .045))
        start = crown_h * (.32 + .28 * i / count)
        frac = max(0.0, min(1.0, (start / crown_h - .16) / .28)) if start < .44 * crown_h else max(0.0, min(1.0, (.78 - start / crown_h) / .34))
        start_x, start_z = bend_x * crown_w * frac, bend_z * crown_d * frac
        branches.append(([(start_x, start, start_z), (.69 * x, start + .34 * (y - start), .69 * z), (x, y, z)],
                         [r * .48, r * .31, r * .13]))
        lobe_s = instance_rand(nid, f'lobe_s{i}', .82, 1.12)
        lobes.append(_bounded_lobe((x, y, z), (.19 * crown_w * lobe_s, .15 * crown_h * lobe_s, .19 * crown_d * lobe_s)))
        if level != 'economy':
            lobes.append(_bounded_lobe((x * 1.22, min(crown_h * .92, y + .055 * crown_h), z * 1.22),
                                       (.13 * crown_w * lobe_s, .105 * crown_h * lobe_s, .13 * crown_d * lobe_s)))
    branch_network(nid, trunk_pts, trunk_rads, branches, bark, anchor, collection, sides=10)
    foliage_cluster(nid+'_canopy', lobes, leaves, anchor, collection)
    if level == 'hero':
        _sprays(anchor, collection, size, lobes, leaves, per_lobe=54)
    elif level == 'standard':
        _sprays(anchor, collection, size, lobes, leaves, per_lobe=20)


def _lantern(anchor, collection, size, metal, trim, color, level, projection, density):
    nid = anchor['coworld_id']
    w,h,d = size
    r = min(w,d)*.49*projection
    sides = round((6 if instance_seed(nid,'facets') < .5 else 8) * density)
    def turn(label, points, material, n=16):
        return lathe(nid+label, [(height*h, radius*r) for height,radius in points],
                     material, anchor, collection, n)
    turn('_standard',[(0,.72),(.03,.72),(.04,.55),(.08,.55),(.115,.33),(.18,.22),
                      (.64,.125),(.665,.25),(.68,.25),(.706,.62),(.72,.84)],metal)
    glass = _make_material(nid+'_diffuser', color, roughness=.19, metallic=0, instance_id=nid)
    turn('_panes',[(.72,.62),(.90,.79)],glass,sides)
    turn('_hood',[(.90,.98),(.912,.98),(.958,.26),(.97,.12),(.987,.17),(1,.055)],metal,sides)
    if level != 'economy':
        for j in range(sides):
            a = math.tau*j/sides
            points = [(math.cos(a)*q*r,y*h,math.sin(a)*q*r) for q,y in ((.685,.72),(.86,.90))]
            sweep_profile(nid+f'_stile{j}',points,[r*.056,r*.056],trim,anchor,collection,6,horizontal=True)


def _facade(anchor, collection, size, proto, spec, level, projection, density):
    # Extend the original facade without altering its window counts or entry location.
    w,h,d = size
    nid = anchor['coworld_id']
    children = list(anchor.children)
    body = next(o for o in children if o.name.startswith(nid+'_body'))
    height = max(v.co.y for v in body.data.vertices)
    if proto['parametric'].get('material_family') == 'masonry':
        material_weathering(body.data.materials[0],(.64,2.8,.64),.008)
    frames = [o for o in children if o.name.startswith(nid+'_frame')]
    if not frames:
        return
    trim = frames[0].data.materials[0]
    style = proto['parametric']
    variation = spec.get('variation') or {}
    accent = _make_material(nid+'_joinery',variation.get('accent_color') or style.get('accent_color','#4a5c68'),
                            roughness=.5,instance_id=nid)
    def add(name,dims,center,mat):
        obj = _add_box(nid+name,dims,center,mat,anchor,collection,nid)
        obj.location, obj.rotation_euler = body.location, body.rotation_euler
    if variation.get('roof_style') == 'stepped':
        # A stepped gable is a thin end wall on each side of a pitched roof.
        parapets = [o for o in children if o.name.startswith(nid+'_parapet')]
        roof = h-height
        for part in parapets:
            bpy.data.objects.remove(part, do_unlink=True)
        ridge = _add_prism_roof('pitched',nid+'_roof',w,.88*d,roof*.95,height,accent,anchor,collection,nid)
        ridge.location, ridge.rotation_euler = body.location, body.rotation_euler
        for side in (-1,1):
            steps = round(6*density)
            rise = roof/steps
            for i in range(steps):
                span = w*(1-i/steps)
                add('_gable',(span,rise*5/6,d*.055),(0,height+rise*(i+5/12),side*d*.4675),body.data.materials[0])
                add('_coping',(span,rise/6,d*.06),(0,height+rise*(i+11/12),side*d*.47),trim)
    cornice = .034*height*projection
    add('_cornice',(w,cornice,.988*d),(0,height-cornice/2,0),trim)
    if level == 'economy':
        return
    detail = variation.get('facade_detail') or style.get('facade_detail')
    for frame in frames:
        coordinates = list(zip(*(v.co[:] for v in frame.data.vertices)))
        x,y,z = [(min(c)+max(c))/2 for c in coordinates]
        width, high = [max(c)-min(c) for c in coordinates[:2]]
        side = 1 if z>0 else -1
        if y-high/2 > .001:
            add('_sill',(1.09*width,.068*high,.046*d),(x,y-.52*high,side*.474*d),trim)
        add('_lintel',(1.07*width,.055*high,.033*d),(x,y+.51*high,side*.47*d),trim)
        bars = 2 if density > 1.1 else 1
        for i in range(bars):
            add('_transom',(.81*width,.033*high,.011*d),(x,y+(.18-.36*i)*high,side*.4825*d),trim)
        if detail == 'shutters':
            for sign in (-1,1):
                add('_shutter',(.176*width,.96*high,.024*d),
                    (x+sign*.603*width,y,side*.462*d),accent)
        if level == 'hero':
            for sign in (-1,1):
                add('_reveal',(.07*width,.98*high,.022*d),(x+sign*.45*width,y,side*.476*d),trim)


def detailed_builder(spec, proto, collection, root_origin):
    proto = proto or {}
    style = proto.get('parametric') or {}
    kind = style.get('archetype')
    controls = _P6_CONTROLS.get(proto.get('id'), {})
    projection = controls.get('projection', 1.)
    # Only vary secondary form inward. Preserve envelope, floor and contact heights.
    projection *= 1 - controls.get('shape_variation', 0.) * instance_rand(spec['id'], 'profile', 0., .12)
    density = controls.get('detail_density', 1.)
    if controls:
        # Explicit instance material variants still take precedence in both builders.
        style = dict(style, roughness=controls['roughness'])
        proto = dict(proto, parametric=style)
    volumes = spec.get('volumes') or []
    if volumes and (len(volumes) != 1 or volumes[0]['kind'] != 'solid'):
        return _basic_builder(spec, proto, collection, root_origin)
    pose = volumes[0] if volumes else spec
    size = pose['size'] if volumes else [a*b for a,b in zip(spec['size'],spec['scale'])]
    level = _P6_LEVELS.get(proto.get('id'),'standard')
    if kind not in ('tree_foliage','lamp_fixture','furniture_set'):
        anchor = _basic_builder(spec, proto, collection, root_origin)
        if kind in ('pitched_building','hip_building','flat_building'):
            _facade(anchor,collection,size,proto,spec,level,projection,density)
        return anchor
    nid = spec['id']
    anchor = bpy.data.objects.new(nid, None)
    anchor.parent = root_origin
    anchor.location = Vector(spec['base'])
    anchor.rotation_euler.y = math.radians(spec.get('yaw') or 0.)
    anchor['coworld_id'] = nid
    collection.objects.link(anchor)
    variation = spec.get('variation') or {}
    style = dict(style, **spec.get('materials',{}).get(variation.get('material_variant') or spec.get('material_variant'),{}))
    color = variation.get('primary_color') or style.get('primary_color','#b89f87')
    trim = variation.get('trim_color') or style.get('trim_color','#e6dfd3')
    accent = variation.get('accent_color') or style.get('accent_color','#4a5c68')
    metallic = kind == 'lamp_fixture'
    roughness = style.get('roughness', .41 if metallic else .78)
    main = _make_material(nid+'_main',color,roughness,.68 if metallic else .02,nid)
    edge = _make_material(nid+'_trim',trim,.76,.06,nid)
    if kind == 'tree_foliage':
        _tree(anchor,collection,size,main,edge,color,level,projection,density,roughness)
    elif metallic:
        _lantern(anchor,collection,size,main,edge,accent,level,projection,density)
    else:
        w,h,d = size
        if style.get('material_family') == 'timber':
            material_weathering(main,(.18,2.6,3.6))
        bevelled_panel(nid+'_slab',(w,h*.11,d),(0,h*.945,0),main,anchor,collection)
        foot = .39 + .05*projection
        for sign in (-1,1):
            for other in (-1,1):
                sweep_profile(nid+'_leg',[(sign*w*foot,0,other*d*foot),(sign*w*.39,.89*h,other*d*.39)],
                              [.034*min(w,d),.048*min(w,d)],edge,anchor,collection,round(8*density),horizontal=True)
            bevelled_panel(nid+'_apron',(.85*w,h*.105,.065*d),(0,h*.8375,sign*d*.39),edge,anchor,collection)
    if volumes:
        inverse = Matrix.Rotation(-anchor.rotation_euler.y,3,'Y')
        offset = inverse @ (Vector(pose['base'])-anchor.location)
        for child in anchor.children:
            child.location = offset
            child.rotation_euler.y = math.radians(pose.get('yaw',0))-anchor.rotation_euler.y
    return anchor
