# Renders the plugin artwork (assets/*.png) with Blender. All geometry is original.
#   pip install bpy pillow ;  python tools/render_ui.py [preview]
import bpy, bmesh, math, os, sys, random
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
TMP = "/tmp/render"
os.makedirs(TMP, exist_ok=True); os.makedirs(OUT, exist_ok=True)
W, H = 2163, 712                  # design units
K = 2360 / W                      # pixels per design unit (2x of an 1180 wide window)
SAMPLES = 16 if "preview" in sys.argv else 48

def lin(hexv):
    def f(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (f(hexv >> 16 & 255), f(hexv >> 8 & 255), f(hexv & 255), 1)

# ---------------------------------------------------------------- materials
def mat(name, color, metal=0.0, rough=0.4, coat=0.0, emit=0.0, grain=0.0, scale=60, stretch=None, vary=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = lin(color)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    if emit:
        b.inputs["Emission Color"].default_value = lin(color)
        b.inputs["Emission Strength"].default_value = emit
    if grain or vary:
        tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        if stretch: mp.inputs["Scale"].default_value = stretch
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
        nz.inputs["Scale"].default_value = scale; nz.inputs["Detail"].default_value = 3
        if grain:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = grain; bp.inputs["Distance"].default_value = 0.02
            nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
            nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        if vary:
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = 0.3; mr.inputs["From Max"].default_value = 0.7
            mr.inputs["To Min"].default_value = rough - vary; mr.inputs["To Max"].default_value = rough + vary
            nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
            nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    return m

# ---------------------------------------------------------------- geometry
def link(me, name, m, smooth=True):
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    me.materials.append(m)
    if smooth:
        for p in me.polygons: p.use_smooth = True
        me.set_sharp_from_angle(angle=math.radians(35))
    return ob

def bevel(ob, width, seg=4):
    md = ob.modifiers.new("b", "BEVEL"); md.width = width; md.segments = seg
    md.limit_method = "ANGLE"; md.angle_limit = math.radians(35); md.harden_normals = False

def prism(pts, z0, z1, m, bev=0.0, seg=4):
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, z0)) for x, y in pts]
    f = bm.faces.new(vs)
    r = bmesh.ops.extrude_face_region(bm, geom=[f])
    for v in [e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)]: v.co.z = z1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("p"); bm.to_mesh(me); bm.free()
    ob = link(me, "p", m)
    if bev: bevel(ob, bev, seg)
    return ob

def rrpts(x0, y0, x1, y1, r, n=8):
    pts = []
    for cx, cy, a in ((x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)):
        for i in range(n + 1):
            t = math.radians(a + 90 * i / n); pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return pts

def box(px0, py0, px1, py1, rad, z0, z1, m, bev=0.02):
    """rounded box given in design pixels (y down)"""
    return prism(rrpts(px0 / 100, -py1 / 100, px1 / 100, -py0 / 100, rad / 100), z0, z1, m, bev)

def lathe(profile, m, seg=160, flute=None, at=(0, 0), bev=0.0):
    """solid of revolution; profile = [(radius, z)] bottom to top; flute(theta) scales the radius"""
    bm = bmesh.new(); rings = []
    for r, z in profile:
        ring = []
        for i in range(seg):
            t = 2 * math.pi * i / seg
            s = flute(t) if flute else 1.0
            ring.append(bm.verts.new((r * s * math.cos(t), r * s * math.sin(t), z)))
        rings.append(ring)
    for a, b in zip(rings, rings[1:]):
        for i in range(seg):
            bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i]))
    bm.faces.new(rings[-1]); bm.faces.new(list(reversed(rings[0])))
    me = bpy.data.meshes.new("l"); bm.to_mesh(me); bm.free()
    ob = link(me, "l", m); ob.location = (at[0], at[1], 0)
    if bev: bevel(ob, bev, 3)
    return ob

def screw(px, py, r, z, m, angle):
    x, y, r = px / 100, -py / 100, r / 100
    lathe([(r * 1.28, z), (r * 1.25, z + 0.035), (r * 1.08, z + 0.045)], M["washer"], 64, at=(x, y))
    head = lathe([(r, z + 0.03), (r, z + 0.09), (r * 0.9, z + 0.15), (r * 0.62, z + 0.19), (r * 0.25, z + 0.205)],
                 m, 64, at=(x, y))
    for k in (0, 1):
        a = angle + k * math.pi / 2
        c, s = math.cos(a), math.sin(a); L, T = r * 0.68, r * 0.17
        cut = prism([(x + c * L - s * T, y + s * L + c * T), (x - c * L - s * T, y - s * L + c * T),
                     (x - c * L + s * T, y - s * L - c * T), (x + c * L + s * T, y + s * L - c * T)],
                    z + 0.09, z + 0.4, M["slot"])
        cut.hide_render = True; cut.hide_viewport = True
        md = head.modifiers.new("c", "BOOLEAN"); md.operation = "DIFFERENCE"; md.object = cut; md.solver = "EXACT"

# ---------------------------------------------------------------- scene
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.55, 0.57, 0.62, 1); bg.inputs["Strength"].default_value = 0.55
    sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 2.4; sun.angle = math.radians(28)
    sun.color = (1.0, 0.96, 0.91)
    so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so)
    so.rotation_euler = Vector((0.45, -0.72, -0.62)).to_track_quat("-Z", "Y").to_euler()
    return sc

def area(px, py, z, energy, size, color=(1, 1, 1)):
    l = bpy.data.lights.new("a", "AREA"); l.energy = energy; l.size = size; l.color = color
    o = bpy.data.objects.new("a", l); bpy.context.collection.objects.link(o)
    o.location = (px / 100, -py / 100, z)
    o.visible_camera = False

def camera(sc, cx, cy, wpx, hpx):
    cam = bpy.data.cameras.new("c"); cam.type = "ORTHO"; cam.ortho_scale = max(wpx, hpx) / 100
    o = bpy.data.objects.new("c", cam); sc.collection.objects.link(o); sc.camera = o
    o.location = (cx / 100, -cy / 100, 20)
    sc.render.resolution_x = round(wpx * K); sc.render.resolution_y = round(hpx * K)

def render(sc, path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return Image.open(path).convert("RGBA")

M = {}
def materials():
    M.update(
        alu=mat("alu", 0x8d8b86, 1.0, 0.36, grain=0.25, scale=5, stretch=(1, 45, 1), vary=0.08),
        face=mat("face", 0x26272c, 0.35, 0.50, grain=0.35, scale=55),
        module=mat("module", 0x4a535c, 0.55, 0.46, grain=0.30, scale=60),
        screw=mat("screw", 0x77767a, 1.0, 0.30),
        washer=mat("washer", 0x9a9894, 1.0, 0.38),
        slot=mat("slot", 0x08080a, 0.2, 0.7),
        groove=mat("groove", 0x0b0b0d, 0.0, 0.6),
        bake=mat("bake", 0x17171a, 0.0, 0.26, coat=0.35),
        bake2=mat("bake2", 0x222226, 0.0, 0.38, grain=0.15, scale=40),
        white=mat("white", 0xf1ede2, 0.0, 0.45),
        line=mat("line", 0x101012, 0.0, 0.5),
        cream=mat("cream", 0xf2e4b8, 0.0, 0.6, emit=0.18),
        silver=mat("silver", 0xc4c3bf, 1.0, 0.30, grain=0.12, scale=30),
        grey=mat("grey", 0x6d7176, 0.25, 0.34, coat=0.2),
        orange=mat("orange", 0xf06a12, 0.0, 0.30, coat=0.4),
        redoff=mat("redoff", 0x74160f, 0.0, 0.20, coat=0.7),
        redon=mat("redon", 0xff3220, 0.0, 0.22, coat=0.6, emit=0.55),
        lampoff=mat("lampoff", 0x203418, 0.0, 0.12, coat=1.0),
        lampon=mat("lampon", 0x9dff55, 0.0, 0.15, coat=1.0, emit=1.6))

# ---------------------------------------------------------------- static panel
SCREWS = [(50, 46), (2113, 46), (50, 262), (2113, 262), (50, 360), (2113, 360), (50, 646), (2113, 646)]

def panel():
    sc = reset(); materials(); random.seed(7)
    box(-20, -20, W + 20, H + 20, 2, -0.6, -0.35, M["groove"])
    for y0, y1 in ((4, 308), (317, 700)):
        box(12, y0, W - 12, y1, 16, -0.3, 0.0, M["alu"], 0.07)
        box(82, y0 + 11, W - 82, y1 - 11, 12, -0.06, 0.07, M["groove"], 0.01)
        box(86, y0 + 15, W - 86, y1 - 15, 10, 0.0, 0.14, M["face"], 0.05)
    for x, y in SCREWS: screw(x, y, 23, 0.0, M["screw"], random.uniform(0, 1.5))
    for x in (789, 1897): box(x - 2, 40, x + 2, 274, 1, 0.1, 0.147, M["silver"], 0.005)
    # limiter module
    box(516, 331, 1694, 685, 10, 0.1, 0.27, M["module"], 0.05)
    for x, y in ((552, 368), (552, 648), (1664, 368), (1664, 648)):
        screw(x, y, 14, 0.27, M["screw"], random.uniform(0, 1.5))
    box(898, 362, 901, 650, 1, 0.25, 0.277, M["silver"], 0.004)
    # meter: bakelite frame around a recessed dial
    outer, inner = (1145, 352, 1625, 664), (1175, 381, 1595, 590)
    box(outer[0], outer[1], outer[2], inner[1], 4, 0.27, 0.62, M["bake2"], 0.07)
    box(outer[0], inner[3], outer[2], outer[3], 4, 0.27, 0.62, M["bake2"], 0.07)
    box(outer[0], inner[1] - 6, inner[0], inner[3] + 6, 2, 0.27, 0.619, M["bake2"], 0.05)
    box(inner[2], inner[1] - 6, outer[2], inner[3] + 6, 2, 0.27, 0.619, M["bake2"], 0.05)
    box(inner[0] - 4, inner[1] - 4, inner[2] + 4, inner[3] + 4, 6, 0.27, 0.33, M["cream"], 0.0)
    for x, y in ((1166, 374), (1604, 374), (1166, 632), (1604, 632), (1385, 628)):
        screw(x, y, 13, 0.62, M["screw"], random.uniform(0, 1.5))
    # limiter button socket
    box(936, 428, 1078, 578, 14, 0.27, 0.46, M["bake2"], 0.05)
    box(948, 440, 1066, 566, 8, 0.40, 0.465, M["groove"], 0.005)
    # lamp bezel and bypass socket
    lathe([(0.21, 0.14), (0.20, 0.23), (0.15, 0.25)], M["silver"], 64, at=(19.98, -1.66))
    lathe([(0.29, 0.14), (0.28, 0.21), (0.24, 0.23)], M["silver"], 64, at=(19.98, -2.49))
    area(300, -150, 5, 130, 4.0); area(1500, 250, 6, 70, 6.0, (0.85, 0.9, 1.0))
    camera(sc, W / 2, H / 2, W, H)
    return render(sc, TMP + "/panel.png")

# ---------------------------------------------------------------- controls
def bar_knob(r, skirt_knurl):
    """black bakelite pointer knob; returns the parts that turn"""
    parts = []
    if skirt_knurl:
        parts.append(lathe([(r * 1.12, 0.02), (r * 1.12, 0.13), (r * 1.03, 0.18), (r * 0.80, 0.20)], M["bake2"], 360,
                           flute=lambda t: 1 + 0.022 * math.cos(72 * t)))
    else:
        parts.append(lathe([(r * 1.10, 0.02), (r * 1.10, 0.07), (r * 1.0, 0.12)], M["bake2"], 128))
    parts.append(lathe([(r * 0.93, 0.05), (r * 0.90, 0.30), (r * 0.84, 0.40), (r * 0.72, 0.44)], M["bake"], 128, bev=0.025))
    w, L = r * 0.25, r * 1.0
    pts = [(-w, -L * 0.93), (-w * 0.65, -L), (w * 0.65, -L), (w, -L * 0.93), (w, L * 0.70), (w * 0.34, L * 1.04),
           (-w * 0.34, L * 1.04), (-w, L * 0.70)]
    parts.append(prism(pts, 0.36, 0.70, M["bake"], r * 0.09, 4))
    parts.append(prism([(-r * 0.052, r * 0.18), (r * 0.052, r * 0.18), (r * 0.04, r * 0.92), (-r * 0.04, r * 0.92)],
                       0.69, 0.708, M["white"], 0.004, 2))
    return parts

def threshold_knob(r):
    """silver skirt with an index line, fluted grey grip, orange cap with a black dot"""
    parts = [lathe([(r, 0.02), (r, 0.10), (r * 0.965, 0.15), (r * 0.72, 0.19)], M["silver"], 160, bev=0.012)]
    parts.append(prism([(-r * 0.022, r * 0.70), (r * 0.022, r * 0.70), (r * 0.022, r * 0.955), (-r * 0.022, r * 0.955)],
                       0.12, 0.197, M["line"]))
    flute = lambda t: 1 - 0.075 * abs(math.sin(10 * t)) ** 0.5 + 0.04
    parts.append(lathe([(r * 0.68, 0.14), (r * 0.66, 0.45), (r * 0.60, 0.54), (r * 0.52, 0.56)], M["grey"], 400,
                       flute=flute, bev=0.015))
    parts.append(lathe([(r * 0.47, 0.50), (r * 0.47, 0.62), (r * 0.44, 0.66), (r * 0.30, 0.68)], M["orange"], 128, bev=0.012))
    parts.append(lathe([(r * 0.07, 0.66), (r * 0.07, 0.688)], M["line"], 48, at=(0, r * 0.32)))
    return parts

def catcher(half, z):
    p = prism([(-half, -half), (half, -half), (half, half), (-half, half)], z - 0.05, z, M["face"])
    p.is_shadow_catcher = True

def fade(img, side, reach):
    """keep the cast shadow near the knob so it never dims the lettering around the dial"""
    a = np.asarray(img).astype(np.float32).copy()
    n = a.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    d = np.hypot(x - (n - 1) / 2, y - (n - 1) / 2) * side / n     # design units from the centre
    k = np.clip((reach * 1.40 - d) / (reach * 0.38), 0, 1)
    a[..., 3] *= np.where(d > reach, k * k, 1)
    return Image.fromarray(a.astype(np.uint8), "RGBA")

def strip(name, side, angles, build, reach, floor=0.0):
    """one frame per angle (degrees clockwise from twelve o'clock), light stays put"""
    sc = reset(); materials()
    parts = build()
    pivot = bpy.data.objects.new("pivot", None); sc.collection.objects.link(pivot)
    for p in parts:
        p.parent = pivot
    catcher(side / 200, floor)
    area(-260, -300, 4, 70, 3.0)
    camera(sc, 0, 0, side, side)
    frames = []
    for i, a in enumerate(angles):
        pivot.rotation_euler.z = -math.radians(a)
        frames.append(fade(render(sc, f"{TMP}/{name}{i}.png"), side, reach))
    s = frames[0].width
    sheet = Image.new("RGBA", (s, s * len(frames)))
    for i, f in enumerate(frames): sheet.paste(f, (0, s * i))
    sheet.save(f"{OUT}/{name}.png", optimize=True)
    print("strip", name, len(frames), s, flush=True)

def steps(n): return [-135 + 270 * i / (n - 1) for i in range(n)]
BW = [-135 + 270 * ((v - 1) / 8 if v < 5 else 0.5 + (v - 5) / 10) for v in range(1, 11)]

def controls():
    strip("knob", 200, steps(11), lambda: bar_knob(0.60, False), 67)
    strip("bandwidth", 200, BW, lambda: bar_knob(0.60, False), 67)
    strip("sel5", 180, steps(5), lambda: bar_knob(0.50, False), 56)
    strip("sel11", 180, steps(11), lambda: bar_knob(0.50, False), 56)
    strip("output", 236, steps(37), lambda: bar_knob(0.70, True), 79)
    strip("threshold", 236, steps(19), lambda: threshold_knob(0.86), 89)

    def button(name, side, build, states, floor):
        frames = []
        for i, m in enumerate(states):
            sc = reset(); materials(); build(m); catcher(side / 200, floor)
            if m == "redon": area(0, 0, 1.6, 4, 0.8, (1.0, 0.25, 0.15))
            camera(sc, 0, 0, side, side)
            frames.append(render(sc, f"{TMP}/{name}{i}.png"))
        s = frames[0].width
        sheet = Image.new("RGBA", (s, s * len(frames)))
        for i, f in enumerate(frames): sheet.paste(f, (0, s * i))
        sheet.save(f"{OUT}/{name}.png", optimize=True)

    button("limit", 150, lambda m: prism(rrpts(-0.55, -0.59, 0.55, 0.59, 0.10), 0.02, 0.50, M[m], 0.17, 8),
           ["redoff", "redon"], 0.0)
    button("bypass", 80, lambda m: lathe([(0.21, 0.02), (0.21, 0.16), (0.18, 0.22), (0.09, 0.25)], M["silver"], 64),
           ["silver"], 0.0)
    button("lamp", 60, lambda m: lathe([(0.15, 0.0), (0.14, 0.05), (0.10, 0.11), (0.05, 0.14)], M[m], 64),
           ["lampoff", "lampon"], 0.0)

# ---------------------------------------------------------------- lettering
FONTS = "/usr/share/fonts/opentype/inter/"
INK = (236, 232, 222, 255)
PRINT = (34, 28, 20, 255)

def font(size, weight="SemiBold"):
    return ImageFont.truetype(FONTS + f"Inter-{weight}.otf", round(size * K))

def lettering(img):
    img = img.copy()
    d = ImageDraw.Draw(img)
    P = lambda x, y: (x * K, y * K)

    def text(x, y, s, size=24, weight="SemiBold", color=INK, shadow=True, track=0.0, anchor="mm"):
        f = font(size, weight)
        if track:
            widths = [d.textlength(c, font=f) + track * K for c in s]
            cx = x * K - (sum(widths) - track * K) / 2
            for c, w in zip(s, widths):
                if shadow: d.text((cx + 1.5, y * K + 2), c, font=f, fill=(0, 0, 0, 170), anchor="lm")
                d.text((cx, y * K), c, font=f, fill=color, anchor="lm"); cx += w
            return
        if shadow: d.text((x * K + 1.5, y * K + 2), s, font=f, fill=(0, 0, 0, 170), anchor=anchor)
        d.text((x * K, y * K), s, font=f, fill=color, anchor=anchor)

    def dial(x, y, r, angles, labels, size=21, gap=25):
        for a, label in zip(angles, labels):
            t = math.radians(a); s, c = math.sin(t), -math.cos(t)
            d.line([P(x + s * r, y + c * r), P(x + s * (r + 9), y + c * (r + 9))], fill=INK, width=round(2.6 * K))
            if label: text(x + s * (r + gap), y + c * (r + gap), label, size)

    ten = [str(i) for i in range(11)]
    for x, title in ((190, "LOW\nFREQUENCY"), (418, "LOW BOOST"), (648, "LOW ATTEN"), (913, "HIGH\nFREQUENCY"),
                     (1140, "HIGH BOOST"), (1352, "BANDWIDTH"), (1578, "HIGH ATTEN"), (1788, "ATTEN SEL")):
        lines = title.split("\n")
        for i, s in enumerate(lines):
            text(x, 58 + (i - (len(lines) - 1) / 2) * 27 - (4 if len(lines) > 1 else 0), s, 23, "Bold")
    for x in (418, 648, 1140, 1578): dial(x, 191, 70, steps(11), ten)
    dial(1352, 191, 70, BW, [str(i) for i in range(1, 11)])
    dial(190, 191, 62, steps(5), ["20", "30", "60", "90", "120"])
    dial(913, 191, 62, steps(11), ["1k", "1.5k", "2k", "3k", "4k", "5k", "8k", "10k", "12k", "14k", "16k"], 19, 27)
    dial(1788, 191, 62, steps(5), ["4k", "8k", "12k", "16k", "20k"])

    text(2000, 76, "ML EQ", 46, "ExtraBold")
    text(2000, 118, "PROGRAM EQUALIZER", 14, "SemiBold")
    text(1998, 203, "EQ IN", 19, "Bold")
    text(1998, 287, "BYPASS", 19, "Bold")

    text(300, 488, "ML AUDIO", 44, "Bold", track=2)
    d.line([P(185, 534), P(415, 534)], fill=(236, 232, 222, 120), width=round(2 * K))
    for i, s in enumerate(("VINTAGE", "COMPRESSION", "LIMITER")):
        text(300, 562 + i * 25, s, 17, "Medium", track=5)

    text(732, 366, "THRESHOLD dB", 25, "Bold")
    dial(732, 522, 94, steps(19), ["-18" if i == 0 else "-12" if i == 6 else "-6" if i == 12 else "0" if i == 18 else ""
                                   for i in range(19)], 23, 33)
    text(1007, 397, "LIMITER", 25, "Bold")
    text(1007, 619, "50 ms", 24, "Bold")
    text(1890, 366, "OUTPUT dB", 25, "Bold")
    out = {0: "-24", 9: "-15", 18: "-6", 24: "0", 33: "+9", 36: "+12"}
    dial(1890, 522, 88, steps(37)[::3], [out.get(i, "") for i in range(0, 37, 3)], 23, 32)

    # meter scale: same geometry as Plugin.cpp draws the needle with
    px, py, R, sweep = 1385, 644, 200, 0.80
    def pt(db, r):
        a = -sweep + 2 * sweep * db / 20
        return (px + r * math.sin(a), py - r * math.cos(a))
    d.line([P(*pt(i / 5, R)) for i in range(101)], fill=PRINT, width=round(3 * K), joint="curve")
    for db in range(0, 21, 2):
        major = db % 4 == 0
        d.line([P(*pt(db, R)), P(*pt(db, R + (19 if major else 10)))], fill=PRINT, width=round((3.4 if major else 2) * K))
        if major: text(*pt(db, R + 36), str(db), 27, "Bold", PRINT, False)
    text(1385, 524, "GAIN REDUCTION dB", 22, "Bold", PRINT, False)
    return img

def finish(panel_img):
    img = lettering(panel_img)
    bg = Image.new("RGB", img.size, (10, 10, 12)); bg.paste(img, (0, 0), img)
    bg.save(f"{OUT}/panel.png", optimize=True)

if __name__ == "__main__":
    if "letters" not in sys.argv: panel()
    finish(Image.open(TMP + "/panel.png").convert("RGBA"))
    if "panel" not in sys.argv and "letters" not in sys.argv: controls()
