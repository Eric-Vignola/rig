# `rig.examples` — six rigs, built end to end

Six scripts that each build something complete with the DSL: two rail
spines (a tutorial one and the full one), a limb twist, in-betweens
between two matrices, a camera sticker rig and a looping image plane. Each is a plain module with one build function; the
`__main__` block at the bottom is its demo. The module docstrings say what
each script does and which features it leans on — read those first, then
run one.

Every `python` block on this page runs top to bottom as one script, inside
Maya or under `mayapy`. The first block is the setup. Its `world` reads
where a node is: the examples drive their nodes through
`offsetParentMatrix`, so a driven node's own channels stay at 0 and its
place is in its world matrix.

```python
from maya import standalone
try:
    standalone.initialize()          # running from mayapy; inside Maya this raises and is skipped
except Exception:
    pass
from maya import cmds
cmds.file(new=True, force=True)


def world(nodes, channel):
    """A node's world translate, rotate or scale ("t", "r", "s", or one axis: "tx", "ry" ...),
    one per node for a list or a List."""
    flag = {"t": "translation", "r": "rotation", "s": "scale"}[channel[0]]

    def one(node):
        values = [round(v, 3) + 0.0 for v in cmds.xform(str(node), query=True, worldSpace=True, **{flag: True})]
        return values if len(channel) == 1 else values["xyz".index(channel[1])]

    return [one(node) for node in nodes] if isinstance(nodes, list) else one(nodes)
```

A spine in four lines: four locators become the CVs of a curve, twelve
joints ride it.

```python
from rig import Node, List
from rig.examples import rail_spine_simple

controls = List(Node(cmds.spaceLocator()[0]) for _ in range(4))
controls.ty << [0, 5, 10, 15]                               # stacked along Y: one height each

rail   = rail_spine_simple.create_simple_rail(controls, riders=12)
riders = cmds.listRelatives(str(rail), type="joint")
print(rail, len(riders), riders[0], riders[-1])  # rail1 12 rider1 rider12
print(world(riders[-1], "t"))                    # [0.0, 15.0, 0.0]
print(Node(riders[-1]).t.get())                  # [0. 0. 0.]  -- its offsetParentMatrix places it
```

---

## Where to go next

| You want to... | Read |
|---|---|
| The language these scripts are written in | [`../README.md`](../README.md) · [`../CHEATSHEET.md`](../CHEATSHEET.md) |
| The tutorial spine, one feature at a time | [`rail_spine_simple.py`](rail_spine_simple.py) — about 100 lines of rig code |
| The full spine: closed loops, any odd degree, projection modes | [`rail_spine.py`](rail_spine.py) |
| Twist nodes between two matrices (transforms, locators, joints or cubes), the limb's twist shared out by each one's `u` | [`limb_twist.py`](limb_twist.py) |
| Nodes between two matrices, one `blend` per weight: a list of weights is rows | [`in_betweens.py`](in_betweens.py) |
| Image planes that hold their aspect and their size in frame | [`perspective_image_planes.py`](perspective_image_planes.py) |
| One plane that loops a numbered image sequence | [`image_loop.py`](image_loop.py) |
| The docstring of any of them, from a Maya prompt | `help(rail_spine_simple)` after the import |

---

## What's inside

| File | Builds | Entry point |
|---|---|---|
| `rail_spine_simple.py` | a cubic curve driven by N controls, M rider joints along it, four knobs | `create_simple_rail(position_controls, riders=10, ...)` |
| `rail_spine.py` | the same rail with closed loops, degree 1/3/5/7, per-control orient and scale, three projection modes | `create_rail(position_controls, u, ...)` |
| `limb_twist.py` | N twist nodes (transforms, locators, joints or cubes) between a start and an end matrix, slerping the two end frames by each node's `u`, with live pole axes and flips | `create_limb_twist(start_matrix, end_matrix, count=5, node_type="transform", ...)` |
| `in_betweens.py` | N nodes (transforms, locators or joints) between two matrices, each blending them by its live `weight`: one `blendMatrix` per node | `create_in_betweens(start_matrix, end_matrix, count=3, weights=None, node_type="transform", ...)` |
| `perspective_image_planes.py` | a camera plus N image planes under it, each shaped to its image and sized by its distance | `create_setup(camera, count, ...)` |
| `image_loop.py` | one plane facing +Z that loops a numbered image sequence forever | `create_plane(image_dir, name="image_loop", target_size=10.0)` |
| `images/` | `dog1.jpg` … `dog5.jpg` — a fixture both image scripts can eat | |
| `images/fuse/` | `before.png` and `after.png`: `rail_spine.py`'s node graph without and with `rig.fuse()`, the two pictures the root README shows | |
| `ye_olde_lerp.gif` | the animation the root README embeds | |
| `__init__.py` | empty; it makes `rig.examples` importable | |

Every builder returns rig objects, never strings: the rail's `Transform`
node, a `namedtuple` of nodes and `List`s for the limb twist and the
image rigs, a `List` of nodes for the in-betweens.

### Which language features each one showcases

| Feature | `rail_spine_simple` | `rail_spine` | `limb_twist` | `perspective_image_planes` | `image_loop` | `in_betweens` |
|---|---|---|---|---|---|---|
| `with container("name"):` — a scoped utility graph | yes | yes | yes | yes | yes | yes |
| `container.add(node)` — enrol a node made outside the scope | | | | yes | yes | |
| `rc.*` — `maya.cmds` returning nodes / `List` (`rc.curve`, `rc.polyPlane`, `rc.parent`) | yes | yes | yes | yes | yes | yes |
| `rn.*` — node factories with attribute kwargs (`rn.motionPath()`, `rn.file()`, `rn.curveInfo()`) | yes | yes | yes | yes | yes | yes |
| `node << Float("x", min=0, max=1) << value << lock` spec injection | `Float` | `Float`, `Enum` | `Float`, `Enum` | `Float`, `Int`, `Enum`, `String` | `Float`, `Int`, `String` | `Float` |
| `plug << lock`, `plug << hide` | `hide` | both | | both | `lock` | |
| `List(controls).wm * rail.wim` — broadcast matrix multiply | yes | yes | | | | |
| `rail_shape.cv[:] << matrices` — matrix-to-CV shorthand | yes | yes | | | | |
| `rider.offsetParentMatrix << matrix` — a matrix drives a node with no `decomposeMatrix` (its channels stay at 0) | yes | yes | yes | | | yes |
| `plug.get()` — the `getAttr` idiom | yes | yes | yes | | demo | demo |
| `matrix.axis`, `matrix.multiply(local=True)`, `matrix.decompose` | axis, multiply | multiply, decompose | multiply | | | |
| `matrix.aim`, `to_quaternion`, `matrix.compose`, `matrix.translation` — an aim frame, and a matrix from a quaternion and a point | `compose` | | yes | | | |
| `quaternion.from_axis_angle`, `quaternion.pow` — a turn as a quaternion, and a share of it | yes | | | | | |
| `normalize`, `dist` — cross-type dispatch verbs | `normalize` | both | `normalize` | `dist` | | |
| `lerp`, `slerp`, `elerp`, `interpolate.sequence(method=...)` | `lerp` | `slerp`, `elerp`, `sequence` | `lerp`, `slerp` (quaternions) | | | `blend` |
| A list is rows — `matrix.axis([wm0, wm1])`, `rf.choice(..., selector=[...])`, `rf.condition([t0, t1], -1, 1)`, `matrix.aim(v, [up0, up1])`: one call per element | `matrix.axis` | | yes | | | |
| A `List` of values is rows — `slerp(a, b, twists.u)`, `blend(a.wm, b.wm, nodes.weight)`: one call per node | | | yes | | | yes |
| A `List` takes one value for all, or one each — `ends.parameter << [0, 1]`, `controls.ty << [0, 5, 10, 15]`, `List([t.tx, t.ty, t.s]) << lock << hide`, `twists << Float("u") << weights` | yes | yes | yes | yes | | yes |
| `condition(a > b, x, y)` — comparisons build `condition` nodes | `rf.condition` | yes | `rf.condition` | yes | yes | |
| `rf.choice`, `rf.clamp`, `rf.cumsum`, `rf.rev`, `rf.max`, `rf.abs` | | choice, clamp, cumsum, rev | choice | choice, clamp, rev, max, abs | rev | |
| `rf.frame()` and `%` — scene time and modulo | | `%` | | both | both | |
| `trigonometry.atand`, `trigonometry.sind` — degree variants, no conversion nodes | | | | yes | | |
| `constant(0)` — a literal that must be a plug | | yes | | yes | | |
| `Lambert.create(name=..., ...)` — a new material network; `shape << material` | | | | yes | yes | |
| `set_options(create_containers=...)` | | demo | | | | |
| `container=False` on a factory, then `rc.parent` | yes | yes | yes | yes | `container=False` only | `container=False` only |
| `Lambert.create(..., container=True)` — a per-plane look opts into the container | | | | yes | yes | |

`rc` is `rig.bridges.commands`, `rn` is `rig.bridges.nodes`, `rf` is
`rig.functions`.

---

## Running one from the Script Editor

Each script is importable with `rig`'s parent folder on `sys.path`. Import
the module and call its build function; the arguments are plain Maya names,
nodes or a `List` of either.

<!-- notest -->
```python
from rig import Node, List
from rig.bridges import commands as rc
from rig.examples import rail_spine_simple, rail_spine, limb_twist, in_betweens, perspective_image_planes, image_loop

controls = rc.ls(selection=True)                                                                     # a List of the selected controls
rail     = rail_spine_simple.create_simple_rail(controls, riders=10)
rail     = rail_spine.create_rail(controls, 20, orient_controls=controls, scale_controls=controls)
twist    = limb_twist.create_limb_twist(controls[0].wm, controls[1].wm, count=5, node_type="joint")  # .root .twists
mids     = in_betweens.create_in_betweens(controls[0].wm, controls[1].wm, count=3)                   # a List
setup    = perspective_image_planes.create_setup("camera1", 5)                                       # .camera .planes .shapes
loop     = image_loop.create_plane(image_loop.LOOP_FRAMES)                                           # .transform .shape .material .texture
```

The `__main__` block at the bottom of each file is a demo: open the file
in the Script Editor and run it, and `__name__` is `"__main__"` there, so
the demo builds. The two rail demos, the limb twist and the in-betweens demos need nothing;
the two image demos use the pictures beside them: the five photos of
`images/` (`perspective_image_planes`) and the 24 frames of `images/loop/`
(`image_loop`: a ball bouncing on a transparent background, which
`images/loop/make_loop.py` writes). `rig.run(path)` gives a script its own
`__file__`, so a copy of the examples anywhere finds its own pictures;
code pasted into the Script Editor has none, and the demos then read rig's
own `examples/` folder. Under `mayapy` the demos are not the way in:
initialise `maya.standalone` first, as the setup block at the top of this
page does, then import and call.

`debug=True` is the default on both rail builders and parents a
`polyCube` under every rider so you can see them; pass `debug=False` for
a production build. The limb twist has no `debug`: `node_type="cube"`
makes its twist nodes flat cubes, standing along their up axis, so the
twist shows.

---

## `rail_spine_simple.py` — the tutorial

A stripped-down sibling of `rail_spine` that walks through the DSL one
feature at a time, in eight numbered steps you can read in one sitting:

1. `rc.curve(d=3, p=cv_positions)` from the controls' world positions;
   the rail transform's `t` / `r` / `s` are hidden — it is only a parent.
2. `rail_shape.cv[:] << position_controls.wm * rail.wim` — every CV is
   driven live. A `List` of `worldMatrix` plugs times the rail's
   `worldInverseMatrix` lands the controls in rail space, and injecting a
   matrix into a CV extracts its translation for you. No `decomposeMatrix`
   by hand.
3. A `curveInfo` reads the live arc length; `current_length.get()`
   snapshots the build-time length as a Python float, and
   `default_length / current_length` builds the stretch ratio plug.
4. `matrix.axis([controls[0].wm, controls[-1].wm], up_axis)` and
   `normalize(...)` give the first and last control's up vector (a list of
   the two matrices is two rows: one call each). An `angleBetween` gives the axis
   and angle from one to the other, and `quaternion.from_axis_angle(...)`
   turns them into one quaternion, `turn`.
5. A `List` of two `pointOnCurveInfo` nodes sits on the curve's two ends:
   `ends.parameter << [0, 1]` gives one value each and
   `ends.turnOnPercentage << 1` one for both. `ends.position` is the two
   end points and `ends.normalizedTangent * current_length` the two end
   tangents, scaled by the live length.
6. Per rider: a joint (`container=False`, then `rc.parent`), a `uDefault`
   attribute, and the u maths — `lerp(anchored, uDefault, rail.stretch)`
   between glide and locked, then `Scale` around `pivot`, then `shift`.
7. A `motionPath` per rider whose `worldUpVector` is `first_up` turned by
   `quaternion.pow(turn, rider.uDefault)`: the rider's share of the turn,
   one `quatSlerp`, which slerps `first_up` to `last_up` along the great
   circle. The twist is frozen on the rider's *default* u so it does not
   drift as the spine deforms.
8. `rf.condition(u < 0, tangent_start * u + edge_start, ...)` extrapolates
   along the end tangents outside `[0, 1]`; `composeMatrix` assembles
   translate + rotate; `rider.offsetParentMatrix << rider_matrix.outputMatrix * rail.wim`
   drives the joint with it: no `decomposeMatrix`, and the joint's own
   channels stay at 0, free to offset it.

The knobs land on the rail transform:

| Knob | Default | Does |
|---|---|---|
| `pivot` | 0 | the u value that stays put under `stretch` and `Scale` |
| `stretch` | 0 | 0 = riders glide with the curve's length, 1 = locked to their default u |
| `Scale` | 1 | spread (> 1) or squeeze (< 1) the riders around `pivot` |
| `shift` | 0 | slide every rider along the curve |

Aim and up axis are baked in at build time (`aim_axis=1`, `up_axis=0`:
aim Y, up X); the full script makes them live enums.

```python
print(cmds.listAttr(str(rail), userDefined=True))                                # ['pivot', 'stretch', 'Scale', 'shift']
print(rail.pivot.get(), rail.stretch.get(), rail.Scale.get(), rail.shift.get())  # 0.0 0.0 1.0 0.0

mid = Node(riders[6])
print(world(mid, "t"))                                     # [0.0, 8.182, 0.0]

controls[1].tx << 10                                       # bend the spine: the riders glide with it
print(world(mid, "t"))                                     # [4.29, 6.12, 0.0]

rail.shift << 0.5                                          # push the last rider past u = 1 ...
print(world(riders[-1], "t"))                              # [0.0, 20.926, 0.0]  -- on the end tangent
```

The last rider is past the end of the curve and keeps going along its
tangent instead of piling up at the tip: that is the infinite projection
this version bakes in.

---

## `rail_spine.py` — the full rail

Everything the tutorial omits on purpose, from the original rig
`rail_spine.py`:

- **Closed loops.** `periodic=True` rolls the CV order so `u = 0` sits on
  the first control and wraps `u_translate % 1`. Degrees 1, 3, 5 and 7;
  a periodic degree-2 rail raises.
- **A live default length.** A second, hidden curve shape (`railProxy`)
  is built from the same positions and parented under the rail; a
  `curveInfo` on each gives `defaultLength`, `currentLength`,
  `stretchRatio` and `stretchDelta` as attributes you can read in the
  channel box.
- **Live axes.** `aimAxis` / `upAxis` enums and `invertAim` / `invertUp`
  toggles on the rail drive every `motionPath`.
- **Per-control orient and scale.** `orient_controls` get an `upAxis` enum
  and an `invertUp` toggle each; `rf.choice([[1,0,0],[0,1,0],[0,0,1]], selector=...)`
  picks the vector, `matrix.multiply(..., local=True)` rotates it, and
  `interpolate.sequence(u, weights, vectors, method=slerp)` blends along
  the curve. `scale_controls` do the same through `matrix.decompose(...).outputScale`
  and `method=elerp`. The weights are the cumulative arc-length ratios
  between controls (`rf.cumsum` of `dist(wm[:-1], wm[1:])`), exposed as a
  locked `u` on each control when `debug=True`.
- **Projection modes.** `rotateProjection` and `scaleProjection` are
  `Frozen:Infinite:Clamped` enums: sample at the rider's default u, at its
  live u, or at its live u clamped to the first and last control.
  `translateProjection` (`Clamped:Infinite`, open rails only) is the
  end-tangent extrapolation, along the curve's own tangent at each end;
  the hidden `uTangentStart` / `uTangentEnd` (0 and 1) say where the
  tangents are read, as 0..1 of the curve's parameter range.
- **`u` as a count or a list.** `u=20` spreads twenty riders evenly; a
  list gives each rider its own u, and a string in that list names a plug.
- **The riders fused, with rig's fuse option.** Under `set_options(fuse=True)`
  each rider's math is a `rig.fuse()` block of its own, compiled into
  `rigExpression` nodes (rig's plug-in, `rig.mll`): two per rider, one
  feeding its `motionPath` and one reading it, since a single node doing
  both would be a DG cycle. Maya's parallel evaluation runs the riders side
  by side. The file's workflow sets `fuse=False`, rig's network; turned on,
  twenty riders' 1,731 nodes become 159 (49 `rigExpression`: 40 for the
  riders, 9 for the rail).

`create_rail(position_controls, u, orient_controls=None, scale_controls=None, rail_name="rail1", rider_name="rider1", degree=3, periodic=False, aim_axis=1, up_axis=0, invert_aim=False, invert_up=False, control_up=None, invert_up_control=False, debug=True)`
returns the rail transform node. `orient_controls` and `scale_controls` must be
members of `position_controls` when there is more than one of them.

```python
cmds.file(new=True, force=True)
from rig import set_options
from rig.examples import rail_spine

set_options(create_containers=True)  # False shows the raw graph instead of railNode1
set_options(fuse=False)              # True: the riders fused into rigExpression nodes

controls = List(Node(cmds.spaceLocator()[0]) for _ in range(5))
controls.ty << [0, 5, 10, 15, 20]                          # one height each

rail = rail_spine.create_rail(
    controls, 20,                                          # twenty riders, evenly spread
    orient_controls = controls,
    scale_controls  = controls,
    degree          = 3,
    periodic        = False,
    aim_axis        = 1,
    up_axis         = 0,
)
riders = cmds.listRelatives(str(rail), type="joint")
print(len(riders), cmds.ls(type="container"))               # 20 ['railNode1']
print(cmds.listAttr(str(rail), userDefined=True))
# ['defaultLength', 'currentLength', 'stretchRatio', 'stretchDelta', 'aimAxis', 'upAxis',
#  'invertAim', 'invertUp', 'pivot', 'stretch', 'Scale', 'shift', 'scaleProjection',
#  'rotateProjection', 'translateProjection', 'uTangentStart', 'uTangentEnd']
print(cmds.listAttr(str(controls[0]), userDefined=True))  # ['u', 'upAxis', 'invertUp']
print(controls.u.get())                                   # [0.   0.25 0.5  0.75 1.  ]
print(rail.defaultLength.get(), rail.stretchRatio.get())  # 20.0 1.0
```

The demo at the bottom of the file then does this:

```python
rail.stretch         << 0            # glide
rail.scaleProjection << 2            # Clamped
controls[1].tx       << 10
controls[1].s        << [5, 0.1, 5]  # a fat, flat second control

print(round(rail.stretchRatio.get(), 4))                   # 0.8016  -- the curve got longer
mid = Node(riders[5])
print(world(mid, "t"))  # [4.436, 2.805, 0.0]
print(world(mid, "s"))  # [2.671, 0.245, 2.671]  -- elerp toward control 1
```

Twenty riders with orient and scale is about 1,600 nodes in `railNode1`
on Maya 2025. Under `mayapy` on the workstation rig is timed on it builds
in about 1.2 to 1.5 s, and the tutorial spine with 12 riders in about
0.35 s, once rig's undo plug-in is loaded (the first build of a session
adds about 0.15 to 0.2 s to load it): about 1.5x faster than the
v2.0.0a4 release on the same machine. Undoing the whole build takes
about 4,300 steps (v2.0.0a4: about 13,400), since a statement's connects
and value sets are one step. The container holds the maths; the joints
sit under the rail, outside it.

---

## `limb_twist.py` — twist nodes between two matrices

`create_limb_twist(start_matrix, end_matrix, count=5, node_type="transform", name="limbTwist1", twist_name="twist1", start_axis=1, start_invert=False, end_axis=1, end_invert=False, aim_axis=0, up_axis=1, weights=None)`
spreads `count` twist nodes from one matrix to the other (an upper arm's
`wm` and its elbow's, say) and shares the limb's twist out between them,
in five steps:

1. A root transform: the twist nodes' parent, and the home of the live
   pole knobs.
2. Each end's pole, both ends at once (a list of the two is two rows):
   `rf.choice([[1,0,0],[0,1,0],[0,0,1]], selector=[root.startAxis, root.endAxis])`
   (one choice per end, the three axes made once for both) times
   `rf.condition([root.startInvert, root.endInvert], -1, 1)`, turned
   into world space by `matrix.multiply(..., [start_matrix, end_matrix], local=True)`
   and normalized.
3. Each end's frame, built once: `matrix.aim(end - start, [start_pole, end_pole], ...)`,
   an `aimMatrix` per end aiming down the limb with its up axis toward that
   end's pole, as a quaternion (`to_quaternion`). The two frames differ only
   by a roll about the limb: the twist the nodes share.
4. Per twist node: a `u` attribute, 0 on the start and 1 on the end, from
   `weights=` or spread evenly: `twists << Float("u") << weights`.
5. `slerp(start_frame, end_frame, twists.u)` and
   `lerp(start, end, twists.u)`: `twists.u` is a List, so each is one call
   for every node (a `quatSlerp` each, a lerp each), composed into each
   node's `offsetParentMatrix`:
   `twists.offsetParentMatrix << matrix.compose(rotate=..., translate=...) * root.wim`
   (no `decomposeMatrix`: a node's own channels stay at 0, free to offset it).

| Knob | On | Default | Does |
|---|---|---|---|
| `startAxis`, `endAxis` | the root | `Y` | which axis of the start / end matrix is its pole |
| `startInvert`, `endInvert` | the root | off | flips that axis |
| `u` | each twist node | 0 to 1, evenly | where the node sits on the line, and how much of the twist it takes |

| `node_type=` | Each twist node is | Nodes per twist node |
|---|---|---|
| `"transform"` (the default) | a transform | 10 |
| `"locator"` | a locator, sized to the limb | 11 |
| `"joint"` | a joint, to skin to | 10 |
| `"cube"` | a flat cube with no history, long along its up axis and thin across: the twist shows | 11 |

The twist nodes' own aim and up axes are baked in at build time
(`aim_axis=0`, `up_axis=1`: aim X, up Y). It returns a `LimbTwist`
namedtuple, `.root` and `.twists` (a `List`). The twist between the two
ends is taken the short way, as with any slerp: past 180 degrees it flips.

```python
cmds.file(new=True, force=True)
from rig.bridges import nodes as rn
from rig.examples import limb_twist

upperarm = rn.joint(name="upperarm")
lowerarm = rn.joint(name="lowerarm")
lowerarm.t << (10, 0, 0)
lowerarm.r << (-90, 0, 0)                                     # its -Y lines up with the upper arm's Z: no twist yet

twist = limb_twist.create_limb_twist(upperarm.wm, lowerarm.wm, count=5, node_type="cube", start_axis=2, end_axis=1,
                                     end_invert=True)
print(twist.root, [str(node) for node in twist.twists])  # limbTwist1 ['twist1', 'twist2', 'twist3', 'twist4', 'twist5']
print(cmds.listAttr(str(twist.root), userDefined=True))  # ['startAxis', 'startInvert', 'endAxis', 'endInvert']
print(cmds.nodeType(str(twist.twists[0].get_shape())))   # mesh
print(twist.twists.u.get())                              # [0.   0.25 0.5  0.75 1.  ]
print(world(twist.twists, "tx"))                         # [0.0, 2.5, 5.0, 7.5, 10.0]
print(world(twist.twists, "rx"))                         # [90.0, 90.0, 90.0, 90.0, 90.0]

lowerarm.rx << 0                                              # twist the end 90 degrees about the limb
print(world(twist.twists, "rx"))                           # [90.0, 112.5, 135.0, 157.5, 180.0]

twist.twists[1].u << 0.5                                      # slide twist2 to the middle
print(world(twist.twists, "tx"))  # [0.0, 5.0, 5.0, 7.5, 10.0]
print(world(twist.twists, "rx"))  # [90.0, 135.0, 135.0, 157.5, 180.0]
```

Each twist node takes its `u`'s share of the twist: none on `twist1`, a
quarter on `twist2`, all of it on `twist5`. With `twist2` at `u = 0.5` it
sits on `twist3` and takes the same half. Flip `endInvert` and the end's
`+Y` becomes its pole: the twist runs the other way.

---

## `in_betweens.py` — nodes between two matrices

`create_in_betweens(start_matrix, end_matrix, count=3, weights=None, node_type="transform", name="inBetween1")`
puts `count` nodes between two matrices (a hip's `wm` and its knee's,
say), each at its own share of the way from one to the other. It is the
shortest rig of rows: the nodes get their weights at once,
`nodes << Float("weight", min=0, max=1) << weights`, and one call blends
the matrices for all of them,
`nodes.offsetParentMatrix << blend(start, end, nodes.weight)`.
`nodes.weight` is a `List`, so `blend` makes one `blendMatrix` per node
(rotation slerped, translation and scale lerped), and the `List` of
matrices drives the nodes' `offsetParentMatrix` one by one: no
`decomposeMatrix`, and each node's own channels stay at 0, free to offset
it. A plain list of numbers is rows the same way:
`blend(start, end, [0.25, 0.5, 0.75])` is three blends.

Without `weights=` the nodes are evenly spaced strictly between the two
matrices (three of them: 0.25, 0.5 and 0.75); each `weight` stays live.
The nodes are made at the top of the scene, as the matrices are world
ones: parent one and its `offsetParentMatrix` reads the matrix in the
parent's space.

```python
cmds.file(new=True, force=True)
from rig.bridges import nodes as rn
from rig.examples import in_betweens

start = rn.transform(name="start")
end   = rn.transform(name="end")
end.t << (10, 4, 0)
end.r << (0, 90, 0)
end.s << (2, 2, 2)

mids = in_betweens.create_in_betweens(start.wm, end.wm, count=3, node_type="locator")
print([str(node) for node in mids])                                            # ['inBetween1', 'inBetween2', 'inBetween3']
print(mids.weight.get())                                                       # [0.25 0.5  0.75]
print(world(mids, "tx"))                                                       # [2.5, 5.0, 7.5]
print(world(mids, "ry"))                                                       # [22.5, 45.0, 67.5]
print(world(mids, "sx"))                                                       # [1.25, 1.5, 1.75]
print(mids.tx.get())                                                           # [0. 0. 0.]  -- the channels stay at 0, free to offset a node
print(len(cmds.ls(type="blendMatrix")), len(cmds.ls(type="decomposeMatrix")))  # 3 0

mids[1].weight << 0.9                        # slide inBetween2 most of the way to end
print(world(mids, "tx"))                    # [2.5, 9.0, 7.5]
```

---

## `perspective_image_planes.py` — stickers on a camera

`create_setup(camera, count, name="STICKER_LAYER", default=None, parent=None, offset=10)`
builds a camera and `count` poly planes parented under it, one every
`offset` units down `-Z`. Each plane:

- takes its **aspect** from the image (`outSizeX` / `outSizeY` of a probe
  `file` node — a second one, so the size does not depend on the animated
  texture) and its **size** from its distance to the camera:
  `get_scale(aperture, focal_length, distance)` turns the camera's angle
  of view, `trig.atand(aperture / (2 * fl))`, into a width at that
  distance. The degree variants `atand` / `sind` feed Maya's angle plugs
  directly; the radian ones would insert conversion nodes.
- gets a `Lambert` of its own, full-bright (`diffuse=1`, with `color`
  and `ambientColor` both wired to the texture at creation), with
  its transparency remapped through two dials, `alpha` and `opacity`
  (`texture.outTransparency * gain + bias`, plain math nodes).
- carries its controls **on the shape**, so selecting the mesh shows them
  in the channel box:

| Attribute | Type | Does |
|---|---|---|
| `image` | `String` | the file path; `useFrameExtension` follows `sequenceType > 0` |
| `sequenceType` | `Enum` | `Static:Sequence:Looping:Ping Pong` — `rf.choice` picks the frame maths |
| `sequenceStart`, `sequenceEnd`, `sequenceOffset` | `Int` | the frame range, relative to `rf.frame()` |
| `alpha` | `Float` 0..1 | how much of the image's transparency to honour |
| `opacity` | `Float` 0..1 | a global fade |

`tx`, `ty`, `r`, `s` and `v` on each plane are locked and hidden — only
`tz` is yours. `rf.max` over the planes' aspect ratios (one plane's own,
when there is one) drives the camera's `hfa` / `vfa`; an orthographic camera is handled by
`condition(camera_shape.orthographic, ...)`.

It returns `(camera, planes, shapes)`: the camera's `Transform`, a
`List` of plane transforms and a `List` of plane shapes. Because
`shapes.image` is a `List` of plugs, `shapes.image << list_of_paths`
gives each plane its own file in one line: one path per plane (another
count is a `ValueError`, raised before a file is set).

```python
cmds.file(new=True, force=True)
import glob
import os

import rig.examples
from rig.examples import perspective_image_planes

images_dir = os.path.join(os.path.dirname(rig.examples.__file__), "images")
setup      = perspective_image_planes.create_setup("camera1", 5)

print(setup.camera, setup.planes[0], setup.shapes[0])  # camera2 mesh_STICKER_LAYER_0 mesh_STICKER_LAYER_0Shape
print(setup.planes.tz.get())                           # [-10. -20. -30. -40. -50.]
print(cmds.listAttr(str(setup.shapes[0]), userDefined=True))
# ['image', 'sequenceType', 'sequenceStart', 'sequenceEnd', 'sequenceOffset', 'alpha', 'opacity']

setup.shapes.image << sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
print([os.path.basename(p) for p in setup.shapes.image.get()])
# ['dog1.jpg', 'dog2.jpg', 'dog3.jpg', 'dog4.jpg', 'dog5.jpg']

planes = cmds.ls(type="polyPlane")
print([(round(cmds.getAttr(p + ".width"), 2), round(cmds.getAttr(p + ".height"), 2)) for p in planes])
# [(7.26, 4.84), (10.89, 14.51), (21.77, 16.31), (29.03, 29.01), (36.29, 25.28)]

from rig.nodetypes import Material
print(setup.shapes[0] >> Material(), cmds.ls(type="container"))   # [Lambert("sticker_layer_0")] ['sticker_layer_container']
```

Five images of five different aspects, five planes at five distances, all
filling the same frame.

---

## `image_loop.py` — one plane, one sequence, forever

`create_plane(image_dir, name="image_loop", target_size=10.0)` scans a
folder for image files (`png jpg jpeg tif tiff exr tga`, either case),
reads the trailing digits before the extension as the frame number
(`frame.0001.png` is frame 1), and builds one plane facing `+Z` that plays
the range on a loop. A folder with no numbers in its filenames is a single
still.

The loop is three lines of plug arithmetic:

```
cycle  = sequenceEnd - sequenceStart + 1
looped = (frame() + sequenceOffset - sequenceStart) % cycle + sequenceStart
texture.frameExtension << looped
```

On Maya 2024+ `%` is the `modulo` node, whose remainder takes the sign
of `frame() + sequenceOffset - sequenceStart` (CHEATSHEET section 7).
Before `sequenceStart` (shifted by the offset) the plane asks for frame
numbers below the sequence: a `3..6` sequence with offset 0 reads frames
`1, 2, 3, 0, 1, 2` over scene frames `-3..2`, and loops `3..6` from frame
3 on. `(x % cycle + cycle) % cycle` would loop on every frame.

The plane's largest side is `target_size`; the other side follows the
image's aspect, read from a probe `file` node so a sequence with uneven
frame sizes does not wobble. `sequenceStart` / `sequenceEnd` /
`sequenceOffset`, `alpha` and `opacity` live on the shape, exactly as in
the camera rig, plus a `sequenceName` string that feeds the texture. It
returns `(transform, shape, material, texture)`.

The `images/` folder next to the script happens to be a five-frame
sequence: `dog1.jpg` … `dog5.jpg`.

```python
cmds.file(new=True, force=True)
from rig.examples import image_loop

loop = image_loop.create_plane(images_dir, name="dogs")
print(loop)
# Output(transform=Transform("mesh_dogs"), shape=Mesh("mesh_dogsShape"), material=Lambert("dogs"), texture=DGNode("file1"))
print(loop.shape.sequenceStart.get(), loop.shape.sequenceEnd.get())   # 1 5

plane = cmds.ls(type="polyPlane")[0]
print(round(cmds.getAttr(plane + ".width"), 3), round(cmds.getAttr(plane + ".height"), 3))   # 10.0 6.667

frames = []
for t in (1, 5, 6, 7):
    cmds.currentTime(t)
    frames.append(loop.texture.frameExtension.get())
print(frames)                                               # [1, 5, 1, 2]  -- wraps after frame 5

print(loop.shape >> Material(), cmds.ls(type="container"))  # [Lambert("dogs")] ['dogs_container']
```

`image_loop.LOOP_FRAMES` is the demo's own sequence, `images/loop/`: 24 PNG
frames of a ball bouncing on a transparent background, written by
`images/loop/make_loop.py`. Their alpha is what the transparency remap
reads.

```python
cmds.file(new=True, force=True)
ball = image_loop.create_plane(image_loop.LOOP_FRAMES, name="ball")
print(ball.shape.sequenceStart.get(), ball.shape.sequenceEnd.get())  # 1 24
print(os.path.basename(ball.shape.sequenceName.get()))               # loop.0001.png
print(cmds.getAttr(f"{ball.texture}.fileHasAlpha"))                  # True
```

---

## The shading boilerplate, before and after

Both image scripts used to build their material by hand: a shader, a
shading engine, the `surfaceShader` wire, the `defaultShaderList1`
registration, then the assignment. A dozen lines, and the shading
engine's `materialInfo` never joined the container.

<!-- notest -->
```python
material = rc.shadingNode("lambert", asShader=True, name=name)
material.diffuse      << 0
material.ambientColor << 1

sg = rc.sets(
    name            = "{}SG".format(name),
    empty           = True,
    renderable      = True,
    noSurfaceShader = True,
)
sg.surfaceShader             << material.outColor
Plug("defaultShaderList1.s") << material.msg
rc.sets(shape, e=True, forceElement=sg)
```

Now, with the shader node classes of `rig.nodetypes`:

<!-- notest -->
```python
texture = rn.file()
material = Lambert.create(
    name         = name,
    container    = True,
    diffuse      = 1,
    color        = texture.outColor,
    ambientColor = texture.outColor,
)
shape                 << material
material.transparency << texture.outTransparency * gain + bias   # the material is the node: its attributes are plugs
```

`Lambert.create(name=...)` builds the shader, `<name>SG`, its
`materialInfo` and the `defaultShaderList1` link in one go, and applies
the keywords as attribute injections (a value sets `diffuse`, a plug
connects the texture into `color` and `ambientColor`). The node on the
right of `<<` then moves the shape into the engine with one
`cmds.sets(forceElement=...)`. A material is a scene-level asset and stays
out of the active container by default; `container=True` opts this
per-plane look in, so deleting the plane's container takes its look with
it. `create` always makes a new network, so a second
`create_plane(name="run")` gets its own `run1` and `run1SG` instead of
re-using `run`; `Lambert.define(name, ...)` would find `run` and share it.
The returned `Lambert` is the node the rest of the script wires textures
into; `material.get_engine()` is its shading engine.

---

## Real behaviour, verified

Verified on Maya 2025; not bugs to work around blindly.

- `create_setup("camera1", n)` on a fresh scene hands back the transform
  `camera2`, with the shape named `camera1Shape1`. That is
  `cmds.camera(name="camera1")`: the shape gets your name plus `Shape` and
  a counter, the transform gets your name with its trailing digits
  stripped and Maya's own counter appended (`name="cam7"` gives `cam1` and
  `cam7Shape1`). Use `setup.camera`, not the string you passed in.
- A second `create_setup` in the same scene builds a second setup, under
  the same `name=` or another. With the same name its planes take the
  first setup's names, each under its own camera
  (`camera4|mesh_STICKER_LAYER_0`), and Maya numbers its materials and its
  container on (`sticker_layer_2`, `sticker_layer_container1`).
  `image_loop.create_plane` can be called twice with the same name too
  (`loop_container1`, material `loop1`).
- The riders of both rails are created with `container=False` and then
  `rc.parent`ed under the rail. Maya renames a node when it is reparented,
  which would confuse the container's membership tracking; the maths sits
  inside `railNode1` / `simpleRail1`, the joints and their debug cubes sit
  outside, and `rc.parent` keeps the node object pointing at the renamed joint.
  The limb twist does the same with its root and twist nodes: its maths
  sits in `limbTwist1Setup`, and its locators and cubes stay out of it too
  (`rc.spaceLocator` and `rc.polyCube` with `container=False`; without it
  an `rc` command made inside a container scope joins the container).
- `limb_twist` takes the twist between its two ends the short way:
  twisting the end 170 degrees gives the last twist node 170, and 190
  gives it -170. `create_limb_twist` checks its arguments before it builds
  anything: a count below one, a `node_type=` that is not one of the four,
  an axis that is not 0, 1 or 2, the same aim and up axis, or weights
  that are not `count` numbers from 0 to 1 raise `ValueError` with the
  scene untouched.
- `rail_spine_simple` snapshots the default arc length with `.get()` at
  build time, so editing the controls after the build changes the stretch
  ratio; `rail_spine` keeps a hidden proxy curve shape under the rail so
  the default stays live.
- `periodic=True` with `degree=2` raises in `rail_spine`; 1, 3, 5 and 7
  are the supported degrees, and the CV roll that puts `u = 0` on the
  first control is keyed on the degree.
- Neither image script needs a plug-in: both remap the transparency with
  rig math (`texture.outTransparency * gain + bias`), with no `lookdevKit`
  `colorCorrect`. At `opacity` 0 the plane is fully transparent, whatever
  `alpha` and the image say: the material's transparency is 1 or more
  (the sum is not clamped, `1 + outTransparency`).
- `create_setup` runs without any image on disk — until `image` is set
  the planes are square, sized by the angle of view alone (`7.26` at ten
  units from a 35 mm camera), because an `outSizeX` / `outSizeY` of `0`
  is clamped to `1` by a `condition`. `create_plane` raises `ValueError`
  on a folder with no image files.
- The `__main__` demos of the two image scripts read the pictures beside
  them, `images/*.jpg` and `images/loop/`: from the script's own folder
  under `rig.run` (it gives the script its `__file__`), from
  `rig.examples`' folder when the code is pasted into the Script Editor.
- `List` reads come back as NumPy arrays (`controls.ty.get()` is
  `[ 0.  5. 10. 15.]`), and so does a compound on a single node
  (`controls[3].t.get()` is `[ 0. 15.  0.]`). A node an example drives
  through its `offsetParentMatrix` reads 0 in its channels: read its world
  transform (`world` in the setup block, `cmds.xform(..., worldSpace=True)`).
- `set_options(create_containers=False)` before a build leaves the whole
  graph loose in the scene — handy for reading it in the Node Editor, and
  what the `rail_spine` demo's comment invites you to try.

The rails read their curve with two nodes, each for the job it does best
(measured on the demos):

| Job | Node | Why |
|---|---|---|
| Spread riders evenly along the curve | `motionPath` with `fractionMode` | its `uValue` is a fraction of the arc length, within 5e-5 of it; `pointOnCurveInfo`'s `turnOnPercentage` is a fraction of the parameter range, up to 11.7 % of the length off on a bent rail |
| Place and orient a rider in one node | `motionPath` | position and frame come out of one node; `pointOnCurveInfo` plus `matrix.aim` is one more node per rider |
| Read the end point and the end tangent | `pointOnCurveInfo` | `position` and `normalizedTangent` come straight out, and at 0 and 1 the parameter and the length fraction agree |
| A tangent, normal or curvature at a given parameter | `pointOnCurveInfo` | it outputs them; `motionPath` doesn't |

Between the ends the two agree only where the parameter runs evenly along
the curve: the tutorial's straight four-CV rail does, the full rail's
straight five-CV rail is already off by 4.8 % of its length.
