# `rig.nodetypes` — cheatsheet

Copy-paste recipes for the node classes the `rig` DSL is made of: every
class in `rig.nodetypes`, the `Attribute` wrapper, the name helpers,
`Axis` and the bundled undo plug-in. The blocks run top to
bottom as one script and share a namespace — the **Setup** block comes first,
and each section that wants a clean scene starts with `cmds.file(new=True, force=True)`.
A `print`'s comment is what it prints; where Maya 2027 prints otherwise, the comment adds
`-- Maya 2027: ...`. Its default shader is `openPBR_shader1`, an `OpenPBRSurface`
(`standardSurface1` is still there, feeding no engine).

Concepts, the resolution rules and the verified behaviour live in [`README.md`](README.md).

## Contents

| # | Section | Covers |
|---|---|---|
| — | [Setup](#setup) | mayapy / Maya bootstrap, the imports |
| 1 | [One node, two attribute spellings](#1-one-node-two-attribute-spellings) | `Node(x)` is the typed node, `node.<attr>` (`Plug`) vs `find_attr` (`Attribute`), `get_node()`, keys |
| 2 | [`Node` — resolution and registration](#2-node--resolution-and-registration) | what a name resolves to, `create`, `find_all`, the three verbs (refer / define / create), `exists`, the errors, a custom node type |
| 3 | [`DGNode`](#3-dgnode) | identity, rename, namespace, attributes, connections, lifecycle, `lock()` / `unlock()` / `is_locked()`, equality |
| 4 | [`DAGNode`](#4-dagnode) | parents, children, shapes, bounding box, deformers |
| 5 | [`Attribute`](#5-attribute) | get / set, one number on a compound, a `List` of plugs' `set`, `lock()` / `unlock()`, `>>` and `//` on `find_attr` results, typed arrays, multis, slicing with list keys, components |
| 6 | [`Transform`](#6-transform) | shapes, matrices, pivots, `duplicate_geometry`, `serialize`, hierarchies, `save_hierarchy` / `load_hierarchy` (files), a `ClipData` built and keyed, `serialize_clip` (a range of frames), `serialize_hierarchy(bindpose=True)` |
| 7 | [`Joint`](#7-joint) | skeleton traversal, duplicate / rename a chain, orients, skinclusters |
| 8 | [`Geometry` — component tags](#8-geometry--component-tags) | `get_injection_node()`, add / set / query / serialize, `tag_references` |
| 9 | [`Mesh`](#9-mesh) | points, UV sets, `serialize` / `create` (the hard edges and locked normals back, the first colour set too; `transform=`: a shape under an existing transform), `save` / `load` (files: the class creates, a mesh updates), paintable maps, colour sets, materials, transfer |
| 10 | [`NurbsCurve` and `NurbsSurface`](#10-nurbscurve-and-nurbssurface) | CV counts, points, `serialize`, 2-D tags, `NurbsCurve.create`, `NurbsSurface.create` (`transform=`: a shape under an existing transform), `save` / `load` (files) |
| 11 | [`Deformer` and `SkinCluster`](#11-deformer-and-skincluster) | geometries, influences, weights as `(V, I)` arrays, `SkinData` round trips, `connect_bind_pre_matrix`, `save` / `load` (files) |
| 12 | [`BlendShape`](#12-blendshape) | targets by name or index, `MorphData` and `MorphList` in and out, rebuild, `save` / `load` (files) |
| 13 | [`ObjectSet`](#13-objectset) | `define`, members and components |
| 14 | [`ShadingEngine` and the shaders](#14-shadingengine-and-the-shaders) | `for_material`, `x << sg`, `get_face_members`; `Blinn` / `Lambert` / ... / `Material`, the network verbs |
| 15 | [`DisplayLayer`](#15-displaylayer) | `define`, `of`, exclusive membership, `Layer is DisplayLayer` |
| 16 | [`Choice`](#16-choice) | data types that follow the selector; inputs that take any plug whole, and a number |
| 17 | [`Follicle`](#17-follicle) | rivet a transform to a mesh |
| 18 | [`Reference`](#18-reference) | file references and their namespaces, locks on reference and referenced nodes |
| 19 | [Name helpers](#19-name-helpers) | short names, suffixes, component range strings |
| 20 | [`cmds` results as typed nodes, and `Axis`](#20-cmds-results-as-typed-nodes-and-axis) | casting `maya.cmds` results with `Node`; the mirror axis |
| 21 | [`plugins` — `load_plugin` and undo](#21-plugins--load_plugin-and-undo) | `rigUndoableAPICommand`: your own API edit as one undo step, and its rules |
| 22 | [`AnimCurve` and the curve classes](#22-animcurve-and-the-curve-classes) | refer, the cast, `create` / `define` with keys, `get_keys` / `set_keys` / `get_key_count` / `evaluate`, `AnimCurve.of`, keys from the class call |

---

## Setup

Runs from `mayapy` or inside Maya. Under `mayapy`, `standalone.initialize()`
boots the scene; inside Maya it raises and is skipped.

```python
from maya import standalone
try:
    standalone.initialize()          # running from mayapy; inside Maya this raises and is skipped
except Exception:
    pass
from maya import cmds
cmds.file(new=True, force=True)

import numpy as np

from rig import Node
from rig.bridges import commands as rc
from rig.nodetypes import (
    Attribute, Axis, BlendShape, Choice, DAGNode, DGNode, DisplayLayer, Follicle,
    Geometry, Joint, Mesh, NurbsCurve, NurbsSurface, ObjectSet, Reference,
    ShadingEngine, SkinCluster, Transform,
)
from rig.nodetypes.deformer import Deformer, tag_references
from rig.nodetypes.dg_node import get_short_name
from rig.nodetypes.geometry import iter_component_ranges, iter_component_tokens
from rig.nodetypes.joint import replace_suffix
from rig.nodetypes.mesh import ColorSet
from rig.plugins import bundled_plugin_path, load_plugin

print(cmds.about(version=True))
```

`rig.nodetypes` re-exports the classes, `Attribute` and `Axis`.
`Deformer`, `tag_references`, `ColorSet` and the name helpers come from
their own modules (`deformer`, `mesh`, `dg_node`, `geometry`, `joint`),
and `load_plugin` from `rig.plugins`.

---

## 1. One node, two attribute spellings

The DSL node *is* the typed node: `Node(x)` returns the `Transform`, the
`Mesh`, ... itself, so the typed methods are right there, and `node >> None`
is the node.

```python
cube = rc.polyCube(name="cube", ch=False)[0]  # a Transform
xf   = cube >> None                           # the same node
print(repr(cube), xf is cube, Node(cube) is cube)  # Transform("cube") True True
print(type(Node("cubeShape")).__name__)            # Mesh

print(cube.get_shapes())                           # [Mesh("cubeShape")]
print(cube.get_shape().get_materials())            # [StandardSurface("standardSurface1")] -- Maya 2027: [OpenPBRSurface("openPBR_shader1")]
print(Node("cubeShape").get_material_bindings())   # standardSurface1 -- one material, the node itself; Maya 2027: openPBR_shader1
```

Attributes have two spellings. `node.<attr>` is a DSL `Plug`: an
`Attribute` whose operators build networks (`+`, `//` and `<` make nodes,
`<<` sets or connects) and whose `get()` is numpy-shaped.
`node.find_attr("<attr>")` is the plain `Attribute`: `get()` mirrors
`cmds.getAttr`, `>>` force-connects, `//` disconnects. Either one's `node`
is the object it was read from, and the two spellings of one plug are equal
and one dict or set key.

```python
print(repr(cube.t), repr(cube.find_attr("t")))                                                                                                       # Plug("cube.translate") Attribute("cube.translate")
print(cube.t.get(), cube.find_attr("t").get())                                                                                                       # [0. 0. 0.] [(0.0, 0.0, 0.0)]
print(Transform("cube") == cube, isinstance(cube.tx, Attribute))                                                                                     # True True
print(cube.tx.get_node() is cube, cube.find_attr("tx").get_node() is cube, cube.tx == cube.find_attr("tx"), {cube.tx: 1}.get(cube.find_attr("tx")))  # True True True 1
```

---

## 2. `Node` — resolution and registration

`Node(name)` is a factory: it walks `cmds.nodeType(name, inherited=True)`
from the most derived type down and returns the first registered class
(a shader class takes only its exact type: a blinn is a `Blinn`, never a
`Lambert`). Anything unregistered is a `DAGNode` or a `DGNode` (a type Maya
classifies a surface shader is a `Material`); a string with a `.` is
the node before it (the attribute is `Attribute("node.attr")`); a uuid
string works too.

```python
cmds.file(new=True, force=True)
rc.polyCube(name="cube", ch=False)
rc.sphere(name="ball")
rc.curve(point=[(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)], name="crv")
cmds.spaceLocator(name="loc")
cmds.lattice("cube", name="ffd")
cmds.joint(name="jnt")
cmds.shadingNode("blinn", asShader=True, name="shiny")
cmds.shadingNode("anisotropic", asShader=True, name="aniso")

for name in ("cube", "cubeShape", "ballShape", "curveShape1", "locShape", "ffdLatticeShape",
             "ffd", "jnt", "perspShape", "time1", "lambert1", "shiny", "aniso",
             "initialShadingGroup", "defaultObjectSet", "defaultLayer"):
    print(f"{name:20s} {cmds.nodeType(name):14s} -> {type(Node(name)).__name__}")
# cube                 transform      -> Transform
# cubeShape            mesh           -> Mesh
# ballShape            nurbsSurface   -> NurbsSurface
# curveShape1          nurbsCurve     -> NurbsCurve
# locShape             locator        -> Geometry
# ffdLatticeShape      lattice        -> Geometry
# ffd                  ffd            -> Deformer
# jnt                  joint          -> Joint
# perspShape           camera         -> DAGNode
# time1                time           -> DGNode
# lambert1             lambert        -> Lambert
# shiny                blinn          -> Blinn
# aniso                anisotropic    -> Material
# initialShadingGroup  shadingEngine  -> ShadingEngine
# defaultObjectSet     objectSet      -> ObjectSet
# defaultLayer         displayLayer   -> DisplayLayer

print(repr(Node("cube.tx")), repr(Attribute("cube.tx")))  # Transform("cube") Attribute("cube.translateX")
print(Node(Node("cube").get_uuid()))                      # cube -- a uuid resolves too
```

`Node.create(type, ...)` routes to the registered class's `create`
(so `"skinCluster"` takes a geometry and influences, `"shadingEngine"` is
built wired, a `"transform"` takes keyword arguments only), and falls back
to `createNode` for the rest. `Node.find_all` lists any type.

```python
grp = Node.create("transform", name="grp")
jnt = Node.create("joint", name="jnt2", parent=grp)
md  = Node.create("multiplyDivide", name="md")
print(repr(grp), repr(jnt), repr(md))                                                       # Transform("grp") Joint("jnt2") DGNode("md")
print(jnt.get_parent())                                                                     # grp

print(Node.find_all("transform")[:2])                                                       # [Transform("ball"), Transform("crv")]
print(len(Node.find_all("transform")) < len(Node.find_all("transform", exact_type=False)))  # True -- joints join in
print(Node.find_all("multiplyDivide"))                                                      # [DGNode("md")] -- no class needed
try:
    Node.find_all("noSuchType")
except ValueError as e:
    print(e)                                       # 'noSuchType' is not a Maya node type

print(Transform.exists("jnt"), Joint.exists("jnt"))                          # True True -- a joint is a transform
print(Transform.is_type("jnt"), Transform.is_type("jnt", exact_type=False))  # False True
```

A class names a node three ways (the
[construction rule](../GUIDE.md#the-construction-rule)). `Cls("x")`
**refers**: it never writes the scene, returns the node as its most derived
class, and raises when `x` is missing, ambiguous or of another type.
`Cls.exists("x")` is whether `Cls("x")` would return a node. The errors
are one family, each also a `TypeError` and a `ValueError`:
`NodeNotFoundError` and `AmbiguousNodeError` (both `NodeLookupError`),
and `NodeTypeError`.

```python
from rig import AmbiguousNodeError, NodeNotFoundError, NodeTypeError

print(repr(Transform("jnt")), repr(ObjectSet("initialShadingGroup")))                  # Joint("jnt") ShadingEngine("initialShadingGroup")
print(Transform("jnt") == Node("jnt"), Joint.exists("grp"), Transform.exists("nope"))  # True False False
try:
    Joint("jnnt")
except NodeNotFoundError as e:
    print(e)                                       # no joint named 'jnnt' (did you mean 'jnt' or 'jnt2'?); Joint.define('jnnt') finds or makes it
try:
    Joint("grp")
except NodeTypeError as e:
    print(e)                                       # 'grp' is a transform, not a joint; Node('grp') is Transform("grp")
```

`Cls.define("x", ...)` **finds** the node at its key or **makes** it
there, never a second node under a name `Cls("x")` already refers to; the
attributes given are set either way, so the script is the source of truth
(`update=False` leaves a found node as it is).
`Cls.create(name="x", ...)` always makes a new node; `name=` and
`parent=` are keywords (a shape class built from data takes `transform=`,
not `parent=`: section 9). The key is the node `create` would make: the
namespace (the name's own, else the current one), the flattened scope's
prefix, and `parent=` (the world without it). Every refusal writes
nothing: a name that exists elsewhere (pass `parent=`), a namespace that
does not exist or belongs to a file reference, another type at the key.
`Node.define(type, name, ...)` does the same for a type by name.

```python
hub = Transform.define("hub", tx=1)                                   # missing: made at the world, tx set
print(repr(hub), Transform.define("hub", tx=5) == hub, hub.tx.get())                        # Transform("hub") True 5.0 -- found, and tx set
Transform.define("hub", tx=7, update=False)                                                 # update=False: a found node is left as it is
print(hub.tx.get(), repr(Transform.create(name="hub")))                                     # 5.0 Transform("hub1")
print(repr(Joint.define("jnt2", parent="grp")), repr(Node.define("multiplyDivide", "md")))  # Joint("jnt2") DGNode("md")
try:
    Joint.define("jnt2")
except AmbiguousNodeError as e:
    print(e)                                       # Joint.define('jnt2'): 'jnt2' exists at |grp|jnt2; Joint('jnt2') refers to it, and Joint.define('jnt2', parent='grp') keys it there
try:
    Transform.define("chr:hub")
except ValueError as e:
    print(e)                                       # Transform.define('chr:hub'): there is no namespace 'chr'; define never creates one (cmds.namespace(add='chr') does)
```

A subclass with a `CUSTOM_NODE_TYPE` registers itself (that is the
`NodeMeta` metaclass at work). The type is stamped on the node as a locked
`__custom_node_type__` string, and `Node` reads it before anything else.
`CUSTOM_NODE_TYPE`, `NATIVE_NODE_TYPE`, `FN_SET` and any UPPER_CASE
declaration are class data: `Control.CUSTOM_NODE_TYPE` and, in a method,
`type(self).CUSTOM_NODE_TYPE` read it; a node never does (`hand.DEFAULT` is
its Maya attribute). Python state goes under a `_` name the class body
declares (`_side = None`); a lowercase public `side = None` is refused.

```python
class Control(Transform):
    CUSTOM_NODE_TYPE = "control"

hand = Control.create(name="hand_ctl")
print(repr(hand), hand.get_node_type(), cmds.getAttr("hand_ctl.__custom_node_type__"))        # Control("hand_ctl") control control
print(repr(Node("hand_ctl")), repr(Node.create("control", name="foot_ctl")))                  # Control("hand_ctl") Control("foot_ctl")
print(Control.find_all())                                                                     # [Control("foot_ctl"), Control("hand_ctl")]
print(Transform.is_type("hand_ctl"), Transform.is_type("hand_ctl", exact_type=False))         # False True
print(Control.CUSTOM_NODE_TYPE, Control.NATIVE_NODE_TYPE, hasattr(hand, "CUSTOM_NODE_TYPE"))  # control transform False
try:
    Control("persp")
except ValueError as e:
    print(e)                                                                       # 'persp' is a transform, not a control; Node('persp') is Transform("persp")
```

---

## 3. `DGNode`

The base of everything. It holds an `MObject`, so it survives renames; it
prints as its name, so it drops straight into `maya.cmds`. Every public
member is a method (a bare name is the node's Maya attribute of that name if
it has one, else the method): `str(node)` is the name, `get_name()` the same
as a method, a predicate is called (`node.is_valid()`).

```python
cmds.file(new=True, force=True)
box = Transform.create(name="cube")
print(box.get_name(), box.get_long_name(), box.get_short_name(), box.get_short_name(namespace=False), box.get_node_type())  # cube |cube cube cube transform
print(box.is_valid(), len(box.get_uuid()), box.has_base_type("dagNode"))                                                    # True 36 True

box.rename("box")
box.set_namespace("asset")                                                                                                  # creates the namespace when missing: one undo step
print(box, box.get_namespace(), box.get_short_name(namespace=False))                                                        # asset:box asset box
print(str(box), repr(box), cmds.getAttr(f"{box}.tx"))                                                                       # asset:box Transform("asset:box") 0.0
```

Attributes: `find_attr` returns the typed `Attribute` (`node.<name>` is the
DSL `Plug` of the same plug); `add_attr` / `rename_attr` / `delete_attr` wrap
`cmds` and hand back `Attribute`s.

```python
print(repr(box.find_attr("tx")), box.find_attr("nope", quiet=True), box.has_attr("tx"))   # Attribute("asset:box.translateX") None True
w = box.add_attr("weight", attributeType="double", keyable=True, min=0, max=1)
print(repr(w), w.get_data_type(), w.is_dynamic(), w.get_default_value())          # Attribute("asset:box.weight") double True 0.0
print(repr(box.rename_attr("weight", "blend")), box.list_attr(userDefined=True))  # Attribute("asset:box.blend") [Attribute("asset:box.blend")]
print(box.delete_attr("blend"), box.has_attr("blend"))                            # True False

box.set_attrs(tx=1, ty=2, tz=3)
box.set_attrs(skip_missing=True, jointOrient=[1, 2, 3], rx=45)                    # a transform has no jointOrient: skipped
box.set_attrs(notes="built by rig")                                               # notes is added on first write
print(box.t.get(), box.rx.get(), box.notes.get())                                 # [1. 2. 3.] 45.0 built by rig
```

Connections and lifecycle:

```python
md = Node.create("multiplyDivide", name="md")
md.input1X << box.tx                       # `<<` connects (the typed spelling: box.find_attr("tx") >> ...)
box.ty     << md.outputX
print(box.list_connections(source=False, destination=True, plugs=True))            # [Attribute("md.input1X")]
print(box.find_connected_nodes(), md.find_connected_nodes(node_type="transform"))  # [DGNode("md")] [Transform("asset:box")]

print(box.duplicate())                                                             # [Transform("box")]
copy = box.duplicate(name="copy", returnRootsOnly=True)[0]
copy.delete()
print(copy.is_valid(), str(copy))                         # False copy (deleted)
try:
    copy.get_name()                                       # every operation on it raises
except RuntimeError as e:
    print(e)                                              # copy already deleted!
try:
    copy.is_valid(failfast=True)                          # a statement: it raises that, or passes
except RuntimeError as e:
    print(e)                                              # copy already deleted!
print(box.is_valid(failfast=True))                        # True -- never False

s = ObjectSet.create(name="s1")
s.add_members(box)
box.remove_from_all_sets()
print(s.get_members())                                      # []
print(sorted([md, box]), {box: 1}[Transform("asset:box")])  # [Transform("asset:box"), DGNode("md")] 1
```

Locks: `lock()` / `unlock()` run `lockNode` and return the node (the DSL's
`node << lock` is the same call); `is_locked()` reads it, and is True for
a member of a locked container too. A node already in that state
is left as it is, with no undo step. A locked node takes values and
connections; `rename`, `delete`, `set_parent`, `add_attr`, `delete_attr`,
`rename_attr`, a new attribute spec and `destroy` refuse it with one
`InjectionError` (a `RuntimeError`), before Maya's own error. Maya locks no
plug of a locked node: lock the plugs first. A referenced node is refused
either way (Maya saves no `lockNode` edit for it), and so is a container
locked inside its own `with` block.

```python
box.lock()
print(box.is_locked(), box.lock() is box)     # True True -- locked already: nothing written
try:
    box.rename("crate")
except RuntimeError as e:
    print(e)                                  # cannot rename 'asset:box': it is locked; Node('asset:box').unlock() unlocks it. Nothing was changed
box.tx.set(4)                                  # values still change
print(box.unlock().is_locked(), box.tx.get())  # False 4.0
```

Equality is by name between node objects of the node's class, hashing by
long name. Every spelling of one node gives that class — `Node("x")`,
`Transform("x")` and `DGNode("x")` all return the most derived one — so
two node objects of one node are equal and one dict key. A node is never
equal to a plug.

---

## 4. `DAGNode`

```python
cmds.file(new=True, force=True)
grp  = Transform.create(name="grp")
cube = Node(cmds.polyCube(name="cube", ch=False)[0])    # Node casts the name to its typed node
cube.set_parent(grp)
shape = cube.get_children(shapes=True)[0]

print(cube.get_parent(), cube.get_parent(1), cube.get_parents(), grp.get_parent())  # grp None [Transform("grp")] None
print(grp.get_children(), grp.get_children(allDescendents=True))                    # [Transform("cube")] [Mesh("cubeShape"), Transform("cube")]
print(shape.is_shape(), cube.is_shape(), shape.get_mdagpath().fullPathName())       # True False |grp|cube|cubeShape
print(cube, cube.get_long_name())                                                   # cube |grp|cube

cube.set_parent(None)                                                               # to world
print(cube.get_parent(), cube.get_long_name())                                      # None |cube
try:
    shape.set_parent(None)
except RuntimeError as e:
    print(e)                                             # Cannot parent shapes to world.

bbox = cube.get_bounding_box()
print(bbox.min, bbox.max)                                # (-0.5, -0.5, -0.5, 1) (0.5, 0.5, 0.5, 1)
```

`get_children` takes every `cmds.listRelatives` flag. `get_deformers` gives
the deformers `findRelatedDeformer` finds as typed nodes, nearest the shape
first (tweak nodes skipped), read through the API, so it leaves no undo step:

```python
cmds.cluster("cube")
print(cube.get_deformers(), shape.get_deformers(node_type="cluster", first_only=True))        # [Deformer("cluster1")] cluster1
print(repr(shape.get_injection_node()), shape.get_injection_node().intermediateObject.get())  # Mesh("cubeShapeOrig") True
```

---

## 5. `Attribute`

An `Attribute` wraps an `MPlug` and subclasses `str`, so `cmds.setAttr(attr, ...)`
works unchanged. `find_attr` returns one; `node.<name>` returns the DSL
`Plug` of the same plug, which has every method below but builds networks
with its operators. On an `Attribute`, `>>` connects (force) and `//`
disconnects; on a `Plug` they are the DSL's `>>` (read, clone, publish) and
floor division, so the operator examples use `find_attr`.

```python
cmds.file(new=True, force=True)
cube = Node(cmds.polyCube(name="cube", ch=False)[0])
mesh = cube.get_shape()

a = cube.find_attr("tx")
print(a, repr(a), a.get_name(), a.get_full_name(), a.get_node(), isinstance(a, str))                   # cube.translateX Attribute("cube.translateX") translateX cube.translateX cube True
print(repr(cube.tx), isinstance(cube.tx, Attribute))                                                   # Plug("cube.translateX") True -- the DSL spelling
print(a.get_attribute_type(), a.get_data_type(), cube.t.get_data_type(), cube.matrix.get_data_type())  # doubleLinear doubleLinear double3 matrix

cube.t.set(1, 2, 3)
cube.t.set([4, 5, 6])                                                                                  # a single sequence is unpacked for double3 & co
cube.tx.set(7)
t = cube.find_attr("t")
print(t.get(), cube.t.get(), cube.tx.get())                                                       # [(7.0, 5.0, 6.0)] [7. 5. 6.] 7.0 -- the cmds.getAttr shape, the Plug's numpy
print(t.get_child_count(), repr(t.translateX), repr(t.child(1)), a.get_parent())                  # 3 Attribute("cube.translateX") Attribute("cube.translateY") cube.translate
print(cube.tx.get_default_value(), cube.t.get_default_value())                                    # 0.0 [0.0, 0.0, 0.0]

print(cube.tx.is_locked(), cube.tx.is_keyable(), cube.tx.is_channel_box(), cube.tx.is_dynamic())  # False True False False
cube.tx.lock()                                                                                    # setAttr -lock; returns the attribute, as plug << lock
print(cube.tx.is_locked())                                                                        # True
cube.tx.unlock()

cmds.setAttr(cube.ty, 9)                                                                          # it is a str
ty, tz = cube.find_attr("ty"), cube.find_attr("tz")
print(cmds.getAttr(ty), ty == Attribute("cube.ty"), sorted([tz, a]))  # 9.0 True [Attribute("cube.translateX"), Attribute("cube.translateZ")]
print(cube.ty == ty, cube.ty.equals("cube.translateY"))               # True True -- one plug; sorted() of Plugs raises (an ordering has no truth value)
```

Connections:

```python
a >> ty                                    # force-connect (the Plug spelling: cube.ty << cube.tx)
print(ty.get(), ty.is_connected(), ty.is_free_to_change())                                      # 7.0 True False
print(ty.get_connected_attrs(src=True, dst=False), a.get_connected_attrs(src=False, dst=True))  # [Attribute("cube.translateX")] [Attribute("cube.translateY")]
print(a.list_connections(plugs=True), a.find_connected_nodes())                                 # [Attribute("cube.translateY")] [Transform("cube")]

try:
    tz.connect(ty)                         # connect() without force refuses an occupied input
except RuntimeError as e:
    print(str(e)[:52])                     # 'cube.translateY' already has an incoming connection
tz.connect(ty, force=True)
tz // ty                                   # disconnect (the Plug spelling: cube.tz.disconnect(cube.ty))
print(ty.is_connected())                   # False

a >> ty
a >> tz
print(a.break_connections(), a.is_connected())             # [Attribute("cube.translateZ"), Attribute("cube.translateY")] False
```

One number on a compound of numbers sets every child (`cube.t.set(0)` is
`cube.t.set(0, 0, 0)`). It stays Maya's `setAttr`: keys or a constraint on
a child stay, and a locked or wired child refuses it, with nothing changed.

```python
cube.t.set(0)        # one number: every child
print(cube.t.get())  # [0. 0. 0.]
k = Node.create("transform", name="k")
cmds.setKeyframe("k.ty", time=0, value=1); cmds.setKeyframe("k.ty", time=10, value=11)
cmds.currentTime(5)
k.t.set(2)                           # over keys: the curve stays
print(k.t.get(), k.ty.get_inputs())  # [2. 2. 2.] List([Plug("k_translateY.output")])
cmds.currentTime(4); cmds.currentTime(5)     # the next evaluation
print(round(k.ty.get(), 3))                  # 6.0  -- the curve's value again
cmds.currentTime(1)
```

A `List` of plugs has its own `set`: one value for all, or one per
element, paired as `<<` pairs them; every element is checked before the
first write, and the call is one undo step, `rig.set` (the root
[CHEATSHEET section 6](../CHEATSHEET.md#6-list)).

```python
from rig import List

lst = List([Node.create("transform", name=f"l{i}") for i in range(3)]).tx
lst.set(4)                          # one number for all
print(lst.get())                    # [4. 4. 4.]
lst.set([1, 2, 3])                  # one per element
print(lst.get())                    # [1. 2. 3.]
cmds.connectAttr("l0.tx", "l1.tx")  # l1.tx wired
try:
    lst.set(0)
except RuntimeError as err:
    print(err)                               # List(...).set(...): element [1] l1.translateX is locked or connected and cannot be modified; nothing was changed
print(lst.get())                             # [1. 1. 3.]  -- nothing set
```

Typed data: `set()` fills in `type=` for you, and a `stringArray` /
`vectorArray` / `pointArray` takes one list instead of `(count, *items)`.

```python
weights = cube.add_attr("weights", dataType="doubleArray")
weights.set([0, 1, 0, 0, 4])
print(weights.get(), weights.is_typed(), weights.get_data_type())  # [0.0, 1.0, 0.0, 0.0, 4.0] True doubleArray
print(weights.filter_array_values(0.0))                            # ([1, 4], [1.0, 4.0]) -- sparse ids and values

pts = cube.add_attr("pts", dataType="pointArray")
pts.set([[1, 2, 3, 1], [4, 5, 6, 1]])
print(pts.get())                                           # [(1.0, 2.0, 3.0, 1.0), (4.0, 5.0, 6.0, 1.0)]
names = cube.add_attr("names", dataType="stringArray")
names.set(["a", "b"])
print(names.get())                                         # ['a', 'b']

mode = cube.add_attr("mode", attributeType="enum", enumName="off:on:auto")
mode.set("auto")                                                                                                    # or 2: an enum takes a field name too
mode.set_default_value(1)                                                                                           # dynamic attrs only
mode.add_category("rigging")
print(mode.get(), mode.get_enums(), mode.get_default_value(), mode.get_categories(), mode.has_category("rigging"))  # 2 ['off', 'on', 'auto'] 1.0 ['rigging'] True
print(cube.message.get_data_type(), cube.worldMatrix.is_multi(), cube.worldMatrix[0].get_data_type())               # message True matrix
```

Multis: `[i]` is a logical index (created on access), a slice or a list of
ints gives a list of elements, `del attr[i]` removes one.

```python
multi = cube.add_attr("multi", attributeType="double", multi=True)
multi[0].set(1)
multi[3].set(3)
print(multi.is_multi(), multi.get_element_count(), list(multi.get_logical_indices()), multi.get_next_available_index())  # True 2 [0, 3] 1
print(multi[[0, 3]])                                                                                                     # [Attribute("cube.multi[0]"), Attribute("cube.multi[3]")]
print(len(multi[:]), multi[3].get_logical_index(), multi.get_element(1, physical=True))                                  # 4 3 cube.multi[3] -- [:] creates the gaps
print([x.get() for x in multi[:]])                                                                                       # [1.0, 0.0, 0.0, 3.0]
del multi[0]
print(list(multi.get_logical_indices()))                   # [1, 2, 3]
```

Geometry components resolve through the `vtx` / `cv` / `pt` aliases to the
live plug, and are range-checked against the point count; list keys accept
negative ids.

```python
print(mesh.vtx, mesh.vtx._component_type, repr(mesh.vtx[0]))     # cubeShape.controlPoints kMeshVertComponent Plug("cubeShape.controlPoints[0]")
print(mesh.vtx[[0, 3, -1]])                                      # List([Plug("cubeShape.controlPoints[0]"), Plug("cubeShape.controlPoints[3]"), Plug("cubeShape.controlPoints[7]")])
print(len(mesh.vtx[:]), len(mesh.vtx[::2]), len(mesh.vtx[2:4]))  # 8 4 2
print(mesh.pnts == mesh.vtx, mesh.pt == mesh.vtx)                # True True -- one plug, three spellings
try:
    mesh.vtx[[0, 8]]
except IndexError as e:
    print(e)                                                   # cubeShape.controlPoints index out of range for 8 points
try:
    mesh.cv                                                    # a curve alias; cmds.listAttr rejects it on a mesh
except AttributeError as e:
    print(e)                                                   # Attribute not found: cubeShape.cv
```

`get()` on a geometry plug never calls `cmds.getAttr` (which errors on
mesh data). A shape's own geometry plug gives back the shape serialised,
a consumer's plug gives the consumer serialised, a dangling output gives an
OpenMaya fn set. The space is the plug's: `worldMesh[0]` / `worldSpace[0]`
world space, every other plug (`outMesh`, `local`, a deformer's output)
object space, under the transform's UUID (the data's `parent_uuid`).

```python
data, uv_list = mesh.outMesh.get()                             # a Mesh's outMesh -> (MeshData, UVList)
print(type(data).__name__, data.point_count, mesh.outMesh.get_data_type())  # MeshData 8 mesh
print(type(mesh.inMesh.get_data_fn_set()).__name__)                         # MFnMeshData
```

---

## 6. `Transform`

```python
cmds.file(new=True, force=True)
grp  = Transform.create(name="grp")
cube = Node(cmds.polyCube(name="cube", ch=False)[0])
cube.set_parent(grp)
grp.t.set(1, 2, 3)
cube.t.set(1, 0, 0)
cube.r.set(0, 90, 0)

print([a.get_name() for a in cube.iter_xform_attrs(axis_only=True)])  # ['translateX', 'translateY', 'translateZ', 'rotateX', 'rotateY', 'rotateZ', 'scaleX', 'scaleY', 'scaleZ']
cube.set_xform_attrs_locked(True)
print(cube.tx.is_locked())                                            # True
cube.set_xform_attrs_locked(False)

local = cube.get_matrix()                                        # MMatrix, local by default (.matrix)
print(type(local).__name__, np.array(local).reshape(4, 4)[3, :3])        # MMatrix [1. 0. 0.]
print(np.array(cube.get_matrix(world_space=True)).reshape(4, 4)[3, :3])  # [2. 2. 3.]
print(type(cube.get_matrix(as_transform_matrix=True)).__name__)          # MTransformationMatrix

other = Transform.create(name="other")
other.match_matrix(cube, world_space=True)                              # onto cube; the default copies its local matrix
print(other.t.get(), np.round(other.r.get(), 3))                        # [2. 2. 3.] [ 0. 90.  0.]
other.set_matrix(np.eye(4).ravel().tolist())                            # its local matrix by default
print(other.t.get())                                                    # [0. 0. 0.]

print(cube.get_rotate_pivot(), cube.get_scale_pivot(world_space=True))  # (0, 0, 0, 1) (2, 2, 3, 1) -- object, world
cube.set_pivots((0.5, 0.5, 0.5))                                        # in object space; takes the getters' MPoint too
cube.freeze(t=True, r=True, s=True)                                     # cmds.makeIdentity(apply=True, ...)
print(cube.t.get(), cube.r.get())                                       # [0. 0. 0.] [0. 0. 0.]
```

Shapes under a transform, and a clean duplicate of its geometry:

```python
print(cube.get_shapes(), cube.get_shape(), cube.get_shapes(no_interm=False))  # [Mesh("cubeShape")] cubeShape [Mesh("cubeShape")]
print(list(grp.iter_shapes("mesh")), grp.find_shape("mesh", "cu"))            # [Transform("cube")] cube -- transforms of matching shapes
print(list(grp.iter_shapes("mesh", as_transform=False)))                      # [Mesh("cubeShape")]

cube << DisplayLayer.define("geo")
clean = cube.duplicate_geometry(name="cube_clean")  # no history, sets or layers, xform zeroed, pivots at its own origin
print(repr(clean), clean.get_parent(), clean.get_shapes(), clean.t.get())           # Transform("cube_clean") None [Mesh("cube_cleanShape")] [0. 0. 0.]
print(DisplayLayer.of(clean), cube.duplicate_geometry(parent=grp).get_long_name())  # [] |grp|cube2
```

Serialisation goes through `cgmath.hierarchy`: one node to a
`TransformData`, a whole branch to a `HierarchyData`. Only `transform` and
`joint` nodes (and a transform holding a locator) are captured; constraints
and the like are skipped with a warning, and so is a user attribute that
holds geometry (typed `mesh`, `nurbsCurve`, `nurbsSurface`, `lattice` ...
data: its value never loads back). A `message` user attribute is left out
with no warning: it holds a connection and no value, and no connection is
carried. A compound keeps its other children either way.

```python
cube.add_attr("weight", attributeType="double").set(0.5)
data = cube.serialize()
print(type(data).__name__, data.name, data.node_type, data.user_defined_attributes)   # TransformData cube transform {'weight': {'attributeType': 'double', 'value': 0.5, 'keyable': False, 'channel_box': False}}

from rig.spec import Typed                     # an attribute that holds any data: only its numbers are written
slotted = Transform.create(name="slotted")
slots   = slotted << Typed("slots", multi=True)
slots[0] << 2.0
slots[1] << cube.worldMatrix
print(slotted.serialize().user_defined_attributes)   # {'slots': {'attributeType': 'typed', 'multi': True, 'value': [[0, 2.0]], 'keyable': False, 'channel_box': False}}

root  = Joint.create(name="root")
child = Joint.create(name="child", parent=root)
child.t.set(0, 5, 0)
Node(cmds.spaceLocator(name="probe")[0]).set_parent(child)
skeleton = root.serialize_hierarchy()
print(type(skeleton).__name__, skeleton.name, [x.node_type for x in skeleton])   # HierarchyData ['root', 'child', 'probe'] ['joint', 'joint', 'locator']
```

`Transform.create(data)` builds one node from its `TransformData`, as
`Mesh.create(mesh_data)` builds a mesh: the type the data names (a joint's
data makes a `Joint`, a locator's a transform with its locator shape), its
name (`name=` overrides it; Maya renames a taken one), its values as local
values, its user-defined attributes and a joint's orient, segment scale
compensate, radius and draw style. `parent=` and the attribute keywords
are `create`'s (a keyword may also name one of the data's own attributes);
the data's parent and uuid are used only with the data's uuids (`uuids=True`
or `with rig.uuids():`, below).
`Joint.create(joint_data)` is the same, and refuses a transform's data.
Every refusal comes before anything is made; one undo step; the selection
is kept.

```python
twin = Transform.create(data, name="twin", tx=2)                # cube's data, without its mesh: a transform beside cube
print(repr(twin), twin.tx.get(), twin.weight.get())             # Transform("twin") 2.0 0.5
bone = Joint.create(child.serialize(), name="bone")             # a joint's orient, radius ... come too
print(repr(bone), bone.ty.get())                                # Joint("bone") 5.0
try:
    Joint.create(data)                                          # a transform's data
except TypeError as err:
    print(err)                                                  # Joint.create(): the data describes a transform, which Joint does not make; Transform.create(data) makes it
cmds.delete("twin", "bone")
```

A node made from data keeps the uuid Maya gives it, so one piece of data
builds any number of copies (`twin` and `bone` above, beside `cube` and
`child`). `uuids=True`, on `create(data)`, `create_hierarchy`,
`load_hierarchy` and on the shape classes' `create` and class-form `load`,
gives the node the data's uuid instead, so `Node(uuid)` finds it and a
serialize of it gives the same uuids back. Two nodes cannot hold one uuid:
with `uuids=True`, data whose uuid a scene node holds is a `ValueError`
before anything is made, naming both, and a second copy takes fresh uuids
first (`renew_uuids()`, the links rewired).

```python
from cgmath.hierarchy import generate_uuid

fresh      = data.copy()
fresh.uuid = generate_uuid()
made       = Transform.create(fresh, name="made", uuids=True)
print(made.get_uuid() == fresh.uuid, repr(Node(fresh.uuid)))   # True Transform("made")
try:
    Transform.create(fresh, name="again", uuids=True)         # fresh's uuid is made's now
except ValueError as e:
    print(str(e).split(" has the uuid")[0])                   # Transform.create(): the TransformData 'cube'
again = Transform.create(fresh, name="again")                 # the default: Maya's own uuid
print(again.get_uuid() != fresh.uuid)                         # True
copy = skeleton.copy()
copy.renew_uuids()                                                 # fresh uuids on every node, the links rewired
print([new.uuid == old.uuid for new, old in zip(copy, skeleton)])  # [False, False, False]
print(copy[1].parent_uuid == copy[0].uuid)                         # True
cmds.delete("made", "again")
```

`with rig.uuids():` gives every create from data in the block the data's
uuids, as `uuids=True` on each would (None, every create's default, is what
the block or `rig.set_options(uuids=)` says, False outside one; an explicit
`uuids=` wins), and a create given no target finds it by uuid: a node goes
under the node holding its data's `parent_uuid`, a shape under the node of
its data's `parent_uuid`, `SkinCluster.create(skin)` binds the shape holding
`skin.mesh_uuid`, `BlendShape.create(morphs)` deforms the shape of their
`mesh_uuid`, `key_hierarchy(clip)` keys by uuid. The setting comes back as
the block ends, on an exception too.

```python
import rig

with rig.uuids():                                               # every create from data: the data's uuids
    held = Transform.create(fresh, name="held")
print(held.get_uuid() == fresh.uuid, rig.get_options()["uuids"])   # True False
cmds.delete("held")
```

`create_hierarchy` rebuilds it and returns the new nodes as a `List`, typed as
`Transform.create` types its node (`Joint`, `Transform`; a locator's
transform is a `Transform`), parents first.
One undo step. (`List(skeleton)`, without a create, is the nodes the data
was serialized from, found by their uuids; in another scene, by their names,
a name that names several nodes a `TypeError`.)

<!-- notest -->
```python
cmds.file(new=True, force=True)
made = Transform.create_hierarchy(skeleton)
print(repr(made), made[1].ty.get(), cmds.listRelatives("probe", shapes=True))           # List([Joint("root"), Joint("child"), Transform("probe")]) 5.0 ['probeShape']
print(repr(Transform.create_hierarchy(skeleton, parent=Transform.create(name="rig"))))  # List([Joint("rig|root"), Joint("rig|root|child"), Transform("rig|root|child|probe")])
```

`save_hierarchy` / `load_hierarchy` put that data in a `cgmath` file
(`.npz`, `.json` or `.pkl`, by its extension; never load a `.pkl` you did not
write). `Joint.load_hierarchy(path)` (or `Transform.load_hierarchy`) creates,
as `create_hierarchy` does, and returns the new nodes as a typed `List`,
parents first; it is one undo step and keeps the selection. A hierarchy is
never updated in place: from a node, `load_hierarchy` is a `TypeError`.

```python
import os
import tempfile

folder = tempfile.mkdtemp()                                   # the files of this page go here
path   = root.save_hierarchy(os.path.join(folder, "skeleton.npz"))
print(os.path.basename(path))                                 # skeleton.npz
cmds.select("grp")
made = Joint.load_hierarchy(path)                             # creates, beside root: root is taken, so root1
print(made[0], [x.get_short_name() for x in made], cmds.ls(selection=True))  # root1 ['root1', 'child', 'probe'] ['grp']
try:
    root.load_hierarchy(path)                                 # from a node: never an update in place
except TypeError as e:
    print(str(e).split(";")[1].strip())                       # Joint.load_hierarchy(path, parent='root') makes a new one under it
under = Transform.load_hierarchy(path, parent="grp")                    # the file's values, local under grp
kept  = Transform.load_hierarchy(path, parent="grp", world_space=True)  # the root's world matrix in the file kept
print(under[0].get_long_name(), under[0].t.get(), kept[0].t.get())      # |grp|root [0. 0. 0.] [-1. -2. -3.]
try:
    Joint.load_hierarchy(cube.get_shape().save(os.path.join(folder, "cube.npz")))   # a mesh's file
except TypeError as e:
    print(str(e).split(" holds ")[1])                         # a MeshData; the hierarchy is a ClipData or a HierarchyData
```

A `ClipData` (a skeleton over many frames) is built **and keyed**,
by `create_hierarchy` (the object) and `load_hierarchy` (the object, or a file
that holds one; an asset reads as one pose: a keyed `.fbx` is
`ClipData.load_fbx`, then `create_hierarchy`), with no keyword: the type
decides. Only what changes gets keys: a column (x, y or z) of a node's scale,
rotate, translate, rotate axis or joint orient with any difference across the
frames gets one curve, with a key on every frame the clip holds; a flat one is a plain value,
with no curve, so a one-frame clip makes no curve. A clip has no current frame:
a channel with no key takes its value on the first frame. A node's visibility
and the user attributes the clip animates (a number, a bool, an enum, a double3
or float3; keyable or not, the keyable ones only on an older cgmath)
are keyed the same way where they change, stepped where they hold a whole
number, as Maya keys them. A row's key lands on the row's frame number
(`clip.frame_numbers`: `start_frame + k` for a clip with a row a frame)
whatever the scene's rate: a clip at another fps logs one
warning naming both, keys or none, and the scene's time unit and playback range
are not touched. The tangents and the infinities are the clip's: linear keys,
as a clip reads a straight line between two rows (a step out for a `"step"`
clip), and its `pre_infinity` and `post_infinity`, so Maya plays between two
keys and past them what `clip.sample()` reads there; Maya's global default
tangent is not read. The curves are one
`List(plugs) << [AnimCurve(...), ...]`, in the build's one undo step; they join
a `with container()` scope as the nodes do (`container=False`: neither), and
the selection behaves as it does without keys. With `parent=` and
`world_space=True` the roots are solved on every frame, against the parent's
matrix as it is now, so each frame's world matrix is the clip's (a difference
that is a solve's round-off is no difference); a parent with shear, and a
non-uniformly scaled one over a root that is a transform, or a joint that does
not compensate, stay off: the channels hold no shear. A joint with segment
scale compensate on takes its parent's scale out as the clip does: under a
joint of the clip it is wired, `parent.scale >> joint.inverseScale`, as
`cmds.parent` wires one, and a root solved under a scaled parent holds that
scale in `inverseScale`, a plain value (a plain `HierarchyData` wires nothing;
a joint under a transform of the clip stays as Maya leaves it). To build a clip
without keys, pass the pose of one frame, a plain `HierarchyData`:
`clip.frames[0]`, or `clip.at(n)` by frame number. A part of a clip is a clip,
built and keyed as one: `clip.frames[10:20]` (those frames, on their own frame
numbers), `clip[["spine", "arm"]]` or `clip.match("L_*")` (those nodes; one
whose parent is left out is a root). One node of a clip, `clip["hips"]`, is
that node on every frame, not a `TransformData`: `Transform.create` takes it on
one frame, `clip.frames[i]["hips"]`.

```python
from cgmath.hierarchy import ClipData
from rig import AnimCurve

pose                      = root.serialize_hierarchy()
clip                      = ClipData(pose, frames=4, start_frame=101, fps=24.0)
clip["root"].rotate_y     = [0, 10, 20, 30]  # every frame of one channel
clip["child"].translate_y = [5, 6, 7, 5]
cmds.file(new=True, force=True)

made = Transform.create_hierarchy(clip)  # built and keyed: the type decides
print(AnimCurve.of(made))  # List([AnimCurveTA("root_rotateY"), AnimCurveTL("child_translateY")])
curve = AnimCurve.of(made[1])[0]
print(cmds.keyframe(str(curve), query=True, timeChange=True))                          # [101.0, 102.0, 103.0, 104.0]
print(cmds.getAttr("child.ty", time=103), made[1].tx.get(), AnimCurve.of(made[1].tx))  # 7.0 0.0 List([])
print(cmds.listConnections("child.inverseScale", plugs=True))                          # ['root.scale']
print(cmds.keyTangent(str(curve), query=True, outTangentType=True)[:1])                # ['linear']
grp  = Transform.create(name="grp", tx=10)
kept = Transform.create_hierarchy(clip, parent=grp, world_space=True)      # the roots solved on every frame
print(kept[0].get_long_name(), kept[0].tx.get(), len(AnimCurve.of(kept)))  # |grp|root -10.0 2
path = clip.save(os.path.join(folder, "walk.npz"))
print(len(AnimCurve.of(Joint.load_hierarchy(path))))   # 2
still = Transform.create_hierarchy(clip.frames[2])     # the pose of one frame, a plain HierarchyData: no keys
print(still[1].ty.get(), AnimCurve.of(still))  # 7.0 List([])
```

Over a range of frames: `serialize_clip` records the hierarchy as a `ClipData`,
one frame of the clip per frame of the timeline, at the scene's rate. It is
built for speed: the plugs are planned once, a frame is one time change and
one raw read per channel, with no viewport refresh, and by default only what
is driven is read (a key, a constraint, any connection; and the joints an
ikHandle turns). What moves is animated in the clip, the rest is one static
value, the first frame's. `type=` and `exclude=` pick the nodes, on
`serialize_hierarchy` too: a node left out goes with what is under it (one
warning counts what that took of the nodes kept), and is not read at all.
A channel keyed in Maya keeps its keys beside the rows (`walk.curves`, on
cgmath 4.2.0 and later): tangents by name, handles, infinities, and
`create_hierarchy` / `key_hierarchy` key that curve back as it was in
place of a key a frame.

```python
cmds.file(new=True, force=True)
hips = Joint.create(name="hips")
knee = Joint.create(name="knee", parent=hips)
knee.t.set(0, -4, 0)
Transform.create(name="helper__knee__1", parent=knee)  # a helper the export does not want
cmds.addAttr("hips", longName="flash", attributeType="double", keyable=True)
for plug, last in (("hips.translateY", 2.0), ("knee.rotateX", 90.0), ("hips.flash", 1.0)):
    cmds.setKeyframe(plug, time=1, value=0.0)
    cmds.setKeyframe(plug, time=5, value=last)

walk = hips.serialize_clip(1, 5, type="joint")  # frames 1 to 5 of the joints
print(len(walk), walk.frame_count, walk.start_frame, walk.fps)                                            # 2 5 1 24.0
print(walk["knee"].rotate[[0, -1], 0].tolist(), walk["hips"].flash[[0, -1], 0].tolist())                  # [0.0, 90.0] [0.0, 1.0]
print(walk.keyed.tolist(), cmds.currentTime(query=True))                                                  # [True, True] 1.0
print(len(hips.serialize_clip(1, 5, exclude="*helper__*")), len(hips.serialize_hierarchy(type="joint")))  # 2 2
cmds.file(new=True, force=True)
again = Transform.create_hierarchy(walk)  # built and keyed, the user attribute too
print(sorted(str(curve) for curve in AnimCurve.of(again)))            # ['hips_flash', 'hips_translateY', 'knee_rotateX']
```

<!-- notest -->
```python
clip = root.serialize_clip()                              # the playback range, whole frames (1.25 to 150 is 2 to 150)
clip = root.serialize_clip(channels="all")                # every channel, whatever drives it
clip = root.serialize_clip(channels=["rotate", "flash"])  # those channels only, driven or not
clip = root.serialize_clip(step=0.5)                      # two samples a frame, each a row on its own frame
clip = root.serialize_clip(step=2)                        # every other frame: rows two frames apart
clip = root.serialize_clip(verify_evaluation=True)        # checked against DG's values on a few frames
clip = root.serialize_clip(evaluation="parallel")         # read under parallel evaluation, the mode put back after
clip = root.serialize_clip(euler_filter=True)             # each rotate row nearest the one before: no turn the long way
```

| | |
|---|---|
| The channels | `scale`, `rotate`, `translate`, `rotateAxis`, a joint's `jointOrient`, `visibility`, and the user attributes that are one number (a number, a bool, an enum) or a double3 / float3 |
| A user attribute that is not keyable | comes across as it is, and is keyed back as it is, on a cgmath whose `ClipData` has `user_channels`. An older cgmath's clip holds a keyable one only: there, one that changes is keyable in the clip (and in a scene made from it), and one warning names it |
| The scene | left as it was: the timeline is stepped by the API and put back, and the selection and the undo queue are not touched. What listens to a time change runs (expressions, `timeChanged` script jobs) |
| `step=` | the distance between two samples, in frames, a number above 0 (1 by default). The samples are `start`, `start + step` and so on up to `end`, each a row of the clip on the frame it was read on (`clip.frame_numbers`), the clip at the scene's `fps`. Keyed back, each row lands on its own frame, and between two rows the clip, and Maya, read a straight line. On a cgmath whose clip holds a row a frame only, a sample is one frame of the clip, its `fps` the scene's divided by `step`, and one warning says so |
| An `offsetParentMatrix` | the clip holds none: a node moved by one, set or driven, has it in its scale, rotate and translate on every frame, and lands where Maya has it (`serialize` and `serialize_hierarchy` do the same). A driven offset is read on every frame whatever `channels=` says. A compensating joint under a node whose offset scales takes that scale itself. A transform takes a shear when the offset needs one; a joint holds none, lands as close as its channels get, and one warning names it. `key_hierarchy` leaves a node's offset as it is: keyed back onto the nodes the clip was read off, the offset counts twice, and one warning names them |
| Evaluation | with the evaluation manager off (DG) a read is the frame's value. With it on, what the manager computes is what the clip holds. `verify_evaluation=True` checks it against DG's value on a few frames, where the most channels move: when a channel fails, every frame is read once more with the manager off, the mode is put back, and one warning names the channels. A simulation fails the check (it has no value at a time context) and is recorded with the manager off, which is right, as is what the manager computes for it. `evaluation="parallel"` or `"dg"` reads the frames in that mode and puts the session's back after them, whatever happens (nothing is set when the session is in it, or when no frame is stepped): parallel is the faster where constraints move a skeleton in a scene that holds nothing else; in a scene that holds much else to evaluate (meshes a skin deforms) DG can be the faster |
| `euler_filter=True` | each rotate row is on the representation of its rotation nearest the row before, in its node's rotate order (cgmath's `euler_filter`: the values of Maya's Euler filter wherever that one keeps the pose within 0.000115 degree; where it would turn it further, on a row after one at gimbal lock, the pose is kept): a rotate that jumps by a whole turn, or to the other Euler angles of the same rotation, turns the short way between two rows. Every pose is as it was, within 0.000115 degree on a row after one at gimbal lock, the first row as read; a node that keeps the curve of a rotate axis is left as it is, and every other channel too |

At its bind pose: `serialize_hierarchy(bindpose=True)` is what a serialize
would give after Maya's Go to Bind Pose (`dagPose -restore -global`), and
nothing moves. A pose member takes scale, rotate, translate, rotate axis and
joint orient from the pose; a non-member (here `tip`, bound with `tsb=True`
and no influence) keeps the scene's values:

```python
cmds.file(new=True, force=True)
root = Joint.create(name="root")
arm  = Joint.create(name="arm", parent=root)
tip  = Joint.create(name="tip", parent=arm)
arm.t.set(0, 5, 0)
tip.t.set(0, 3, 0)
body = Node(cmds.polyCube(name="body", ch=False)[0])
skin = SkinCluster.create(body, [root, arm])   # bindPose1 holds root and arm, not tip
root.r.set(0, 0, 45)                           # posed away
arm.r.set(30, 0, 0)
tip.t.set(0, 4, 0)

bind = root.serialize_hierarchy(bindpose=True)
print([x.name for x in bind], bind[0].rotate, bind[1].rotate)    # ['root', 'arm', 'tip'] [0. 0. 0.] [0. 0. 0.]
print(bind[2].translate, root.r.get())                           # [0. 4. 0.] [ 0.  0. 45.]
print(root.serialize_hierarchy(bindpose="bindPose1")[0].rotate)  # [0. 0. 0.]

cape = Node(cmds.polyCube(name="cape", ch=False)[0])
SkinCluster.create(cape, [root, arm])          # bound while posed: a second bind pose, which disagrees
try:
    root.serialize_hierarchy(bindpose=True)
except ValueError as e:
    print(e)  # 'root' is in bind poses that disagree (bindPose1, bindPose2): 'root' differs between 'bindPose1' and 'bindPose2'; name one: bindpose='bindPose1'

saved = root.save_hierarchy(os.path.join(folder, "bind.npz"), bindpose="bindPose1")   # bindpose= as serialize_hierarchy takes it
print(Joint.load_hierarchy(saved)[1].r.get(), arm.r.get())  # [0. 0. 0.] [30.  0.  0.] -- a new arm at the bind rotation, beside root
```

Agreeing bind poses (another influence set bound at the same pose) are
merged. A name or a node reads one dagPose, any dagPose (a saved `tPose`
too); a member reparented since the pose was saved raises:

<!-- notest -->
```python
bind = root.serialize_hierarchy(bindpose="bindPose5")             # that dagPose
bind = root.serialize_hierarchy(bindpose=Node("char:bindPose1"))  # a node, a namespace with it
root.serialize_hierarchy(bindpose="grp")  # NodeTypeError: 'grp' is a transform, not a dagPose
root.serialize_hierarchy(bindpose=None)   # TypeError: bindpose= takes False, True or a dagPose name, not None
# a member moved: ValueError: 'bindPose1' holds 'arm' (posed under 'root', now under 'grp'): a pose member
# is stored relative to the parent it had when the pose was saved, restore the parent or save a new pose
```

---

## 7. `Joint`

```python
cmds.file(new=True, force=True)
root  = Joint.create(name="root")
hip   = Joint.create(name="hip_jnt",   parent=root)
knee  = Joint.create(name="knee_jnt",  parent=hip)
ankle = Joint.create(name="ankle_jnt", parent=knee)
hip.t.set(2, 0, 0)
knee.t.set(2, 1, 0)
ankle.t.set(2, 0, 0)

print(ankle.get_root_joint(), ankle.get_parent_joint(), root.get_parent_joint())  # root knee_jnt None
print(list(root.iter_joints()))                                                   # [Joint("hip_jnt"), Joint("knee_jnt"), Joint("ankle_jnt")]
print(list(root.iter_joints(match_name="knee")), root.find_joint("ankle"))        # [Joint("knee_jnt")] ankle_jnt
```

Orientation: `orient(hierarchy=True)` aims each joint at its first child and
leaves the result in `rotate`; `rotations_to_orients(hierarchy=True)` bakes
it into `jointOrient` (and `orients_to_rotations(hierarchy=True)` goes the
other way). Without `hierarchy=True` each acts on the one joint. `orient`
and the `hierarchy=True` forms address joints by short name, so run them
before the scene holds a second `hip_jnt`.

```python
root.orient(aim_axis="x", up_axis="y", hierarchy=True)                                  # prints once for the end joint
print(np.round(hip.jo.get(), 3), np.round(hip.r.get(), 3))                              # [0. 0. 0.] [ 0.    -0.    26.565]
root.rotations_to_orients(hierarchy=True)
print(np.round(hip.jo.get(), 3), np.round(hip.r.get(), 3), np.round(knee.jo.get(), 3))  # [ 0.    -0.    26.565] [0. 0. 0.] [  0.      0.    -26.565]
hip.orients_to_rotations()
print(np.round(hip.jo.get(), 3), np.round(hip.r.get(), 3))                              # [0. 0. 0.] [ 0.    -0.    26.565]
hip.rotations_to_orients()
print(np.round(hip.r.get(), 3), np.round(hip.jo.get(), 3))                              # [0. 0. 0.] [ 0.    -0.    26.565]
```

Duplicate a chain with a new suffix or prefix (non-joint children are
dropped), rename one in place, and match one chain onto another:

```python
ctl = root.duplicate_skeleton(suffix="ctl")
print(repr(ctl), list(ctl.iter_joints()))                        # Joint("root_ctl") [Joint("hip_ctl"), Joint("knee_ctl"), Joint("ankle_ctl")]
ik = root.duplicate_skeleton(prefix="ik", clean_rotations=False)
print(repr(ik), list(ik.iter_joints()))                          # Joint("ik_root") [Joint("ik_hip_jnt"), Joint("ik_knee_jnt"), Joint("ik_ankle_jnt")]
part = root.duplicate_skeleton(include_list=[hip, knee])         # same short names under root1
print(repr(part), list(part.iter_joints()))  # Joint("root1") [Joint("root1|hip_jnt"), Joint("root1|hip_jnt|knee_jnt")]

ctl.rename_skeleton("fk")
print(repr(ctl), list(ctl.iter_joints()))    # Joint("root_fk") [Joint("hip_fk"), Joint("knee_fk"), Joint("ankle_fk")]

# from any joint of either chain, a root too: root onto root, then the joints below, parents first
hip.t.set(3, 0, 0)
ctl.match_hierarchy(hip)
print(np.round(ctl.get_children(type="joint")[0].t.get(), 3))    # [3. 0. 0.]
```

Which skinclusters a joint drives:

```python
geo  = Node(cmds.polyCube(name="geo", ch=False)[0])
skin = SkinCluster.create(geo, [root, hip])
print(hip.find_skinclusters(), knee.find_skinclusters(), root.find_skinclusters(recursive=True))  # [SkinCluster("geo_skincluster")] [] [SkinCluster("geo_skincluster")]
```

---

## 8. `Geometry` — component tags

`Geometry` is the shape base (`Mesh`, `NurbsCurve`, `NurbsSurface`, and the
`DAGNode` fallback for lattices and locators). Its job is component tags.
Every editor writes to `get_injection_node()`: the shape itself until a
deformer exists, the intermediate `Orig` shape from then on.

```python
cmds.file(new=True, force=True)
ball = Node(cmds.polySphere(name="ball", ch=False)[0]).get_shape()
print(ball.get_injection_node() == ball, ball.get_tag_names())                                                                     # True []

cmds.cluster("ball")
print(repr(ball.get_injection_node()))                                                                                             # Mesh("ballShapeOrig")

ball.add_tag("cap")                                                                                                                # returns the new multi index
ball.set_tag_contents("cap", [0, 1, 2, 3])                                                                                         # ids, category "v" by default
print(ball.get_tag_names(), ball.has_tag("cap"), ball.get_tag_index("cap"))                                                        # ['cap'] True 0
print(ball.get_tag_contents("cap"), ball.get_tag_component_indices("cap"))                                                         # ['vtx[0:3]'] [0 1 2 3]
print(ball.get_tag_category("cap"), ball.get_tag_name(0))                                                                          # v cap
print(cmds.getAttr("ballShapeOrig.componentTags", multiIndices=True), cmds.getAttr("ballShape.componentTags", multiIndices=True))  # [0] None
print(ball.get_tag_contents("cap", full_name=True))                                                                                # ['ballShape.vtx[0:3]']
```

A name Maya refuses is a `ValueError` naming Maya's rule, before anything
is made. Maya takes at least two characters, letters, digits and `_`,
starting with a letter or `_`, with single `.` or `:` between characters.
It trims the whitespace at the ends and makes a space inside `_`. A name
that is not a `str` is a `TypeError` (`add_tag(5)` is not the
tag at index 5):

```python
try:
    ball.add_tag("b")
except ValueError as e:
    print(str(e)[:59])                                        # 'b' is not a component tag name: Maya takes a component tag
try:
    ball.add_tag(5)
except TypeError as e:
    print(str(e)[:46])                                        # 5 is not a component tag name: a name is a str
print(ball.get_tag_name(ball.add_tag("lid rim")))  # lid_rim
ball.delete_tag("lid_rim")
```

Contents can be ids with a category, component strings, or a
`GeomSubsetData`; `set_tag_contents` renders ranges for you.

```python
ball.set_tag_contents("cap", [4, 6, 5], category="f")
print(ball.get_tag_contents("cap"), ball.get_tag_category("cap"))  # ['f[4:6]'] f
ball.set_tag_contents("cap", ["e[3]", "e[5]", "e[6]"])
print(ball.get_tag_contents("cap"))                                # ['e[3]', 'e[5:6]']

subset = ball.get_tag_data("cap")                      # a cgmath GeomSubsetData
print(subset.name, subset.component_type, subset.indices)               # cap e [3 5 6]
ball.set_tag_contents("cap", subset)
print([s.name for s in ball.serialize_tags()])                          # ['cap']

ball.set_tag_contents("cap", [])
print(ball.is_tag_empty("cap"), ball.get_tag_component_indices("cap"))  # True []
```

Expressions and history, the way deformers see them:

```python
ball.set_tag_contents("cap", [0, 1, 2, 3])
cmds.setAttr("cluster1.input[0].componentTagExpression", "cap", type="string")
print(tag_references("cap"), tag_references("lid"))                      # [('cluster1', 0)] []
print(ball.get_tag_subset_state("cap"), ball.get_tag_subset_state("*"))  # 1 2 -- some / all points
entry = ball.get_tag_history()[0]
print(entry["key"], entry["node"], entry["affectCount"], entry["procedural"], entry["editable"])   # cap ballShapeOrig 4 False True
```

Rename and remove address the injection node too. A tag that only exists
on the output plug (procedural, such as a history `polyCube`'s six face
tags) is readable but refuses every edit:

```python
ball.rename_tag("cap", "lid")
print(ball.has_tag("cap"), ball.has_tag("lid"))  # False True
ball.delete_tag("lid")
print(ball.get_tag_names())                      # []

hist = Node(cmds.polyCube(name="hist")[0]).get_shape()    # ch=True: the tags are polyCube1's outputs
print(hist.get_tag_names(), hist.get_tag_index("top"), hist.get_tag_contents("top"))   # ['back', 'bottom', 'front', 'left', 'right', 'top'] -1 ['f[1]']
try:
    hist.set_tag_contents("top", [0], category="f")
except RuntimeError as e:
    print(str(e)[:64])                                           # Component tag 'top' on histShape is procedural (owned by polyCub
hist.add_tag("lid")              # a new name is editable next to them
print(hist.get_tag_names()[:2])  # ['lid', 'back']
```

The plugs Maya evaluates tags on, and the component `MObject`s the
OpenMaya calls want:

```python
print(ball.get_output_attr(), ball.get_output_attr(world_space=True))                                         # ballShape.outMesh ballShape.worldMesh
print(ball.get_component_mobject().apiTypeStr, ball.get_component_mobject("f", np.array([0, 1])).apiTypeStr)  # kMeshVertComponent kMeshPolygonComponent
```

---

## 9. `Mesh`

```python
cmds.file(new=True, force=True)
cube = Node(cmds.polyCube(name="cube", ch=False)[0])
mesh = cube.get_shape()
print(repr(Mesh("cube")), Mesh("cubeShape") == mesh)                                  # Mesh("cubeShape") True -- a transform name finds its mesh
print(mesh.get_vertex_count(), mesh.get_face_count(), mesh.get_weight_point_count())  # 8 6 8

points = mesh.get_points()                                       # MPointArray, object space by default
print(type(points).__name__, np.array(points).shape, np.array(points)[0])   # MPointArray (8, 4) [-0.5 -0.5  0.5  1. ]
lifted = np.array(points)[:, :3]
lifted[:, 1] += 1
mesh.set_points(lifted)                    # undoable
print(np.array(mesh.get_points())[0, :3])  # [-0.5  0.5  0.5]
cmds.undo()
print(np.array(mesh.get_points())[0, :3])  # [-0.5 -0.5  0.5]

print(mesh.get_closest_point([0, 0, 5]))   # (maya.api.OpenMaya.MPoint(0, 0, 0.5, 1), 0) -- (point, face id)
try:
    mesh.get_closest_point(Node("persp").t)                                         # a point is a value: .t.get()
except TypeError as e:
    print(e)                                                                        # Mesh.get_closest_point takes a point (an MPoint, or 3 numbers), not the plug 'persp.translate': pass its value, Plug('persp.translate').get()
print(mesh.get_vertex_normals()[0], len(mesh.get_face_vertex_normals()))            # (-0.57735, -0.57735, 0.57735) 24 -- object space; world_space=True for the world's
print(mesh.get_vertices_above_plane(np.array([0.0, 0, 0]), np.array([0.0, 1, 0])))  # [2 3 4 5]
print(mesh.get_faces_above_plane(np.array([0.0, 0, 0]), np.array([0.0, 1, 0])))     # [1]
```

UV sets:

```python
print(mesh.get_uv_sets(), mesh.get_current_uv_set(), mesh.get_uv_coords().shape)   # ('map1',) map1 (14, 2)
counts, ids = mesh.get_assigned_uvs()
print(len(counts), len(ids), mesh.get_uv_at_point([0, 0, 0.5], uv_set=None)[:2])   # 6 24 (0.49666666984558105, 0.125)

uv = mesh.serialize_uv()                                         # a cgmath UVData
print(type(uv).__name__, uv.name, uv.points.shape)               # UVData map1 (14, 2)
uv.name = "map2"                                                 # set_uv_data renames the set to the data's name
mesh.add_uv_set("map2")
mesh.set_uv_data(uv, "map2")
mesh.rename_uv_set("uv2", "map2")
print(mesh.get_uv_sets())  # ('map1', 'uv2')
mesh.delete_uv_set("uv2")
print(mesh.get_uv_sets())  # ('map1',)
```

To and from `cgmath.geometry.MeshData`; `Mesh.create` is undoable and puts
the new shape in `initialShadingGroup`:

```python
data, uv_list = mesh.serialize()                                 # object space, under cube's UUID; every UV set
print(type(data).__name__, data.point_count, data.face_count, type(uv_list).__name__, uv_list[0].name)  # MeshData 8 6 UVList map1
print(data.parent_uuid == cube.get_uuid(), data.uuid == mesh.get_uuid())                                # True True -- the transform it sits under, and its own
print(data.normals, data.hard_edges.shape)                                                              # None (12, 2) -- no normal stored: the 12 hard edges, two vertices each
# moved: the points stay and the transform they sit under moves; in world space the points move and none is named
cube.t.set(0, 2, 0)
local, world = mesh.serialize(uvs=False), mesh.serialize(uvs=False, world_space=True)
print(local.points[0], local.parent_uuid == cube.get_uuid())  # [-0.5 -0.5  0.5] True
print(world.points[0], world.parent_uuid)                     # [-0.5  1.5  0.5] None
cube.t.set(0, 0, 0)

rebuilt = Mesh.create(data, uvs=uv_list, name="rebuilt")   # a twin beside cube
print(repr(rebuilt), rebuilt.get_vertex_count(), rebuilt.get_parent(), rebuilt.get_uv_sets())  # Mesh("rebuiltShape") 8 rebuilt ('map1',)
print(rebuilt.get_shading_engines())                                                           # [ShadingEngine("initialShadingGroup")]
print(sum(not rebuilt.get_fn_set().isEdgeSmooth(e) for e in range(12)))                        # 12 -- the data's hard_edges bring back the cube's hard edges
```

`create` also takes one mesh of a `cgmath` `Scene`, a `Renderable`
(`scene.renderables()`: the mesh with its node, UV sets, skin, materials and
targets, joined by uuid): the mesh with its UV sets, the shape under the scene
node its `parent_uuid` names once `create_hierarchy(..., uuids=True)` has built
the nodes (they hold the data's uuids), else a new transform where the scene's
node is, else at identity; with `uuids=True` the shape takes the mesh's uuid.
`uvs=` and `hierarchy=` with an item are a `TypeError`; `transform=` wins over
the node.

```python
from cgmath.hierarchy import TransformData
from cgmath.render import Scene

src = cmds.polyCube(name="src", ch=False)[0]
body, sets = Mesh(src).serialize()
cmds.delete(src)                                        # the data outlives its source: its uuid is free
scene = Scene("hero")
grp   = TransformData("grp", translate=(0, 10, 0))
scene.add(grp)
hero = TransformData("hero", parent_uuid=grp.uuid, translate=(5, 0, 0), rotate=(0, 90, 0))
scene.add(hero)
body.name        = "hero_geo"
body.parent_uuid = hero.uuid                            # the mesh sits on hero
for uv in sets:
    uv.mesh_uuid = body.uuid
scene.add(body, *sets)
item = scene.renderables()[0]
print(item.name, item.node.name, len(item.uvs), item.skin, len(item.materials))   # hero_geo hero 1 None 0

nodes = Transform.create_hierarchy(scene.hierarchy, uuids=True)  # grp and hero, with the data's uuids
made  = Mesh.create(item, uuids=True)                            # the shape under hero, its UV set, the mesh's uuid
print(repr(made), made.get_parent().get_long_name(), made.get_uuid() == body.uuid, made.get_uv_sets())  # Mesh("heroShape") |grp|hero True ('map1',)
print(cmds.xform("hero", query=True, translation=True, worldSpace=True))                                # [5.0, 10.0, 0.0]
cmds.delete("grp")
alone = Mesh.create(item, uuids=True)                  # hero is not in Maya: a new transform where the scene puts it
print(repr(alone), cmds.xform("hero_geo", query=True, translation=True, worldSpace=True))   # Mesh("hero_geoShape") [5.0, 10.0, 0.0]
try:
    Mesh.create(item, uuids=True)                      # the mesh's uuid is alone's now
except ValueError as e:
    print(str(e).split(" has the uuid")[0])            # Mesh.create(): the MeshData 'hero_geo'
scene.renew_uuids()                                    # a second copy: fresh uuids on every node and shape, the links rewired
twin = Mesh.create(item, uuids=True)
print(twin.get_uuid() == body.uuid, str(twin.get_parent()))   # True hero_geo1
cmds.delete("hero_geo", "hero_geo1")
```

`transform=` makes the shape alone, under any node derived from transform
that exists (a transform, a joint, an `ikHandle`, a constraint ...): no
transform is made. The shape is named `<transform>Shape` in the target's
namespace (`transform="char:ctl"` makes `|char:ctl|char:ctlShape`), or `name=`,
as given, and returned by its path; the call is one undo step that keeps the
selection and the hilite list, and the UV sets and the shading come as they
do without it. `world_space=` (a keyword, False by default) says how the
data's points go there: False takes them as the shape's own, True puts them
where the data puts them in the world (where it sits), in the transform's
space. A singular target (a scale of 0) with True is a `ValueError`: no object points
land there.

```python
def first(shape, world_space=False):
    """The first point of `shape`, rounded."""
    return np.round(np.array(shape.get_points(world_space=world_space))[0, :3], 6)


ctl = Transform.create(name="ctl", t=(0, 0, 4), r=(0, 90, 0))
own = Mesh.create(data, uvs=uv_list, transform=ctl)       # the data's points as the shape's own
put = Mesh.create(data, transform=ctl, world_space=True)  # where the data puts them in the world
print(repr(own), repr(put), own.get_parent(), own.get_uv_sets())  # Mesh("ctlShape") Mesh("ctlShape1") ctl ('map1',)
print(first(own), first(own, world_space=True))                   # [-0.5 -0.5  0.5] [ 0.5 -0.5  4.5] -- its own, moved with ctl
print(first(put, world_space=True), first(put))                   # [-0.5 -0.5  0.5] [ 3.5 -0.5 -0.5] -- where the cube is
hard = sum(not own.get_fn_set().isEdgeSmooth(e) for e in range(12))
cmds.undo()                    # one step: the last shape goes, ctl stays
print(ctl.get_shapes(), hard)  # [Mesh("ctlShape")] 12 -- the data's hard edges came too
flat = Transform.create(name="flat", sy=0)
try:
    Mesh.create(data, transform=flat, world_space=True)
except ValueError as e:
    print(str(e).split(", so ")[0])  # Mesh.create(): 'flat' is singular (its world scale is (1, 1e-12, 1))
```

Without `transform=`, the new transform goes where the data sits by default:
where the transform its `parent_uuid` names is, in `hierarchy=` when given
(a `HierarchyData`; of a clip, the pose of one frame, `clip.frames[i]`: a
`ClipData` itself is a TypeError, before anything is made), else in the scene
by its UUID; a transform the scene lacks, as a file from another scene names,
sits at identity. `world_space=True` freezes the shape at its world positions
instead: the placement goes in the points and the new transform sits at the
origin with identity channels. `Mesh.load(path, world_space=True)` is the same
from a file. Data that stores no normals (a mesh with no locked one) locks
none: its hard edges come through, and every normal is Maya's own for the
moved points, as `makeIdentity` leaves them. A stored normal locks, through
the placement's inverse transpose, only
where Maya computes
another one on the data's own points and on the moved points too: the source's
locks. Through a mirror every normal locks, as under `transform=` (from data
that stores none too), and so
do the soft ones of world-space data that stores normals, landing anywhere but
where it was saved,
where a non-uniform scale, a shear or float noise moved them (the README has
the numbers).

```python
Node(cmds.polyCube(name="box", ch=False)[0]).t.set(0, 10, 0)
box_data, box_uvs = Mesh("box").serialize()
copy_a = Mesh.create(box_data, box_uvs, name="copyA")                    # placed where box is
copy_b = Mesh.create(box_data, box_uvs, name="copyB", world_space=True)  # the placement in the points
print(copy_a.get_parent().t.get(), first(copy_a), first(copy_a, world_space=True))  # [ 0. 10.  0.] [-0.5 -0.5  0.5] [-0.5  9.5  0.5]
print(copy_b.get_parent().t.get(), first(copy_b), first(copy_b, world_space=True))  # [0. 0. 0.] [-0.5  9.5  0.5] [-0.5  9.5  0.5]
under = Mesh.create(box_data, box_uvs, transform=ctl, world_space=True)             # unchanged: where the box is, under ctl
print(first(under, world_space=True))                                              # [-0.5  9.5  0.5]
```

To and from files: `save` writes the `MeshData` to one `cgmath` file and, with
`uvs=`, the UV sets to a second (`.npz` recommended, `.json`, `.pkl`; by the
extension). `Mesh.load(...)` from the class creates, as `create` does;
`Mesh("x").load(...)` from a mesh updates it in place, the inverse of its
`save`: the same topology, then its points, its hard edges and locked normals,
and the file's UV sets by name. Each is one undo step and keeps the selection;
every file is read, and checked, before anything changes. The file holds the
fewest fields that say the shading: a mesh with no locked normal stores no
normals, only its hard edges as `hard_edges` (two vertices each; None without
one), and a mesh with a locked normal stores Maya's normals. `normals=False` (a
*restore flag*, the same on `create` and both `load` forms; True by default)
skips the hard edges and locked normals, for speed: a new mesh is all smooth,
an updated one keeps its own. Restoring them from `hard_edges` costs 1.0x to
1.3x of a create without them, 1.6x for a faceted mesh; from stored normals
within 1.5x for a mostly smooth mesh, 1.75x to 2.6x for a faceted or
heavily locked one. `colors=False` skips the colours the same way (a file's
go into the first colour set, `colorSet1` on a new mesh), and `save(path,
normals=False, colors=False)` leaves them out of the file.

```python
import os
import tempfile

folder = tempfile.mkdtemp()
paths  = mesh.save(os.path.join(folder, "cube.npz"), uvs=os.path.join(folder, "cube_uv.npz"))
print([os.path.basename(p) for p in paths])                  # ['cube.npz', 'cube_uv.npz']
copy = Mesh.load(*paths, name="copy")                        # creates, beside cube
print(repr(copy), copy.get_uv_sets())                                 # Mesh("copyShape") ('map1',)
cmds.polySoftEdge("copy", angle=180, constructionHistory=False)       # softened ...
copy.load(*paths)                                                     # ... and updated in place from the files
print(sum(not copy.get_fn_set().isEdgeSmooth(e) for e in range(12)))  # 12
fast = Mesh.load(*paths, name="fast", normals=False)         # creates, the shading skipped
print(sum(not fast.get_fn_set().isEdgeSmooth(e) for e in range(12)))    # 0
frozen = Mesh.load(Mesh("box").save(os.path.join(folder, "box.npz")), world_space=True)  # copyB, from a file
print(frozen.get_parent().t.get(), first(frozen), first(frozen, world_space=True))       # [0. 0. 0.] [-0.5  9.5  0.5] [-0.5  9.5  0.5]
try:
    Mesh.load(paths[1], paths[0])                            # the two files swapped
except TypeError as e:
    print(str(e).split(" holds ")[1])                        # a UVList; the mesh is a MeshData (the UVs go in uvs=)
```

Paintable maps are `doubleArray` attributes in the `PaintableMap`
category, one value per vertex, padded or trimmed to the vertex count, as
they are set and as they are read: Maya never resizes a map when the topology
changes, so one stored before reads back at the mesh's vertex count, padded
with the default (0.0) or trimmed, and a map never set reads as the default:

```python
mask = mesh.add_map("mask", values=0.5, category="weights")
print(repr(mask), mask.get_data_type(), mask.get_categories(), mesh.get_map_names())  # Attribute("cubeShape.mask") doubleArray ['weights', 'PaintableMap'] ['mask']
mesh.set_map_values("mask", [1, 0, 1])                                                # short lists are padded with 0.0
print(mesh.get_map_values("mask"))                                                    # [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
mesh.set_map_values("mask", np.linspace(0, 1, 8))
print(np.round(mesh.get_map_values("mask"), 2))                                       # [0.   0.14 0.29 0.43 0.57 0.71 0.86 1.  ]

map_data = mesh.get_map_data("mask")                             # a cgmath MapData, sparse: zeros dropped
print(map_data.name, map_data.categories, map_data.indices.tolist())                       # mask ['weights'] [1, 2, 3, 4, 5, 6, 7]
print(repr(mesh.duplicate_map("mask", "mask2")), [m.name for m in mesh.serialize_maps()])  # Attribute("cubeShape.mask2") ['mask', 'mask2']
print(mesh.get_map_attrs(category="weights"), mesh.find_map_attr("visibility"))            # [Attribute("cubeShape.mask")] None
mesh.mirror_map("mask", Axis.X)                                                            # +X values onto their -X partners
print(np.round(mesh.get_map_values("mask"), 2))                                            # [0.14 0.14 0.43 0.43 0.71 0.71 1.   1.  ]
from cgmath.geometry.mesh import Axis as CgmathAxis
mesh.mirror_map("mask2", CgmathAxis.X)                              # cgmath's Axis names the same planes
print(mesh.get_map_values("mask2") == mesh.get_map_values("mask"))  # True
mesh.delete_map("mask2")
print(mesh.get_map_names())                                         # ['mask']

ball = Node(cmds.polyCube(name="ball", ch=False)[0]).get_shape()
ball.add_map("stale", values=[0.5] * 8)
cmds.polySmooth("ball", constructionHistory=False, divisions=1)              # 26 vertices, the map still holds 8 values
print(len(cmds.getAttr("ballShape.stale")), ball.get_vertex_count())         # 8 26
print(len(ball.get_map_values("stale")), ball.get_map_values("stale")[7:9])  # 26 [0.5, 0.0]
print(ball.get_map_data("stale", sparse=False).values.size)                  # 26
ball.mirror_map("stale")                                                     # read and written at 26
print(len(cmds.getAttr("ballShape.stale")))                                  # 26
cmds.delete("ball")
```

Colour sets are `ColorSet` handles on the scene, so every member is a
method: `get_name()`, `get_mesh()`, `is_valid()`, `get_representation()`,
and `get_data()` / `set_data(colours)`, an `(V, 4)` array. `get_data()` is a
read (the current colour set stays, the scene is not marked modified);
`set_data` is one undo step. `is_valid()` answers as a node's does, False once
the set or its mesh is gone, and `is_valid(failfast=True)` raises instead.
`serialize()` writes the first set's colours into the data (`colors` /
`color_indices`: the distinct RGBA colours, one named a face corner; an unset
corner `(0, 0, 0, 0)`) and `create` brings them back as `colorSet1`.

```python
print(mesh.get_color_sets())                                     # []
cset = mesh.add_color_set("tint", ColorSet.Representation.RGBA)   # Alpha, RGB or RGBA
print(cset, cset.get_name(), cset.get_mesh(), cset.is_valid(), cset.get_representation())  # ColorSet<cubeShape.tint> tint cubeShape True Representation.RGBA
cset.set_data(np.tile([1.0, 0.0, 0.0, 1.0], (8, 1)))
print(cset.get_data().shape, cset.get_data()[0])                                           # (8, 4) [1. 0. 0. 1.]
data = mesh.serialize(uvs=False)                   # the first colour set, as a MeshData holds colours
print(data.colors.shape, data.color_indices.shape, data.colors[0])   # (1, 4) (24,) [1. 0. 0. 1.]
twin = Mesh.create(data, name="twin")              # back as colorSet1, RGBA, one colour a face corner
print([c.get_name() for c in twin.get_color_sets()], twin.get_color_sets()[0].get_data()[0])  # ['colorSet1'] [1. 0. 0. 1.]
cmds.delete("twin")
cset.delete()
print(cset.is_valid(), mesh.get_color_sets())                                                 # False []
try:
    cset.is_valid(failfast=True)               # a statement, as a node's
except RuntimeError as e:
    print(e)                                   # tint is not a valid color set for cubeShape!
```

Materials, read from the shading engines the shape belongs to.
`get_material_bindings` returns the one material when it covers the whole
mesh, otherwise `(material, face ids)` pairs; `verbose=True` always gives
the pairs.

```python
print(mesh.get_materials(), mesh.get_shading_engines())  # [StandardSurface("standardSurface1")] [ShadingEngine("initialShadingGroup")] -- Maya 2027: [OpenPBRSurface("openPBR_shader1")] [ShadingEngine("initialShadingGroup")]
print(mesh.get_material_bindings())                      # standardSurface1 -- Maya 2027: openPBR_shader1
print(mesh.get_material_bindings(verbose=True))          # [(StandardSurface("standardSurface1"), array([0, 1, 2, 3, 4, 5]))] -- Maya 2027: [(OpenPBRSurface("openPBR_shader1"), array([0, 1, 2, 3, 4, 5]))]

red = cmds.shadingNode("blinn", asShader=True, name="red")
cube.f[0:2] << Node(red)                                                              # faces 0 and 1 (a Python slice)
print(sorted(mesh.get_materials()), sorted(mesh.get_shading_engines()))                # [Blinn("red"), StandardSurface("standardSurface1")] [ShadingEngine("initialShadingGroup"), ShadingEngine("redSG")] -- Maya 2027: [OpenPBRSurface("openPBR_shader1"), Blinn("red")] [ShadingEngine("initialShadingGroup"), ShadingEngine("redSG")]
print(mesh.get_material_bindings())                                                    # [(Blinn("red"), array([0, 1])), (StandardSurface("standardSurface1"), array([2, 3, 4, 5]))] -- Maya 2027: [(OpenPBRSurface("openPBR_shader1"), array([2, 3, 4, 5])), (Blinn("red"), array([0, 1]))]
print(mesh.get_materials(as_pairs=True)[0][0].get_material() in mesh.get_materials())  # True -- (engine, material) pairs
```

Transfer maps, tags and skin weights onto another topology (a
`cgmath` `MeshDataResampler`; `mode=ResampleMode.UV` samples through the
first UV sets). Each target vertex gets the blend of the source values its
closest point reads, and a map keeps its categories. A tag holds what lands
on it: a vertex whose sample reads a tagged vertex, a face whose centre (in
space, or its UV centre by UV) is closest to a tagged face, an edge both of
whose ends are in the vertex set the tag's vertices transfer to (so a rung
between two tagged loops is in). A flat concave or holed face lands by its
first triangle's centre, and a centre on a shared corner or edge by the
lowest-numbered face there. Onto the same topology (by UV: same UVs, not
overlapping) a tag comes back as it was, but for those rungs.

```python
dst = Node(cmds.polyCube(name="dst", ch=False)[0]).get_shape()
mesh.transfer_maps("mask", dst)
print(dst.get_map_names(), np.round(dst.get_map_values("mask"), 2))   # ['mask'] [0.14 0.14 0.43 0.43 0.71 0.71 1.   1.  ]
print(dst.get_map_data("mask").categories)                            # ['weights']

mesh.add_tag("cap")
mesh.set_tag_contents("cap", [0, 1, 2, 3])
mesh.transfer_tags("cap", dst)                                        # written at dst's injection node
print(dst.get_tag_names()[-1], dst.get_tag_component_indices("cap"))  # cap [0 1 2 3]
mesh.add_tag("lid")
mesh.set_tag_contents("lid", [1], "f")
mesh.transfer_tags("lid", dst)                                        # where dst's face centres land
print(dst.get_tag_component_indices("lid"))                           # [1]

jnt  = Joint.create(name="jnt")
skin = SkinCluster.create(cube, jnt)
print(repr(dst.apply_skin_data(skin.serialize())))                   # SkinCluster("dstShape_skincluster") -- creates or updates
```

---

## 10. `NurbsCurve` and `NurbsSurface`

Both are `Geometry`, so the tag methods above apply; their class data
`POINT_COMP_TYPE` is `cv`, and a surface's ids are `(N, 2)` `(u, v)` pairs.

```python
cmds.file(new=True, force=True)
crv = Node(cmds.curve(point=[(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)], name="crv")).get_shape()
print(repr(crv), crv.get_cv_count(), crv.get_weight_point_count(), np.array(crv.get_points())[1, :3])   # NurbsCurve("curveShape1") 5 5 [1. 0. 0.]
spline = crv.serialize()                                          # cgmath NurbsCurveData
print(type(spline).__name__, spline.points.shape, spline.degree, spline.periodic)  # NurbsCurveData (5, 3) 3 False
print(crv.cv, len(crv.cv[:]), crv.cv[[0, 2]])                                      # curveShape1.controlPoints 5 List([Plug("curveShape1.controlPoints[0]"), Plug("curveShape1.controlPoints[2]")])

crv.add_tag("root")
crv.set_tag_contents("root", [0, 1])
print(crv.get_tag_contents("root"))                                                # ['cv[0:1]']

ball = Node(cmds.sphere(name="ball")[0]).get_shape()
print(repr(ball), ball.get_cv_count(), ball.get_weight_point_count())   # NurbsSurface("ballShape") 77 56 -- periodic in V: 3 wrapped rows per column
patch = ball.serialize()                                          # cgmath NurbsSurfaceData, wrapped CVs trimmed
print(type(patch).__name__, patch.points.shape, patch.periodic_u, patch.periodic_v)  # NurbsSurfaceData (7, 8, 3) False True

ball.add_tag("rim")
ball.set_tag_contents("rim", np.array([[1, 0], [1, 1]]))
print(ball.get_tag_contents("rim"), ball.get_tag_component_indices("rim").tolist())  # ['cv[1][0:1]'] [[1, 0], [1, 1]]
print(ball.get_tag_component_indices("rim").shape)                                   # (2, 2)
```

`NurbsCurve.create` builds a curve from its control points, with a degree
(3 unless given) and knots in Maya's layout (the ones `cmds.curve` gives
when left out), or from a `cgmath` `NurbsCurveData`, whose points, degree,
knots and form it takes (`uniform` and `registered` have no Maya
equivalent). Like `Mesh.create` it is one undo step and leaves the
selection alone; the points are stored as given, in Maya's internal unit
(`cmds.curve` reads them in the scene's linear unit). `serialize` is its
inverse: a periodic curve's own points (Maya's repeated CVs left out), and
its knots when they are not Maya's default ones and the installed `cgmath`'s
`NurbsCurveData` takes them (as they are: the same curve over the same
parameter range):

```python
points = [(0, 0, 0), (1, 0, 1), (2, 0, 0), (3, 0, 1), (4, 0, 0)]
arc    = NurbsCurve.create(points, name="arc")                                       # a cubic with cmds.curve's knots
print(repr(arc), arc.get_parent(), arc.get_fn_set().degree, list(arc.get_fn_set().knots()))   # NurbsCurve("arcShape") arc 3 [0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0]
zig = NurbsCurve.create(points, degree=1, kv=[0, 1, 2, 4, 8], name="zig")         # a degree and knots of your own
print(zig.get_fn_set().degree, list(zig.get_fn_set().knots()))                          # 1 [0.0, 1.0, 2.0, 4.0, 8.0]
twin = NurbsCurve.create(crv.serialize(), name="twin")                            # from a NurbsCurveData, beside crv
print(repr(twin), twin.get_cv_count(), twin.get_fn_set().degree, np.array(twin.get_points())[1, :3])   # NurbsCurve("twinShape") 5 3 [1. 0. 0.]
```

`NurbsSurface.create` builds a surface from a `NurbsSurfaceData`: its points,
degrees, forms (a `kClosed` direction serializes open, keeping its CVs) and
knots, `knots_u` / `knots_v` (`serialize` writes Maya's when they are not its
default ones, as they are). As a `MeshData` does, the data of both classes is
a `cgmath` shape: it holds the shape's `uuid` and, in object space (the
default), the `parent_uuid` of the transform its points are relative to, no
name and no matrix; `create` puts its new transform where that one is (in
`hierarchy=`, else in the scene by its UUID, else at identity, as `cgmath`
places a shape). Both classes save and load `cgmath` files: from the class
`load` creates (named `curve<N>` / `surface<N>`, or `name=`), from a shape it
updates the CVs in place (the same CV layout; a surface keeps its own knots,
and takes data without knots only in a direction whose own are even, or of
degree 1: uneven ones of degree 2 or more are refused, the CVs would make
another shape), object space by default, or where the data sits in the world
with `world_space=True`, a keyword.

```python
import os
import tempfile

sheet = NurbsSurface.create(ball.serialize(), name="sheet")   # beside ball
print(repr(sheet), sheet.get_cv_count(), sheet.get_fn_set().knotDomainInU)    # NurbsSurface("sheetShape") 77 (0.0, 4.0)

folder = tempfile.mkdtemp()
saved  = crv.save(os.path.join(folder, "crv.json"))  # object space, the default
again  = NurbsCurve.load(saved, name="again")        # creates, beside crv
cmds.xform("again.cv[0]", translation=(0, 3, 0))
again.load(saved)                                        # the CVs back from the file, as its own
print(repr(again), np.array(again.get_points())[0, :3])  # NurbsCurve("againShape") [0. 0. 0.]
# moved: with world_space=True the CVs land where the file puts them in the world
cmds.xform("again", translation=(0, 0, 5))
again.load(saved, world_space=True)
print(np.array(again.get_points())[0, :3])                  # [ 0.  0. -5.]
print(np.array(again.get_points(world_space=True))[0, :3])  # [0. 0. 0.]
patch = NurbsSurface.load(ball.save(os.path.join(folder, "ball.npz")), name="patch")
print(repr(patch), patch.get_cv_count())                          # NurbsSurface("patchShape") 77
try:
    NurbsSurface.load(saved)                                     # a curve's file
except TypeError as e:
    print(str(e).split(" holds ")[1])                            # a NurbsCurveData; the surface is a NurbsSurfaceData
```

Both classes take `transform=` and `world_space=`, on `create` and on the
class-form `load`, as `Mesh.create` does: a shape under a joint, more shapes
under one control, and without `transform=`, `world_space=True` freezes the
CVs at their world positions, the new transform at the origin (data that
names no transform, world-space data, has nothing to freeze).

```python
hand = Joint.create(name="hand", t=(2, 0, 0), r=(0, 0, 45))
ring = NurbsCurve.create(crv.serialize(world_space=True), transform=hand, world_space=True)  # where crv is
tip  = NurbsCurve.load(saved, transform=hand)                                                # the file's CVs as its own
pad  = NurbsSurface.create(ball.serialize(), transform="hand", name="pad")                   # name= names the shape
print(repr(ring), repr(tip), repr(pad), ring.get_parent())  # NurbsCurve("handShape") NurbsCurve("handShape1") NurbsSurface("pad") hand
ends = np.round([np.array(ring.get_points(world_space=True))[1, :3], np.array(tip.get_points())[1, :3]], 6)
print(ends[0], ends[1])  # [1. 0. 0.] [1. 0. 0.] -- crv's second CV in the world; the file's own, moved with hand
frozen = NurbsCurve.create(again.serialize(), name="frozen", world_space=True)  # again is at (0, 0, 5)
print(frozen.get_parent().t.get())  # [0. 0. 0.] -- its CVs hold where again is
```

A rational curve or surface holds a weight on each CV, the `w` of
`get_points()`. `serialize` writes them as the data's `weights`, one per
point (`(N,)`, a surface's `(Nu, Nv)`), when one is not exactly 1, and
leaves the field `None` otherwise: a plain shape's data and files are as
they were. `create` makes a rational shape from data that holds them, or
from `(N, 4)` points, whose `w` is the weight; the in-place `load` sets
them with the CVs, every weight back to 1 from data that holds none. A
weight that is not finite and above zero is a `ValueError`. In world space
a weighted CV reads where it is, its weight kept (Maya's own
`cvPositions(kWorld)` moves it by the translation times its weight).

```python
bow = NurbsCurve.create([(0, 0, 0, 1), (1, 2, 0, 3), (2, 0, 0, 1)], degree=2, name="bow")   # (N, 4) points: w is the CV's weight
print(np.array(bow.get_points())[:, 3], np.round(cmds.pointOnCurve(str(bow), parameter=0.5, position=True), 6))   # [1. 3. 1.] [1.  1.5 0. ] -- pulled toward the heavy CV
data = bow.serialize()
print(data.weights, data.points[1], crv.serialize().weights)   # [1. 3. 1.] [1. 2. 0.] None -- a plain curve holds none
same = NurbsCurve.create(data, name="same")                    # the data's weights make a rational curve
print(repr(same), np.array(same.get_points())[1])              # NurbsCurve("sameShape") [1. 2. 0. 3.]

flat  = NurbsCurve.create([(0, 0, 0), (1, 1, 0), (2, 0, 0)], degree=2, name="flat")
plain = flat.serialize()
flat.load(data)                        # in place: the CVs and their weights
print(np.array(flat.get_points())[1])  # [1. 2. 0. 3.]
flat.load(plain)                       # data without weights: every weight back to 1
print(np.array(flat.get_points())[1])  # [1. 1. 0. 1.]

# moved: in world space a weighted CV reads where it is, its weight kept
cmds.xform("bow", translation=(0, 0, 5))
print(np.array(bow.get_points(world_space=True))[1], bow.serialize(world_space=True).points[1])  # [1. 2. 5. 3.] [1. 2. 5.]

bend = NurbsSurface(cmds.surface(degreeU=2, degreeV=1, knotU=[0, 0, 1, 1], knotV=[0, 1], pointWeight=[
    (1, 0, 0, 1), (1, 0, 2, 1), (1, 1, 0, 0.5), (1, 1, 2, 0.5), (0, 1, 0, 1), (0, 1, 2, 1)]))   # a rational patch of Maya's
print(bend.serialize().weights.tolist(), ball.serialize().weights)   # [[1.0, 1.0], [0.5, 0.5], [1.0, 1.0]] None
wall = NurbsSurface.create(bend.serialize(), name="wall")
print(repr(wall), np.array(wall.get_points())[2:4, 3])               # NurbsSurface("wallShape") [0.5 0.5]
try:
    NurbsCurve.create([(0, 0, 0, 1), (1, 2, 0, 0), (2, 0, 0, 1)], degree=2)   # no curve holds a zero weight
except ValueError as e:
    print(str(e).split(" points ")[1])                               # hold each CV's weight in w, which must be finite and above zero
```

---

## 11. `Deformer` and `SkinCluster`

`Deformer` is the `geometryFilter` base every deformer resolves to;
`SkinCluster` and `BlendShape` add to it. Weights are dense `(V, I)` numpy
arrays, one column per influence, in `get_influence_objects()` order.

```python
cmds.file(new=True, force=True)
j1 = Joint.create(name="j1")
j2 = Joint.create(name="j2", parent=j1)
j2.t.set(0, 1, 0)
cube = Node(cmds.polyCube(name="cube", ch=False, height=2)[0])

skin = SkinCluster.create(cube, [j1, j2])                          # cmds.skinCluster(toSelectedBones=True), replaces any existing one
print(repr(skin), skin.get_influence_objects(), skin.get_mesh())         # SkinCluster("cube_skincluster") [Joint("j1"), Joint("j2")] cubeShape
print(skin.get_geometries(), skin.get_original_geometries())             # [Mesh("cubeShape")] [Mesh("cubeShapeOrig")]
print(repr(Node("cube_skincluster")), cube.get_shape().get_deformers())  # SkinCluster("cube_skincluster") [SkinCluster("cube_skincluster")]

weights = skin.get_weights()
print(weights.shape, weights.sum(axis=1))                         # (8, 2) [1. 1. 1. 1. 1. 1. 1. 1.]
split        = np.zeros_like(weights)
split[:4, 0] = 1
split[4:, 1] = 1
skin.set_weights(split)                                          # undoable; each row as given (normalize_weights=True scales it to 1)
print(skin.get_weights()[:, 0])                                  # [1. 1. 1. 1. 0. 0. 0. 0.]
skin.set_weights(np.array([[0.5, 0.5]]), indices=np.array([0]))  # a subset of vertices
print(skin.get_weights()[0])                                     # [0.5 0.5]
```

`serialize()` gives a `cgmath` `SkinData`; `set_weights(SkinData)` conforms
influences by name (adding what is missing, dropping extras unless
`additive=True`), and `create(geo, SkinData)` rebuilds from one.

```python
data = skin.serialize()
print(type(data).__name__, data.influences, data.weights.shape, data.valid)  # SkinData ['j1', 'j2'] (8, 2) True
print(skin.serialize(full_path=True).influences)                             # ['|j1', '|j1|j2']

j3 = Joint.create(name="j3", parent=j2)
skin.add_influence_objects(j3)                                 # keeps your selection
print(skin.get_influence_objects(), skin.get_weights().shape)  # [Joint("j1"), Joint("j2"), Joint("j3")] (8, 3)
skin.set_weights(data)                                         # j3 is not in the data: removed again
print(skin.get_influence_objects())                            # [Joint("j1"), Joint("j2")]
skin.set_influence_objects([j1, j2, j3])
skin.set_weights(data, additive=True)
print(skin.get_influence_objects())                            # [Joint("j1"), Joint("j2"), Joint("j3")]
skin.remove_influence_objects(j3)

skin.set_max_influences(1)
skin.prune_small_weights(0.01)
skin.normalize_weights()
print(skin.get_weights()[0])                                   # [1. 0.]

skin.delete()
skin = SkinCluster.create(cube, data)                             # influences and weights from the data
print(skin.get_influence_objects(), skin.serialize() == data)                             # [Joint("j1"), Joint("j2")] True
print(repr(Node.create("skinCluster", Node(cmds.polyCube(name="c2", ch=False)[0]), j1)))  # SkinCluster("c2_skincluster")
```

`connect_bind_pre_matrix` wires each driver's `worldInverseMatrix` into the
`bindPreMatrix` of its influence: `drivers` is a mapping `{influence: driver}`,
each a name or a node, any transform a driver. Each slot is found by its
influence (a skin that lost one has sparse slots), influences not listed are
left alone, and everything is checked before the first edit. One undo step
leaves the skin as it was:

```python
plate = Node(cmds.polyCube(name="plate", ch=False, height=2)[0])
wired = SkinCluster.create(plate, [j1, j2, j3])
wired.remove_influence_objects(j1)                        # the slots left: 1 and 2
drv_j2 = Transform.create(name="drv_j2")
drv_j3 = Joint.create(name="drv_j3")
wired.connect_bind_pre_matrix({j: "drv_" + j.get_short_name() for j in wired.get_influence_objects()})
print(cmds.listConnections(f"{wired}.bindPreMatrix[1]"))  # ['drv_j2']
print(cmds.listConnections(f"{wired}.bindPreMatrix[2]"))  # ['drv_j3']
try:
    wired.connect_bind_pre_matrix({j2: drv_j3, j1: drv_j2})   # nothing changes: j1 left this skin
except ValueError as e:
    print(str(e).split(";")[0])                               # j1 is not an influence of plate_skincluster
cmds.delete("plate")
```

To and from a `cgmath` file: `save` writes the `SkinData` (the weights and the
influences, by name; not the skin's settings nor its bind pose).
`SkinCluster.load(path, geo, ...)` from the class creates, as `create` does
(the geometry's own skin replaced, bound at the joints' current pose); a
skin's own `load(path)` sets its weights in place, as `set_weights(SkinData)`
does. The file comes first, then the geometry:

```python
import os
import tempfile

saved = skin.save(os.path.join(tempfile.mkdtemp(), "cube_skin.npz"))
skin.set_weights(np.full((8, 2), 0.5))
skin.load(saved)              # updated in place
print(skin.get_weights()[7])  # [0. 1.]
skin = SkinCluster.load(saved, cube)                            # creates: the cube's own skin replaced
print(repr(skin), skin.get_weights()[7])                        # SkinCluster("cube_skincluster") [0. 1.]
try:
    SkinCluster.load(cube, saved)                               # the geometry first
except TypeError as e:
    print(str(e).split(":")[0])                                 # SkinCluster.load(skin, geometry) takes the file first, then the geometry
```

Transfer to another mesh (pass the shape or a name, not a `Transform`).
`transfer_from_meshes` copies from one or more skinned meshes onto vertices
(or whole meshes, by name), by closest point; the joints the target's
skin lacks are added, and its other vertices keep their weights. The
copied rows are the sampled weights as they are: the target's locked
influences and its `maxInfluences` are not applied to them. On a mesh with
several skinClusters, `transfer_from_meshes`, `apply_skin_data` and
`bake_deformation` use the one nearest the shape, normally
`get_deformers(node_type="skinCluster")[0]` (the skin of a blendShape's
intermediate target, which that lists too, is not the mesh's own):

```python
other = Node(cmds.polyCube(name="other", ch=False, height=2)[0]).get_shape()
moved = skin.transfer_to_mesh(other)
print(repr(moved), moved.get_influence_objects(), moved.get_weights().shape)   # SkinCluster("otherShape_skincluster") [Joint("j1"), Joint("j2")] (8, 2)

third = Node(cmds.polyCube(name="third", ch=False, height=2)[0])
SkinCluster.create(third, j1)
SkinCluster.transfer_from_meshes(str(cube), ["third.vtx[4:7]"])
copied = third.get_shape().get_deformers()[0]
print(copied.get_influence_objects(), copied.get_weights()[:, 1])              # [Joint("j1"), Joint("j2")] [0. 0. 0. 0. 1. 1. 1. 1.]
```

`create` takes one mesh of a `cgmath` `Scene` too, a `Renderable`: its
`item.skin` on the node holding its mesh's uuid (`Mesh.create(item, uuids=True)`
made it), or on a mesh given, which wins; each influence the joint holding its
node's uuid, else its name:

```python
from cgmath.geometry import SkinData
from cgmath.hierarchy import TransformData
from cgmath.render import Scene

src  = cmds.polyCube(name="src", ch=False)[0]
data = Mesh(src).serialize(uvs=False)
cmds.delete(src)                                              # its uuid is free
data.name, data.parent_uuid = "hero_geo", None
scene = Scene("hero")
hip   = TransformData("hip", node_type="joint")
scene.add(hip)                                                # a node takes its uuid as it is added
scene.add(TransformData("knee", node_type="joint", parent_uuid=hip.uuid, translate=(0, 2, 0)), data)
scene.add(SkinData(weights=np.tile([0.5, 0.5], (8, 1)), influences=["hip", "knee"], name="leg_skin", mesh_uuid=data.uuid))
item = scene.renderables()[0]
Transform.create_hierarchy(scene.hierarchy, uuids=True)       # the joints, with the data's uuids
Mesh.create(item, uuids=True)
leg = SkinCluster.create(item)                                # found by the mesh's uuid, named after the data
print(repr(leg), leg.get_influence_objects(), leg.serialize().mesh_uuid == data.uuid)  # SkinCluster("leg_skin") [Joint("hip"), Joint("knee")] True
```

---

## 12. `BlendShape`

Targets are addressed by alias or logical index (index is faster); offsets
go in and out as `cgmath` `MorphData` (sparse: `indices` + `offsets`), a whole
blendShape as a `MorphList`.

```python
cmds.file(new=True, force=True)
base  = Node(cmds.polyCube(name="base", ch=False)[0])
smile = Node(cmds.polyCube(name="smile", ch=False)[0])
cmds.xform("smile.vtx[3]", ws=True, t=(10, 2, 3))

morph = BlendShape.create(smile, base, name="morph")              # cmds.blendShape(frontOfChain=True)
print(repr(morph), morph.get_target_count(), morph.get_targets(), morph.get_target_indices())            # BlendShape("morph") 1 ['smile'] [0]
print(morph.get_target_index("smile"), morph.get_target_name(0), repr(morph.get_target_weight_attr(0)))  # 0 smile Attribute("morph.smile")
morph.set_target_weight("smile", 1.0)
print(morph.get_target_weight(0), morph.smile.get())                                                     # 1.0 1.0 -- the alias resolves as an attribute too

target = morph.get_target_data("smile")                           # read through the live target mesh
print(type(target).__name__, target.name, target.indices, np.round(target.offsets, 2))  # MorphData smile [3] [[9.5 1.5 2.5]]
print(morph.get_geometries(), morph.get_original_geometries())                          # [Mesh("baseShape")] [Mesh("baseShapeOrig")]
```

Add, fill, rename and serialise targets:

```python
i = morph.add_empty_target("frown")
morph.set_target_data("frown", (np.array([0, 1]), np.array([[0, -1, 0], [0, -1, 0]])))  # (indices, offsets) or a MorphData
print(i, morph.get_targets(), morph.get_target_data(i).indices)                         # 1 ['smile', 'frown'] [0 1]
morph.set_target_name("frown", "sad")
print(morph.get_targets(), repr(morph.find_alias("sad")))                               # ['smile', 'sad'] Attribute("morph.sad")
print([repr(a) for a in morph.get_target_data_attrs(1)][1])                             # Attribute("morph.inputTarget[0].inputTargetGroup[1].inputTargetItem[6000].inputPointsTarget")

morphs = morph.serialize()                                        # a cgmath MorphList
print(type(morphs).__name__, [m.name for m in morphs], [m.name for m in morph.serialize(match_name="sm.*")])   # MorphList ['smile', 'sad'] ['smile']

# what serialize returned goes back in: each onto the target of its name
morph.set_target_data("sad", (np.array([7]), np.array([[0, 2, 0]])))
morph.set_target_data(morphs)
print(morph.get_target_data("sad").indices)                     # [0 1]
morph.set_target_data(morphs[1], tolerance=2.0)                 # one MorphData, onto its target; offsets of 1 pruned
print(morph.get_target_data("sad").indices, morphs[1].indices)  # [] [0 1] -- your data is copied, never changed
morph.set_target_data(morphs)
try:
    morph.set_target_data("sad")                                  # a name takes its data
except TypeError as e:
    print(str(e).split(":")[1].strip())                           # a target name or index takes its data

geo = morph.rebuild_target("sad", name="sad_geo")                 # a clean duplicate of the base with the offsets applied
print(repr(geo), np.round(np.array(geo.get_shape().get_points())[0, :3], 2))   # Transform("sad_geo") [-0.5 -1.5  0.5]

morph.delete()
morph = BlendShape.create(base, morphs, name="morph2")            # targets built from the data
print(morph.get_targets(), morph.serialize() == morphs)  # ['smile', 'sad'] True
print(morph.find_attr("weight")[:], morph.weight[:])     # [Attribute("morph2.smile"), Attribute("morph2.sad")] List([Plug("morph2.smile"), Plug("morph2.sad")])
```

To and from a `cgmath` file: `save` writes the `MorphList` (each target's
sparse offsets, its in-betweens, its name and its weight).
`BlendShape.load(path, base, ...)` from the class creates, as `create` does (a
second load stacks a second blendShape); a blendShape's own `load(path)` sets
the file's targets by name in place (a missing one added, its others kept).
The file comes first, then the geometry:

```python
import os
import tempfile

saved = morph.save(os.path.join(tempfile.mkdtemp(), "base_morph.npz"))
morph.set_target_data("sad", (np.array([0]), np.array([[0, 5, 0]])))
morph.load(saved)                            # the file's targets, in place
print(morph.get_target_data("sad").indices)  # [0 1]
again = BlendShape.load(saved, base, name="morph3")               # creates: a second blendShape on base
print(again.get_targets(), sorted(cmds.ls(type="blendShape")))    # ['smile', 'sad'] ['morph2', 'morph3']
try:
    BlendShape.load(base, saved)                                  # the geometry first
except TypeError as e:
    print(str(e).split(":")[0])                                   # BlendShape.load(targets, geometry) takes the file first, then the geometry
```

A morph's `at` is the weight its shape is reached at: 1 the full target, else
an in-between of the target of its name (`inputTargetItem[5000 + 1000 × at]`,
three decimals). `serialize` gives each target's shapes by `at`, with the
target's weight, the node's name as `deformer` and the mesh's uuid:

```python
from cgmath.geometry import MorphData, MorphList

cmds.file(new=True, force=True)
base  = cmds.polyCube(name="base", ch=False)[0]
smile = MorphData("smile", offsets=np.array([[0, 2, 0]], float), indices=np.array([0]), weight=0.25)
half  = MorphData("smile", offsets=np.array([[1, 0, 0]], float), indices=np.array([0]), at=0.5)
morph = BlendShape.create(MorphList([smile, half]), base)        # an in-between at 0.5, the target at 0.25
print([(m.name, m.at, m.weight) for m in morph.serialize()])    # [('smile', 0.5, 0.25), ('smile', 1.0, 0.25)]
print(morph.get_target_data("smile", at=0.5).offsets.tolist())  # [[1.0, 0.0, 0.0]]
```

`create` takes one mesh of a `cgmath` `Scene` too, a `Renderable`: its
`item.morphs` on the node holding its mesh's uuid (`Mesh.create(item, uuids=True)`
made it), or on a mesh given, which wins. Morphs of two deformers need
`deformer=`:

```python
src  = cmds.polyCube(name="src", ch=False)[0]
data = Mesh(src).serialize(uvs=False)
cmds.delete(src)                                                  # its uuid is free
scene = Scene("hero")
data.name, data.parent_uuid = "hero_geo", None
for m in (smile, half):
    m.mesh_uuid, m.deformer = data.uuid, "face_bs"
scene.add(data, smile, half)
item = scene.renderables()[0]
Mesh.create(item, uuids=True)
face = BlendShape.create(item)                                    # found by the mesh's uuid, named after the deformer
print(repr(face), face.get_targets(), face.smile.get())           # BlendShape("face_bs") ['smile'] 0.25
```

---

## 13. `ObjectSet`

```python
cmds.file(new=True, force=True)
cube  = Node(cmds.polyCube(name="cube", ch=False)[0])
mesh  = cube.get_shape()

group = ObjectSet.define("mySet")                                 # found, or made in the current namespace
print(repr(group), ObjectSet.define("mySet") == group)                                       # ObjectSet("mySet") True
group.add_members([cube, "cube.vtx[0:2]"])
print(group.get_members())                                                                   # [Transform("cube")] -- DAG nodes only
print(sorted((node, comp is None) for node, comp in group.get_members(as_components=True)))  # [(Transform("cube"), True), (Mesh("cubeShape"), False)]
print(sorted(cmds.sets("mySet", query=True)))                                                # ['cube', 'cube.vtx[0:2]'] -- set order is not stable, so sort

group.remove_members("cube.vtx[0:2]")
other = ObjectSet.create(name="other")
other.force_elements(cube)                                             # plain sets are not exclusive: cube is now in both
print(cmds.sets("mySet", query=True), cmds.sets("other", query=True))  # ['cube'] ['cube']
other.clear()
print(other.get_members())                                             # []

try:
    ObjectSet.define("cube")
except TypeError as e:
    print(e)                                                      # 'cube' is a transform, not an objectSet; Node('cube') is Transform("cube")
print(repr(ObjectSet.define("initialShadingGroup")))              # ShadingEngine("initialShadingGroup") -- a subtype passes, as the most derived class
```

---

## 14. `ShadingEngine` and the shaders

A shading engine is an `ObjectSet` with render wiring, and only
`cmds.sets(renderable=True)` builds one that accepts members — so
`ShadingEngine.create` does that. `for_material` finds the engine a
material feeds (or builds `<material>SG`), `x << sg` moves members in (from
whatever engine held them; `sg.assign` is refused: one way only), and
`get_face_members` reads per-face entries that the inherited `get_members`
drops.

```python
red = cmds.shadingNode("blinn", asShader=True, name="red")
print(ShadingEngine.for_material("red", create=False))            # None
sg = ShadingEngine.for_material("red")
print(repr(sg), sg.get_material(), sg.get_material_info(), sg.get_face_members())                             # ShadingEngine("redSG") red ['materialInfo1'] []
print(ShadingEngine.for_material("red") == sg, ShadingEngine.for_material("standardSurface1", create=False))  # True initialShadingGroup -- Maya 2027: True None

cube.f[0:2] << sg
print(sg.get_face_members())                             # [(Mesh("cubeShape"), array([0, 1]))]
print(Node("initialShadingGroup").get_face_members())    # [(Mesh("cubeShape"), array([2, 3, 4, 5]))] -- Maya carved the rest
print(cmds.sets("redSG", query=True), sg.get_members())  # ['cube.f[0:1]'] []

cube << sg                                                                                                    # the whole object
print(sg.get_face_members(), cmds.sets("redSG", query=True), cmds.ls(type="groupId"))                         # [(Mesh("cubeShape"), None)] ['cubeShape'] []
```

Maya never collapses "every face" entries back to object level; `<<` of the
whole object does:

```python
blue = ShadingEngine.create(name="blueSG")                        # wired, but feeds from nothing yet
print(blue.get_material())     # None
blue.set_material("lambert1")  # a node (its outColor) or a plug string
print(blue.get_material())     # lambert1

cube.f[0:2] << blue
print(sg.get_face_members(), blue.get_face_members())           # [(Mesh("cubeShape"), array([2, 3, 4, 5]))] [(Mesh("cubeShape"), array([0, 1]))]
cube.f[0:2] << sg                                               # every face is in redSG again, still as faces
print(cmds.sets("redSG", query=True))                           # ['cube.f[0:5]']
cube << sg                                                      # the whole object: one entry
print(cmds.sets("redSG", query=True))  # ['cubeShape']
print(mesh.get_material_bindings())    # red
```

The surface shaders are node classes, one per exact Maya type: `Lambert`,
`Blinn`, `Phong`, `PhongE`, `SurfaceShader`, `StandardSurface`,
`OpenPBRSurface`. They are siblings, so a blinn is a `Blinn` and never a
`Lambert`; `Material` is the reference that takes any surface shader, and
the class of a surface type with no class of its own (`anisotropic`, a
plug-in's shader). `define` and `create` build the network — the shader,
`<shader>SG` and its materialInfo — outside an active `with container()`
unless `container=True`; `.delete()` and `.rename()` act on the network,
and `cmds.delete` on one node. `rn.blinn()` makes the bare shader, with no
engine. In the DSL a shader node is a membership collection (`cube <<
gold`, `cube in gold`, `cube >> gold`: the root cheatsheet, section 36).

```python
from rig.bridges import nodes as rn
from rig.nodetypes import Blinn, Lambert, Material

gold = Blinn.define("gold", color=(1, 0.8, 0))                                 # made: gold, goldSG, its materialInfo
print(repr(gold), repr(gold.get_engine()), Blinn.define("gold") == gold)                                 # Blinn("gold") ShadingEngine("goldSG") True
print(repr(Blinn.create(name="gold")), repr(Node.create("blinn", name="b2").get_engine()))               # Blinn("gold1") ShadingEngine("b2SG")
print(repr(Node("red")), repr(Material("gold")), repr(Material.create(type="anisotropic", name="ani")))  # Blinn("red") Blinn("gold") Material("ani")
bare = rn.blinn(name="bare")
print(repr(bare), ShadingEngine.for_material("bare", create=False))           # Blinn("bare") None
try:
    Lambert("gold")
except NodeTypeError as e:
    print(e)                                       # 'gold' is a blinn, not a lambert; Node('gold') is Blinn("gold"); Material('gold') takes any surface shader; Blinn('gold').astype(Lambert) converts it

gold.rename("amber")
print(gold, gold.get_engine())             # amber amberSG
gold.delete()                              # amber, amberSG and its materialInfo
print(cmds.ls("amber*"), gold.is_valid())  # [] False
```

---

## 15. `DisplayLayer`

Exclusive, objects only, read from the node's own `drawOverride` input.
`defaultLayer` means "no layer": `of` answers `[]` there.
`DisplayLayer` is also the DSL's `Layer` (`rig.Layer is DisplayLayer`): a
layer node on the right of `<<` or `in` is the membership collection
(`cube << layer`, `cube in layer`, `layer.remove(cube)`, whose shorthand is
`cube << -layer`: the root cheatsheet, section 35). That is the one way in
and out of a layer: the raw `add_members` / `remove_members` an object set
has raise a TypeError naming these forms.

```python
layer = DisplayLayer.define("geometry")                           # empty; never becomes the current layer
print(repr(layer), layer.is_default(), DisplayLayer("defaultLayer").is_default())     # DisplayLayer("geometry") False True

cube << layer                                                                         # the node itself, never the subtree
print(layer.get_members(), DisplayLayer.of(cube), DisplayLayer.of(mesh))              # [Transform("cube")] [DisplayLayer("geometry")] []

grp = Transform.create(name="grp")
cube.set_parent(grp)
grp << layer
print(layer.get_members(), layer.get_members(no_recurse=False))   # [Transform("grp"), Transform("cube")] [Transform("grp"), Transform("cube")]

ref = DisplayLayer.define("ref")
cube << ref                                                                                      # exclusive: cube leaves geometry
print(DisplayLayer.of(cube), layer.get_members())  # [DisplayLayer("ref")] [Transform("grp")]
layer.remove(cube)                                 # not ours: left alone
print(DisplayLayer.of(cube))                       # [DisplayLayer("ref")]
try:
    layer.add_members(cube)
except TypeError as e:
    print(str(e)[:35])                                                                           # layer.add_members is not rig's form

ref.rename("reference")
ref.visibility.set(False)
print(DisplayLayer.find_all(), Node("cube").v >> None, cmds.getAttr("cube.overrideVisibility"))  # [DisplayLayer("defaultLayer"), DisplayLayer("geometry"), DisplayLayer("reference")] True False
ref.clear()
ref.delete()                                                                                     # members go back to defaultLayer
print(DisplayLayer.of(cube), cmds.objExists("reference"))                                        # [] False
from rig import Layer
print(Layer is DisplayLayer, cube in layer, DisplayLayer.of(grp))                                # True False [DisplayLayer("geometry")]
try:
    DisplayLayer("defaultLayer").delete()
except TypeError as e:
    print(e)                                                      # 'defaultLayer' cannot be deleted: it is the layer of no layer
```

---

## 16. `Choice`

A `choice` node's plugs have no fixed type; `Choice` resolves
`Attribute.get_data_type()` from whatever is wired to the selected input.

```python
cmds.file(new=True, force=True)
cube = Node(cmds.polyCube(name="cube", ch=False)[0])
pick = Node.create("choice", name="pick")
print(type(pick).__name__, pick.output.get_data_type(), pick.input[0].get_data_type())   # Choice Tdata Tdata

pick.input[0] << cube.tx
pick.input[1] << cube.matrix
pick.input[2] << cube.get_shape().outMesh
print(pick.input[0].get_data_type(), pick.input[1].get_data_type(), pick.output.get_data_type())  # doubleLinear matrix doubleLinear
pick.selector.set(1)
print(pick.output.get_data_type(), len(pick.find_attr("output").get()))                           # matrix 16
pick.selector.set(2)
print(pick.output.get_data_type(), type(pick.output.get()[0]).__name__)                           # mesh MeshData -- traced back to the source shape
```

Its inputs are typed attributes that hold any data, as a `rig.Typed` one:
an input takes a plug whole, whatever it held (no shorthand node, no split
into channels), and a number as a value.

```python
before = set(cmds.ls())
pick.input[3] << cube.t            # a double3, connected whole
pick.input[3] << cube.worldMatrix  # rewired across kinds
pick.input[4] << 2.0
print(set(cmds.ls()) - before, cmds.listConnections("pick.input[3]", plugs=True), pick.input[4].get())   # set() ['cube.worldMatrix'] 2.0
```

---

## 17. `Follicle`

`create_on_mesh` builds a follicle on a mesh at the UV under a reference
transform and wires its transform; `constrain` point / orient constrains
something to that transform.

```python
cmds.file(new=True, force=True)
cube  = Node(cmds.polyCube(name="cube", ch=False)[0])
probe = Transform.create(name="probe")
probe.t.set(0.25, 0.5, 0.25)

rivet = Follicle.create_on_mesh(cube, probe, name="rivet")
print(repr(rivet), rivet.get_parent(), np.round(rivet.get_parent().t.get(), 3))  # Follicle("rivetShape") rivet [0.25 0.5  0.25]
print(rivet.inputMesh.get_connected_attrs(src=True, dst=False))                  # [Attribute("cubeShape.outMesh")]

target = Transform.create(name="target")
rivet.constrain(target)
print(cmds.listRelatives("target", type="constraint"))  # ['target_pointConstraint1', 'target_orientConstraint1']
rivet.set_uv([0.1, 0.2])
print(rivet.parameterU.get(), rivet.parameterV.get())   # 0.1 0.2
```

---

## 18. `Reference`

`Reference.create(path, namespace)` references a file and returns the
reference node; `get_namespace()` and `get_file_path()` read
`cmds.referenceQuery`. Needs a scene on disk, so this block is not run by
the vetter. Maya keeps a reference node locked (`ref.unlock()` is refused:
unlocked, it could be deleted under
its reference). A referenced node's `lock()` / `unlock()` is refused too:
Maya records no reference edit for a `lockNode`, so the change would be
gone at the next open; a plug lock on it is a reference edit, and works.

<!-- notest -->
```python
import os, tempfile

cmds.file(new=True, force=True)
cmds.polyCube(ch=False, name="cube")
path = os.path.join(tempfile.mkdtemp(), "asset.ma").replace("\\", "/")
cmds.file(rename=path)
cmds.file(save=True, type="mayaAscii", force=True)
cmds.file(new=True, force=True)

ref = Reference.create(path, namespace="hero")
print(repr(ref), ref.get_namespace(), ref.get_file_path() == path)  # Reference("heroRN") hero True
print(ref.get_nodes()[:2], Reference.find_by_path(path))            # [Transform("hero:cube"), Mesh("hero:cubeShape")] [Reference("heroRN")]

again = Reference.create(path, namespace="hero")                  # Maya makes it hero1, path {1}
print(again.get_namespace(), again.get_file_path(copy_number=True).endswith("{1}"), again.get_file_path() == path)  # hero1 True True

print(ref.is_locked(), ref.lock() is ref)                                                                           # True True -- a reference node stays locked
try:
    Node("hero:cube").lock()
except RuntimeError as e:
    print(str(e).split(" Maya")[0])                               # 'hero:cube' is referenced:
Node("hero:cube").tx.lock()                                       # a plug lock is a reference edit

ref.delete()                                                      # cmds.file(removeReference=True)
print(cmds.objExists("hero:cube"), Reference.find_by_path(path))  # False [Reference("heroRN1")]
```

---

## 19. Name helpers

Pure string functions; nothing here touches the scene. Each lives beside the
class that uses it: `dg_node` (short names), `joint`
(`replace_suffix`) and `geometry` (component range strings).

```python
print(get_short_name("|grp|ns:cube"), get_short_name("|grp|ns:cube", namespace=False))  # ns:cube cube
print(replace_suffix("arm_L_jnt", "ctl"), replace_suffix("arm", "ctl"))                 # arm_L_ctl arm_ctl
```

Component ids to the range strings Maya stores. `iter_component_ranges`
takes a flat, ordered list; `iter_component_tokens` sorts, dedupes and
handles the `(N, 2)` and `(N, 3)` forms of surfaces and lattices.

```python
print(list(iter_component_ranges("vtx", [1, 2, 3, 5, 7, 8])))                # ['vtx[1:3]', 'vtx[5]', 'vtx[7:8]']
print(list(iter_component_tokens("f", np.array([4, 6, 5, 4]))))              # ['f[4:6]']
print(list(iter_component_tokens("cv", [[1, 0], [1, 1], [2, 5]])))           # ['cv[1][0:1]', 'cv[2][5]']
print(list(iter_component_tokens("pt", [[0, 0, 0], [0, 0, 1], [1, 2, 3]])))  # ['pt[0][0][0:1]', 'pt[1][2][3]']
```

---

## 20. `cmds` results as typed nodes, and `Axis`

`maya.cmds` hands back names; `Node` turns one into its typed node. The
DSL's `rig.bridges.commands` does this for every command, returning nodes
and `List`s.

```python
cmds.file(new=True, force=True)
made = Node(cmds.polyCube(name="pc", ch=False)[0])
print(repr(made), type(made).__name__)                           # Transform("pc") Transform
print([Node(x) for x in cmds.listRelatives("pc", shapes=True)])  # [Mesh("pcShape")]
```

`Axis` names the mirror plane for `Mesh.mirror_map`, which takes cgmath's
`cgmath.geometry.mesh.Axis` too (the same `X` / `Y` / `Z`); anything else
is a `TypeError` before the map is read.

```python
print(Axis.X, Axis.Z.value)  # Axis.X 2
```

---

## 21. `plugins` — `load_plugin` and undo

`load_plugin` is a context manager: a plug-in bundled in `rig/plugins`
loads by full path (once per session: while its command is in `maya.cmds`,
nothing is queried), any other name by name from `MAYA_PLUG_IN_PATH`. With
`unload_on_exit=True` it unloads, when the block ends, only what it loaded;
Maya refusing (the plug-in still in use) is a warning.

```python
print(bundled_plugin_path("undoable_api_command").endswith("undoable_api_command.py"), bundled_plugin_path("nope"))   # True None
with load_plugin("undoable_api_command"):
    print(cmds.pluginInfo("undoable_api_command", query=True, loaded=True))   # True
try:
    with load_plugin("noSuchPlugin"):
        pass
except RuntimeError as e:
    print(str(e)[:44])                                            # Plug-in, "noSuchPlugin", was not found on MA
```

Maya puts an API edit (`MFnMesh.setPoints`, `MPlug.setDouble`, ...) on
the undo queue only through a registered command. The bundled plug-in
registers one, `rigUndoableAPICommand` (a name of rig's own), for any
object with `doIt` / `undoIt` / `redoIt`: `cmds.rigUndoableAPICommand(obj)`
runs `obj.doIt()` at once as one undo step, and
`cmds.rigUndoableAPICommand.run(obj)` is the same step without the
command's own chunk (inside a `rig.undo_chunk`, both join that chunk's
step). The object's rules:

* **Apply the change first, in `doIt`**: the call runs it. `doIt` checks
  the edit and keeps what `undoIt` needs before it changes anything; an
  exception out of `doIt` queues nothing.
* **`undoIt` puts the scene back, `redoIt` applies the change again.**
* **No `cmds` calls inside `undoIt` / `redoIt`**, and no `cmds` edit in
  `doIt`: API only. A `cmds` call in `undoIt` / `redoIt` is not recorded,
  and Maya replays the `cmds` edits `doIt` made on top of `redoIt` (a
  relative move lands twice).
* The object is handed over for that one call, and released when its step
  leaves the queue (a flush, a new scene).

rig's own API edits keep these rules and go through `.run(obj)`, one step
each: `Mesh.set_points`, the UV set edits (`add_uv_set`, `rename_uv_set`,
`delete_uv_set`, `set_uv_data`), the colour set edits (`add_color_set`,
`ColorSet.set_data`, `ColorSet.delete`) and `SkinCluster.set_weights`.
`Mesh.create` and `NurbsCurve.create` need no command: their shape rides a
recorded `createNode` transform (with `transform=`, the shape then goes
under the target through the command, the selection and the hilite list
untouched, and the ride is deleted). The DSL's connects and value sets use
the command too, one step per statement ([root CHEATSHEET section 38](../CHEATSHEET.md#38-undo)),
and rig loads the plug-in itself at its first edit of a session. Without
it, the edits above raise a `RuntimeError` that names the missing plug-in,
where rig looked and Maya's reason; the connects, the sets and the move
under `transform=` (a recorded `parent -shape`) take `cmds`.
While those steps are on the undo queue, Maya refuses to unload the
plug-in (a `load_plugin(..., unload_on_exit=True)` that loaded it warns) until
`cmds.flushUndo()`.

```python
from maya.api import OpenMaya as om

class SetX:
    """translateX set through the API, as one undo step."""

    def __init__(self, node, value):
        self.plug  = om.MSelectionList().add(f"{node}.translateX").getPlug(0)
        self.value = float(value)
        self.old   = None
        with load_plugin("undoable_api_command"):
            cmds.rigUndoableAPICommand(self)       # runs doIt now

    def doIt(self):
        self.old = self.plug.asDouble()            # keep what undoIt needs,
        self.plug.setDouble(self.value)            # then apply the change

    def undoIt(self):
        self.plug.setDouble(self.old)

    def redoIt(self):
        self.plug.setDouble(self.value)

cmds.undoInfo(state=True)
loc = cmds.spaceLocator(name="loc")[0]
SetX(loc, 5.0)
print(cmds.getAttr("loc.tx"))  # 5.0
cmds.undo()
print(cmds.getAttr("loc.tx"))  # 0.0
cmds.redo()
print(cmds.getAttr("loc.tx"))  # 5.0
cmds.undo()
cmds.redo()
print(cmds.getAttr("loc.tx"))  # 5.0
```

## 22. `AnimCurve` and the curve classes

`AnimCurve` is the class of every animation curve (`animCurve`, abstract)
and of the types with no class of their own (a driven key's
`animCurveU*`); `AnimCurveTL` / `TA` / `TU` / `TT` are one timed type each.
`AnimCurve("x")` refers to any curve, a typed class to its type only.
Called with values, `AnimCurve([...])` returns **keys**, the value
`plug << AnimCurve(...)` keys a plug with (the root
[CHEATSHEET, section 39](../CHEATSHEET.md#39-animation-curves)); a typed
class called with values is a `TypeError`, and `Cls.create(keys)` is the
spelling for "a curve of this type with these keys". Values and times are
in the UI's units, the curve's Maya attributes are keywords set after the
keys (so `postInfinity=` is set on every run of a `define`; the keys'
`post_infinity=` is compared, and keys a curve holds already write
nothing), and the selection is kept.

```python
from rig import AnimCurve, AnimCurveTL, AnimCurveTU, NodeTypeError

cmds.file(new=True, force=True)
cmds.undoInfo(state=True, infinity=True)
blink = AnimCurveTU.create([0, 1, 0], times=[0, 2, 4], name="blink")   # new, unconnected
print(repr(blink), blink.get_key_count())             # AnimCurveTU("blink") 3
print(repr(Node("blink")), repr(AnimCurve("blink")))  # AnimCurveTU("blink") AnimCurveTU("blink")
try:
    AnimCurveTL("blink")
except NodeTypeError as err:
    print(str(err).split("; ")[-1])                      # AnimCurve('blink') takes any curve
try:
    AnimCurveTU([0, 1])
except TypeError as err:
    print(str(err)[:44])                                 # AnimCurveTU([...]) refers to a curve by name
print(type(AnimCurve([0, 1])).__name__)                  # _Keys

lid = AnimCurveTU.define("lid", [0, 1], tangents="step", post_infinity="cycle_relative")   # made
print(cmds.keyTangent("lid", query=True, outTangentType=True), cmds.getAttr("lid.postInfinity"))   # ['step', 'step'] 4
cmds.flushUndo()
again = AnimCurveTU.define("lid", [0, 1], tangents="step", post_infinity="cycle_relative")   # found, the same keys
print(again == lid, cmds.undoInfo(query=True, undoQueueEmpty=True))   # True True
AnimCurveTU.define("lid", [0, 1, 0], tangents="step")                 # found: its keys replaced in place
print(lid.get_key_count(), cmds.undoInfo(query=True, undoName=True))  # 3 rig.define
```

```python
spin = AnimCurveTL.create([0, 10], times=[0, 24], name="spin")
keys = spin.get_keys()                                   # the keys as a value, UI units
print(keys.values, keys.times, keys.out_tangents)                                         # [ 0. 10.] [ 0. 24.] ['linear' 'linear']
print(spin.evaluate([0, 12, 24]), spin.evaluate(6))                                       # [ 0.  5. 10.] 2.5
spin.set_keys([0, 3], times=[0, 10], out_slopes=[0.5, np.nan])                            # one step
print(cmds.undoInfo(query=True, undoName=True), round(spin.get_keys().out_slopes[0], 4))  # rig.AnimCurve.set_keys 0.5

cube = rc.polyCube(name="cube", constructionHistory=False)[0]
cube.t << AnimCurve([0, 1])  # three animCurveTL
cube.v << blink.output       # share one curve: a plain connect
print(AnimCurve.of(cube.t))                           # List([AnimCurveTL("cube_translateX"), AnimCurveTL("cube_translateY"), AnimCurveTL("cube_translateZ")])
print(len(AnimCurve.of(cube)), AnimCurveTU.of(cube))  # 4 List([AnimCurveTU("blink")])
```

`set_keys` and a `define` that updates follow the rules of `plug <<
AnimCurve(...)` for the plugs the curve keys: a curve that keys a locked
plug refuses with `InjectionError` (even with the keys it holds; unlock
first), and the default out tangent is a step when every plug it keys is a
bool or an enum, so keys it holds write nothing.

```python
from rig import InjectionError
from rig.spec import lock

cube.tx << lock
try:
    AnimCurve.of(cube.tx)[0].set_keys([5, 6])
except InjectionError as err:
    print(str(err).split("Unlock first: ")[1].split(" (")[0])   # Plug('cube.translateX').unlock()
cube.tx.unlock()
blink.set_keys([1, 0, 1])                                         # it keys cube.v, a bool: a step
print(cmds.keyTangent("blink", query=True, outTangentType=True))  # ['step', 'step', 'step']
```

---

## Where to go next

| Read | For |
|---|---|
| [`README.md`](README.md) | the map of classes, how `Node` resolves, when to reach for the typed methods, the verified behaviour |
| [`../README.md`](../README.md) | the `rig` DSL itself: `Node`, `Plug`, `<<` and `>>`, `List`, `rig.bridges` |
| [`../CHEATSHEET.md`](../CHEATSHEET.md) | every operator and top-level name of the DSL, runnable |
