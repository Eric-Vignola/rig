# `rig` Cheatsheet

Every public name of the language, one small runnable block each: the
core (`Node`, `Plug`, `List`, the operators, containers), the
function libraries, and the membership grammar (tags, layers,
materials). The blocks run top to bottom as one script and share a
namespace, notebook style; every section that needs a clean scene
starts with one.

Concepts and conventions live in [`GUIDE.md`](GUIDE.md). The
subpackages have their own cheatsheets: [`spec/`](spec/CHEATSHEET.md)
for attribute specs and modifiers, [`bridges/`](bridges/CHEATSHEET.md)
for `maya.cmds` and the node factories, [`nodetypes/`](nodetypes/CHEATSHEET.md)
for the node classes and their typed methods.

The data paths (`serialize`, `save` / `load`, `create(data)`) are written
against cgmath 4.0.0rc1 (`4a9a226`, 2026-11-19); rig names the cgmath
commit it was verified on here and in [`GUIDE.md`](GUIDE.md#requirements).

---

## Contents

| # | Section | Covers |
|---|---|---|
| — | [Setup](#setup) | `mayapy` bootstrap, an empty scene |
| 1 | [Node](#1-node) | the typed node, `str` / `repr`, hash and equality, `Node(plug)`, `>> None`, `Node.create` / `find_all`, the three verbs (refer / define / create) and the errors, `Node.wrap`, `lift`, a deleted or freed node, `lock()` / `unlock()` / `is_locked()` |
| 2 | [Plug — read, set, connect](#2-plug--read-set-connect) | attribute access, sibling fallback, `>> None`, `<< value`, `<< plug`, `<< None`, a value over keys, a constraint or a wire, chaining, `node.tx = 5` and Python state, enum field names, `plug.get_node()`, instance paths |
| 3 | [Plug — compounds, multis, aliases](#3-plug--compounds-multis-aliases) | `[a, b, c]` fan-out, `skip` / `lock` / `None` slots, all or nothing, `[:]` slicing, multi attrs, a `Typed` slot that holds any data, blendShape targets |
| 4 | [Plug — connections, hashing, equality](#4-plug--connections-hashing-equality) | `get_inputs` / `get_outputs`, `==` builds a node or folds, `equals`, dict and set keys, the one truth value (two plugs), `plug == None` refused |
| 5 | [Plug — `>>` clones and publishes](#5-plug---clones-and-publishes) | `plug >> Node`, `plug >> "newName"`, a taken name refused, `plug >> container` |
| 6 | [List](#6-list) | construction, broadcast, one value for all or one each, slicing, fancy indexing, `>> None`, string probes, `set()`, `lock()` / `unlock()` |
| 7 | [Arithmetic](#7-arithmetic) | `+ - * / ** // %`, reflected forms, `-x`, a plain string is no operand, what each builds |
| 8 | [Matrices and quaternions](#8-matrices-and-quaternions) | `wm * wim`, point-matrix, `**`, quaternion routing, auto-decompose, `node << matrix` |
| 9 | [Logic, comparisons, `condition`, `constant`](#9-logic-comparisons-condition-constant) | `& \| ^ ~`, `== != < <= > >=`, per-channel fan-out, `condition(...)`, `constant(...)`, Python's `if` and DSL comparisons (no truth value, no folding) |
| 10 | [Components](#10-components) | `vtx` / `cv` / `pt` handles, `f` / `e`, `Components(...)`, `get_indices()` / `get_count()` / `get_names()`, `>> None`, a lattice `pt[s]` refused |
| 11 | [Containers](#11-containers) | `with container(...)`, nesting and flattening, `container.add`, `container=False`, typed creators, publishing, `Container`, locking a container, when a new node joins |
| 12 | [Options, `force_nodes`, `cleanup`](#12-options-force_nodes-cleanup) | `set_options` / `get_options` / `ContainerOptions`, constant folding, the data's uuids (`uuids`), garbage collection, a locked container kept |
| 13 | [`memoize`, `vectorize`, `prune_memoize_caches`](#13-memoize-vectorize-prune_memoize_caches) | the two decorators and the cache sweep |
| 14 | [`sequences` and `arguments`](#14-sequences-and-arguments) | two asymmetric generators, for scripts (rig's broadcasts are strict) |
| 15 | [`NodeOp` and the target Maya version](#15-nodeop-and-the-target-maya-version) | version-keyed impls, `set_options(maya_version=...)`, `set_target_version` |
| 16 | [`InjectionError`](#16-injectionerror) | the one thing `<<` refuses, re-running over a locked plug |
| 17 | [Function libraries: the map](#17-function-libraries-the-map) | the nine modules and twelve verbs, folding, memoisation, `List` broadcast, the seven rules |
| 18 | [`functions` — scalar math](#18-functions--scalar-math) | `abs` `int` `trunc` `floor` `ceil` `sign` `round` `clamp` `sqrt` `pow` `exp` `log` `rev` |
| 19 | [`functions` — lists: reduce, pick, search](#19-functions--lists-reduce-pick-search) | `sum` `avg` `max` `min` `argmax` `argmin` `all` `any` `diff` `cumsum` `choice` `searchsorted` |
| 20 | [`functions` — time, constants, comparison and logic](#20-functions--time-constants-comparison-and-logic) | `frame` `pi` `inf`, `equal` and the comparison wrappers, `logical_and` / `or` / `xor` / `not` |
| 21 | [`trigonometry`](#21-trigonometry) | `sind` .. `atan2d` in degrees, `sin` .. `atan2` in radians, `degrees` / `radians` |
| 22 | [`matrix` — read a matrix](#22-matrix--read-a-matrix) | `decompose`, `to_euler` / `to_quaternion`, `translation` / `rotation` / `scale_of`, `axis` / `row` / `column`, `determinant`, `dist` |
| 23 | [`matrix` — build and transform](#23-matrix--build-and-transform) | `compose`, `fourbyfour`, `aim`, `multiply` / `add` / `inverse` / `transpose` / `normalize`, `transform_point` / `transform_vector` |
| 24 | [`matrix` — blend](#24-matrix--blend) | `lerp` vs `blend` vs `slerp` vs `pow` |
| 25 | [`vector`](#25-vector) | `X` `Y` `Z`, `dot` / `cross` / `triple_product`, `length` / `normalize` / `dist`, `angle`, `rotate`, `lerp` / `slerp` / `elerp` |
| 26 | [`quaternion`](#26-quaternion) | Hamilton arithmetic, `angle`, conversions, `slerp` / `pow`, axis-angle both ways |
| 27 | [`euler`](#27-euler) | `reorder`, `to_matrix` / `to_quaternion`, `slerp`, rotate-order names and numbers, on functions and on plugs |
| 28 | [`interpolate`](#28-interpolate) | `sequence` and its `method=` / `ends=`, `interp` (numpy.interp), `smoothstep` / `smootherstep`, `inverse_lerp` |
| 29 | [`tween`](#29-tween) | the 42 easing curves by family, extrapolation |
| 30 | [`random`](#30-random) | `value` / `uniform` / `randint` and the `3D` variants, `seed`, `trigger` |
| 31 | [The cross-type verbs at `rig.*`](#31-the-cross-type-verbs-at-rig) | `dist` `lerp` `slerp` `blend` `elerp` `normalize` `inverse` `angle` `to_euler` `to_quaternion` `to_matrix`, the routing table |
| 32 | [The membership grammar](#32-the-membership-grammar) | `x << c` / `c.remove(x)` (shorthand `x << -c`) / `x << Kind()` / `x in c` / `x >> c` / `x >> Kind()` for `Tag`, materials and layers; a name on the right never creates; the plug refusal; the rejected spellings |
| 33 | [Components as members](#33-components-as-members) | the bare handle is the whole kind, `sph.vtx` is all points, no `__len__`, `List` pairing |
| 34 | [Tag](#34-tag) | one category per tag, `.set` / `.clear` / `.rename` / `.delete`, `in` and queries as arrays, `componentTagExpression`, procedural `polyCube` tags and `at=` |
| 35 | [Layer](#35-layer) | `Layer is DisplayLayer`: `define` / refer / `create`, exclusive, `in`, `Layer.of`, `defaultLayer` as no layer, the layer node's verbs |
| 36 | [Materials](#36-materials) | the shader node classes: `define` / refer / `create`, `Material`, `Default`, attributes, containers, per-face carving, green faces, `in` and face ids, `ShadingEngine.repair` / `tidy`, the network verbs |
| 37 | [Shader conversion](#37-shader-conversion) | `mat.astype(Phong)` (in place), `Material(name).astype`, the `Conversion` report (`dry_run=`), parked attributes, `strict=` / `park=`, other objects of the old node, undo |
| 38 | [Undo](#38-undo) | what one undo step is (a statement's connects and value sets are one), a lock's step, a keying statement's step, `rig.undo_chunk` as a context manager and a decorator, an error mid-statement, rig's undo plug-in: loading, unloading, working without it, a container's member add |
| 39 | [Animation curves](#39-animation-curves) | `plug << AnimCurve([...])`: the curve type the plug takes, units, shapes, per-channel lists, `List` broadcasts and pairs, tangents / slopes / weights / infinity, the re-run, what each statement returns, a driven plug (Maya against rig), the refusals; `AnimCurve("x")`, `AnimCurveTL` / `TA` / `TU` / `TT` `.create` / `.define`, `AnimCurve.of`, `get_keys` / `set_keys` / `get_key_count` / `evaluate`; a `ClipData` built and keyed |
| 40 | [`rig.run`: a file as if in a fresh Python](#40-rigrun-a-file-as-if-in-a-fresh-python) | `rig.run(path, inputs, argv=, shared=)`: the file as `__main__`, several files in one namespace, your modules read from disk again on every run, what is shared, the `Run` mapping and `run.call`, one undo step, what comes back after a run, errors and `sys.exit`, the paths, the limits |
| 41 | [`rig.exec`: a string of code as if in a fresh Python](#41-rigexec-a-string-of-code-as-if-in-a-fresh-python) | `rig.exec(source, inputs, argv=, shared=)`: the code as `python -c` runs it, dedented first, the session's `sys.path`, `rig.run`'s imports and `Run`, one undo step named after the first line, outside `__all__` |
| 42 | [A cgmath Scene in Maya](#42-a-cgmath-scene-in-maya) | `rig.load_scene(path)` and `rig.create_scene(scene)`: the nodes, each mesh, its blendShape and its skin, then the take; any number of copies, `uuids=True` for the data's uuids, `with rig.uuids():` for every create of a block; the steps by hand (`Mesh` / `BlendShape` / `SkinCluster.create(item)`, `node.key_hierarchy(clip)`), what is left out |
| 43 | [`rig.fuse()`: math in one node](#43-rigfuse-math-in-one-node) | `with rig.fuse():` and `set_options(fuse=True)`: scalar, vector, euler, quaternion and matrix math as a `Fused` value, compiled into `rigExpression` nodes when it is connected or used; what joins a node, what fuses (rig's own functions and its type shorthand too), numpy's rules and Maya's nodes', rig's plug-in `rig.mll`, one undo step; `rig.unfuse()`, back into rig's network |

---

## Setup

Runs under `mayapy` from a terminal and, harmlessly, inside a Maya session.
Nothing ships as a scene file: every block builds what it needs.

```python
from maya import standalone
try:
    standalone.initialize()          # running from mayapy; inside Maya this raises and is skipped
except Exception:
    pass
from maya import cmds
cmds.file(new=True, force=True)

import numpy as np

from rig import Node, Plug, List
print(cmds.about(version=True))      # the Maya this page was vetted on
```

The Maya version matters: on 2024+ the arithmetic operators build the native
`sum` / `multiply` / `equal` / `and` nodes; on older releases, or when you
target one (section 15), they build the classic `plusMinusAverage` /
`multiplyDivide` / `condition` networks. The result plugs below are the
2024+ spellings.

On 2024+ a literal never goes into the array input of `multiply`, `average`,
`max` or `min`: Maya does not save an element of a numeric array that holds
its default (0), so `x * 0` would read `x` once the scene is saved and
opened again. With a literal operand, `x * 2` builds a `lerp`
(input1 = 0, input2 = `x`, weight = 2, exactly `x * 2` in double precision),
`f.avg([x, 3])` a `lerp` with weight 0.5, and `f.max([x, 0])` /
`f.min([x, 0])` a `clampRange` bounded by the literal. `x + 0` keeps the
`sum` node, which adds a lost 0 just the same.

rig works in Maya's default units, centimetres and degrees (at any frame
rate): its math is built and checked in them. In a scene set to others,
some of it gives other values:

* in radians, `rig.fuse()`'s nodes (section 43) read and write angles in
  degrees, where rig's network works in the scene's unit:
  `node1.tx + node2.rx` differs between the two;
* in another linear unit, on Maya 2024 to 2026, whose math nodes take
  distances and compute in centimetres, rig's network multiplies and
  divides distances in centimetres: `a.tx * 2` with `a.tx` at 1 m gives
  200 m (fused math, and Maya 2027, give 2 m). Sums are right.

rig warns once in such a scene, at its first statement (`Warning: rig:
this scene works in m and deg: ...`), and again once a scene is made or
opened or its units change.

---

## 1. Node

`Node(x)` gives the node of any Maya node in its typed class: a
`Transform`, a `Mesh`, ..., or the `DGNode` / `DAGNode` fallback, from
[`rig.nodetypes`](nodetypes/README.md). `Node` is the root of those classes,
so the DSL and the typed methods are on one object: attribute access
returns a `Plug`, and `a.list_attr()` is a `DGNode` method. Two node objects
of one node are equal and one key. That key is the node's long name, so a
rename changes it; a `Plug`'s key survives one (section 4).

```python
a = Node.create("transform", name="a")  # createNode, registered with the active container scope
b = Node("a")                           # the node named "a"
print(str(a), repr(a), isinstance(a, Node))             # a Transform("a") True
print(a == b, a is b, hash(a) == hash(b), len({a, b}))  # True False True 1  -- two objects, one node
print(cmds.objExists(a), cmds.nodeType(a))              # True transform  -- a node passes straight into cmds
print(a.list_attr()[:2])                                # [Attribute("a.message"), Attribute("a.caching")]  -- a DGNode method
```

`Node(x)` is `x` for a node object. `Node(plug)` is the node the plug was
read from and `Node("node.attr")` the node named before the first `.`;
`node >> None` is the node itself. Anything that names no node raises
(`Node(3)` is a `ValueError`).

```python
print(Node(a) is a, Node(a.tx) is a, repr(Node("a.translate")))  # True True Transform("a")
print((a >> None) is a)                                          # True
```

`Node.create(type, ...)` runs the typed create of a type a node class is
registered for (`transform`, `joint`, `skinCluster`, `shadingEngine`, ...,
[`rig.nodetypes`](nodetypes/README.md)) and `createNode` for any other;
`Node.find_all(type)` lists the nodes of a type.

```python
jnt = Node.create("joint", name="jnt", parent=a)  # Joint.create, under a
md  = Node.create("multiplyDivide", name="md")    # createNode
print(repr(jnt), jnt.get_parent(), repr(md))                    # Joint("jnt") a DGNode("md")
print(Node.find_all("joint"), Node.find_all("multiplyDivide"))  # [Joint("jnt")] [DGNode("md")]
```

A node class names a node too, and follows the
[construction rule](GUIDE.md#the-construction-rule): naming never creates;
`define` makes sure; `create` makes new; declarations go inside a node.

| | refer `Cls("x")` | define `Cls.define("x", ...)` | create `Cls.create(name="x", ...)` |
|---|---|---|---|
| writes the scene | never | makes `x` when it is missing; sets the values given either way (`update=False`: a found node is left as it is) | always |
| `x` missing | `NodeNotFoundError` | made, with the attributes | made |
| `x` exists | that node, most derived class | that node | a new one (`x1`) |
| `x` only elsewhere, or another type | the node if unique / `NodeTypeError` | refused (pass `parent=` or the namespace) / `NodeTypeError` | — |

A reference returns the most derived class (`Transform("jnt")` is the
joint) and refuses anything else with one family of errors:
`NodeNotFoundError` and `AmbiguousNodeError` (both `NodeLookupError`) and
`NodeTypeError`, each also a `TypeError` and a `ValueError`, so older
`except` clauses still catch them. `Cls.exists("x")` is whether `Cls("x")`
would return a node.

```python
from rig import NodeNotFoundError, NodeTypeError
from rig.nodetypes import Joint, Transform

print(repr(Transform("a")), repr(Transform("jnt")), Transform("jnt") == jnt)  # Transform("a") Joint("jnt") True
print(Transform.exists("jnt"), Transform.exists("md"), Joint.exists("nope"))  # True False False
for bad in (lambda: Joint("jnt1"), lambda: Joint("a"), lambda: Transform("a", tx=1)):
    try:
        bad()
    except (NodeNotFoundError, NodeTypeError, TypeError) as err:
        print(type(err).__name__, str(err).split(";")[0])
# NodeNotFoundError no joint named 'jnt1' (did you mean 'jnt'?)
# NodeTypeError 'a' is a transform, not a joint
# TypeError Transform('a', ...) refers to an existing transform and takes no attributes

hub = Transform.define("hub", tx=2)                           # missing: made, with tx
print(Transform.define("hub", tx=5) == hub, hub.tx >> None)  # True 5.0 -- found, and tx set: the script is the source of truth
Transform.define("hub", tx=7, update=False)                  # update=False: a found node is left as it is
print(hub.tx >> None, repr(Transform.create(name="hub")))    # 5.0 Transform("hub1")
```

`Node.wrap` turns a `maya.cmds` result into nodes and `List`s, and `lift`
casts a string or a typed `Attribute` to the DSL, a node or a `Plug` (a
typed `Attribute` keeps the node it was read from, as `Plug(attr)` does).

```python
from rig import lift

print(repr(Node.wrap(cmds.createNode("transform", name="c"))))   # Transform("c")
cmds.select("a", "c")
print(repr(Node.wrap(cmds.ls(selection=True))))                  # List([Transform("a"), Transform("c")])
print(Node.wrap(5.0), Node.wrap(None), Node.wrap("not a node"))  # 5.0 None not a node  -- passthrough
print(repr(lift("a")), repr(lift("a.tx")), lift(a) is a)         # Transform("a") Plug("a.translateX") True
```

`node << spec` declares an attribute and `node >> spec` an output-only
one (`writable=False`); declared again, the attribute keeps its value and
connections and takes the settings given
([`spec/CHEATSHEET.md`](spec/CHEATSHEET.md), section 10). `node << matrix`
decomposes onto the transform (section 8); a tag, a material or a layer
node is membership (section 32). A bare value on a node is a `TypeError`.
The new plug is owned by the node it was added to.

```python
from rig.spec import Float

blend = a << Float("blend")
print(repr(blend), blend.get_node() is a)                      # Plug("a.blend") True
print(repr(a >> Float("result")))                              # Plug("a.result")
print(cmds.attributeQuery("result", node="a", writable=True))  # False
try:
    a << 5
except TypeError as err:
    print(type(err).__name__)                             # TypeError
```

A handle never falls back to a name. A node or `Plug` whose node was
deleted raises `RuntimeError("... already deleted!")`, even once another
node has taken the name, and an undo brings it back. A plug built from a
string or an MPlug, never asked for its node, keeps a handle of that node
and raises the same. A new scene, a file open or a reference unload frees
the node for good; the error then names the class only, or, for such a
plug, the node by the name the plug was built with. Every read of a freed
plug raises it, `get_name()` and `get_mobject()` too, and so does a DSL function given
one (`rig.normalize(plug)`), before it builds anything.

```python
held = Node.create("transform", name="held")
tx   = held.tx
ty   = Plug("held.ty")                         # built from a string, never asked for its node
cmds.delete("held")
cmds.createNode("transform", name="held")      # another node takes the name
for probe in (lambda: tx >> None, lambda: held.ty, lambda: ty >> None):
    try:
        probe()
    except RuntimeError as err:
        print(err)
# held already deleted!
# held already deleted!
# held already deleted!
tz = Plug("held.tz")                           # the new node's
cmds.file(new=True, force=True)
for probe in (lambda: a.tx, lambda: tz >> None):
    try:
        probe()
    except RuntimeError as err:
        print(err)
# Transform node (freed by a new scene, a file open or a reference unload) already deleted!
# held node (freed by a new scene, a file open or a reference unload) already deleted!
```

Its name is the one thing a deleted or freed node still answers: `str(node)`
is the last name it was known by, marked (`"held (deleted)"`), for everyone:
your code, `print`, an f-string, logging, and Maya. Its repr is
`Transform("held", deleted)`. A plug of one is marked the same way (`str`:
`"held.translateX (deleted)"`, repr: `Plug("held.translateX", deleted)`),
and so are a selection on one (`Components("heldShape.f[0:2]", deleted)`,
its str and its repr) and a membership token of a deleted layer or material
(`-DisplayLayer("L", deleted)`, its str `"L (deleted)"`). The marked name
names no Maya node, so `maya.cmds` given the node, a plain list holding it,
or a `List` raises Maya's own error instead of crashing (`cmds.delete([gone,
live])` deletes nothing). rig itself never reads a name through `str()`:
every rig operation on the node, `get_name()` included, raises `already
deleted!`.

A plug is a str whose text is the name it was built with, and `maya.cmds`
reads that text, not its `str()`: a raw `cmds` call given an old plug reaches
whichever node has that name now, a new one after a file open or a
re-create. rig's own verbs check its node first: use them on held plugs.

```python
gone = Node.create("transform", name="gone")
live = Node.create("transform", name="live")
tx   = gone.tx
cmds.delete("gone")
print(str(gone), repr(gone))  # gone (deleted) Transform("gone", deleted)
print(str(tx), f"{tx!r}")     # gone.translateX (deleted) Plug("gone.translateX", deleted)
try:
    gone.get_name()
except RuntimeError as err:
    print(err)                                 # gone already deleted!
try:
    cmds.delete([gone, live])
except TypeError as err:
    print("is invalid" in str(err), cmds.objExists("live"))   # True True
```

`node.lock()` locks the node (`lockNode`) and `node.unlock()` unlocks it;
`node << lock` / `<< unlock` are the same calls, and each returns the node.
`node.is_locked()` reads it (a member of a locked container reads
locked). A node already in the asked state is left as it is, with no undo
step. A locked node still takes values and connections. rig refuses to
rename, delete or reparent it, or to add, replace or destroy its
attributes, before Maya's own error, with one message and nothing changed.
Lock the plugs first, then the node: Maya locks no plug of a locked node.

Locking a node does not lock its channels. Maya uses the word for two
things, and what `lock` is given says which:

| | Stops | Leaves |
|---|---|---|
| `node << lock`, `node.lock()` | renaming, deleting and reparenting the node; adding, replacing and destroying its attributes; locking and unlocking its plugs | every value and connection: its channels still move |
| `node.tx << lock`, `node.tx.lock()` | a value or a connection on that plug, even the one it holds | the node: it still renames, deletes and reparents |

To freeze a transform where it is, lock its plugs:
`ctl.set_xform_attrs_locked(True)` locks translate, rotate and scale, and
`List([ctl.tx, ctl.v]) << lock` any others. Unlocking the node leaves its
plugs as they are.

```python
from rig import InjectionError
from rig.spec import lock

ctl = Transform.define("ctl")
ctl.tx.lock()                              # the plugs first
print(ctl.lock() is ctl, ctl.is_locked())  # True True
print((ctl << lock) is ctl)                # True  -- locked already: nothing written
ctl.ty << 2                                     # a locked node takes values
for edit in (lambda: ctl.rename("hand"), lambda: ctl.tz.lock()):
    try:
        edit()
    except InjectionError as err:
        print(err)
# cannot rename 'ctl': it is locked; Node('ctl').unlock() unlocks it. Nothing was changed
# 'ctl.translateZ' is on the locked node 'ctl', whose plugs Maya never locks: Node('ctl').unlock() unlocks it. Nothing was changed
print(ctl.unlock().is_locked(), ctl.tx.is_locked(), ctl.ty >> None)   # False True 2.0
```

---

## 2. Plug — read, set, connect

`<<` is *inject*: the left side receives from the right. It sets a value,
connects a plug, or disconnects on `None`, and always returns the left
side so it chains. `>> None` reads.

```python
cmds.file(new=True, force=True)
a = Node.create("transform", name="a")
b = Node.create("transform", name="b")

a.tx << 5                                  # setAttr
print(a.tx >> None)                        # 5.0
b.tx << a.tx                               # connectAttr
print(cmds.listConnections("b.tx", source=True, plugs=True))   # ['a.translateX']
b.tx << None                               # disconnect
print(cmds.listConnections("b.tx", source=True))               # None
```

A value over keys, a driven key, a constraint, a pairBlend, an anim layer or
a mute keeps the driver and sets as Maya's `setAttr` does: the plug reads
the value until its next evaluation, then the driver's. With auto key on,
Maya adds a key at the current frame where the channel has keys of its own
(a keyed channel, a pairBlend's key over a constraint, a muted channel),
and none over a driven key, a constraint or an anim layer. `<<` logs the
kept driver at INFO: `set k.translateY: keeping incoming connection(s)
['k_translateY.output'] (Maya sets a value over them)`. A plain wire or an
expression, which `setAttr` refuses, is replaced, as a plug replaces it:
`<<` disconnects it (logged at INFO, `set w.translateX: breaking incoming
connection(s) ['k.translateY'] to assign value`), then sets, and the value
stays; the statement is one undo step (`rig.replace`): one undo brings the
input back. A plug or keys replace any driver and `None` removes it, so
`x << None << 5` removes the driver and holds 5. On a compound the rule
holds per child: `t << [1, 2, 3]` over a keyed `tx` and a wired `ty` keeps
the curve, replaces the wire and sets `tz`. A static matrix written to a
transform is the exception: it removes every input of the channels it
writes, keys and constraints included (section 8). From v2.0.0a6 to
v2.0.0a20 a value removed every driver first. A locked plug still raises
`InjectionError` (section 16).

```python
k = Node.create("transform", name="k")
p = Node.create("transform", name="p")
w = Node.create("transform", name="w")
cmds.setKeyframe("k.ty", time=0, value=1); cmds.setKeyframe("k.ty", time=10, value=11)
cmds.parentConstraint("k", "p")
w.tx << k.ty
cmds.currentTime(5)
k.ty << 5  # keeps the curve
p.tx << 2  # keeps the constraint
w.tx << 3  # replaces the wire
print(k.ty >> None, p.tx >> None, w.tx >> None)            # 5.0 2.0 3.0
cmds.currentTime(4); cmds.currentTime(5)                   # the next evaluation
print(round(k.ty >> None, 3), p.tx >> None, w.tx >> None)  # 6.0 0.0 3.0
print(repr(k.ty.get_inputs()), repr(w.tx.get_inputs()))    # List([Plug("k_translateY.output")]) List([])
k.ty << None << 5  # no driver: 5 holds
cmds.currentTime(0)
print(k.ty >> None, repr(k.ty.get_inputs()))  # 5.0 List([])
```

One driver per channel. A child of a compound connected whole (`c.t` into
`g.t`) has no input of its own; a value, a plug, keys or `None` on it first
split the compound's input into one per child (logged at INFO), then
replace the child's, so the other children keep following. A child that
has an input of its own under that wire (two drivers, as Maya's
`setKeyframe` leaves them: the viewport reads the child's, `getAttr` the
compound's) keeps it, and the INFO line names it. A value on such a child
whose own input is keys follows Maya: the set is accepted and nothing is
disconnected, so both drivers stay. A value on the compound itself
replaces the whole input and meets each child's own input as a value on
that child does (a wire goes, keys stay); a list with a `skip` or a `None`
splits it. A plug or `None` on the compound also removes the
inputs its children have of their own (logged at INFO), down through a
nested compound: `g.t << None` frees every channel. Each statement is one
undo step, whose undo brings back what was there. Under a whole wire that
cannot be split (a `unitConversion` between unit kinds, section 16),
`None` on a child with an input of its own removes that input only
(logged at INFO), and the wire is the channel's one driver.

```python
c = Node.create("transform", name="c")
g = Node.create("transform", name="g")
c.t  << [4, 5, 6]
g.t  << c.t  # connected whole
g.tx << 9    # split per child, then tx replaced
print(repr(g.t.get_inputs()), repr(g.ty.get_inputs()))  # List([]) List([Plug("c.translateY")])
print(g.t >> None)                                      # [9. 5. 6.]
g.t << None                                    # ty and tz freed too
print(repr(g.ty.get_inputs()), g.t >> None)  # List([]) [9. 5. 6.]
cmds.connectAttr("c.t", "g.t")
cmds.setKeyframe("g.tx", time=0, value=1)    # Maya keys tx next to the whole wire
g.ty << 2                                      # split: tx keeps its curve, tz follows c
print(repr(g.tx.get_inputs()), repr(g.tz.get_inputs()))   # List([Plug("g_translateX.output")]) List([Plug("c.translateZ")])
```

Short and long names both work, and `node.tx = 5` is sugar for `node.tx << 5`.

A name that is both a Maya attribute and a method follows one rule, on a node
and on a plug: **a bare name is the Maya attribute if one exists, otherwise
the method; with brackets it is the method.** After `ctl << Bool("lock")`,
`ctl.lock` is the plug (`ctl.lock << 1`, `ctl.lock >> None`, `ctl.lock = 1`)
and `ctl.lock()` still locks the node; a curve shape's `create` and an
animLayer's `lock` are plugs the same way, and a compound's child named
`get` is `plug.get` while `plug.get()` reads the compound. Without the
attribute, `ctl.lock` is the bound method. Assigning to a method name never
replaces the method: with the attribute it is `<<`, without one it raises
(to patch a method, patch the class). Every public method of every node and
plug class follows the rule, a node class you write included, and so do the
`str` methods of a bare `Attribute` (`node.find_attr(...)`, a `str`): a
compound child named `upper` is `attr.upper`, while `attr.upper()` is
`str.upper`. An alias counts as an attribute (`aliasAttr`, a blendShape
target): a target named `delete` is the plug `bs.delete` (`bs.delete <<
0.5`), and `bs.delete()` still deletes the node; an alias of a compound's
child does the same on the plug, an element's child too (`t.items[0].get`
with `get` aliasing `items[0].val`). `dir(plug)` lists the plug's methods,
never `str`'s (on a plug, `plug.upper` is a child or sibling lookup), and
`help()` takes the class's method (`help(type(node).serialize)`: on a
method plug, `help(node.serialize)` reads the plug as a `str` topic).

A node and a plug have no properties and no public Python state: every
public member of their classes is a method, so no other name hides a Maya
attribute. A class body (and a later `Cls.x = ...`) declares, under a public
name, only methods; a property, a nested class or lowercase data
(`side = None`) is refused when the class is made, naming the `_` spelling.
A method is a plain `def`: a decorated one (`@functools.lru_cache`,
`partialmethod`) is refused too, naming the fix (decorate a private helper
and call it from a plain method). A later `Cls.x = ...` takes a function, or
a `unittest.mock` mock (`mock.patch.object`); any other callable (a
`functools.partial`, a builtin) is refused, as in a class body.
A node class keeps its Python state under the `_` names its body declares
(`_side = None`, then `self._side = "L"`). An UPPER_CASE declaration
(`NATIVE_NODE_TYPE`, `CUSTOM_NODE_TYPE`, `FN_SET`, `DEFAULT`, your own
`SIZE = 2.0`) is class data: the class reads it (`Noted.SIZE`,
`type(node).SIZE`), a node never does (`node.DEFAULT` is its Maya attribute
`DEFAULT`). Any other `_` name is the Maya attribute of that name
(`node.__parked__ = 4.0`), else it raises, and any other public name is
`Attribute not found`: never a new Python attribute. A `List` and a plug
follow the same rule (`plug.__child__ = 5` sets the child `__child__`).

```python
a.translateY = 2
print(str(a.ty), a.ty >> None, str(a.translate))   # a.translateY 2.0 a.translate
try:
    a.translateXX = 1                              # a typo
except AttributeError as err:
    print(str(err).split(" (")[0])                 # Attribute not found: a.translateXX
try:
    a._note = "by hand"                            # a '_' name its class does not declare
except AttributeError as err:
    print(str(err).split(":")[0])                  # Transform._note
class Noted(Transform):
    _note = None  # Python state: a declared '_' name
    SIZE  = 2.0   # class data: Noted.SIZE, type(node).SIZE
noted       = Noted.create(name="noted")
noted._note = "by hand"
print(noted._note, Noted.SIZE, cmds.attributeQuery("_note", node="noted", exists=True))   # by hand 2.0 False
from rig.spec import Bool
a << Bool("lock")                                  # a Maya attr named like a method
a.lock = True                                      # bare: the plug (a.lock << True)
print(repr(a.lock), a.lock >> None)  # Plug("a.lock") True
print(a.lock() is a, a.is_locked())  # True True
a.unlock()                           # brackets: the method, which locked the node
try:
    a.get_parent = None                            # no Maya attr get_parent: a method stays
except AttributeError as err:
    print(str(err).split(":")[0])                  # Transform.get_parent is a method and a has no Maya attr 'get_parent'
```

An enum plug takes a field name as well as its int, through `<<`, `=`,
`Attribute.set`, a `List` and the `rn` factories: the exact name first,
then the one field that matches with case, spaces, `_` and a `-` between
letters ignored (`"YXZ"`, `"greater_than"` for `"Greater Than"`). Any other
string is a `TypeError` that lists the fields, raised before anything is set.

```python
a.ro << "zxy"
a.ro = "YXZ"                                       # no exact field: case is ignored
print(a.ro >> None)                                # 4
try:
    a.ro << "abc"
except TypeError as err:
    print(str(err).split(";")[0])                  # a.rotateOrder: 'abc' is not one of its enum fields
a.ro << 0
```

`>> None` is numpy-aware: scalars stay Python numbers, compounds come back
as arrays, matrices as `(4, 4)`, strings as `str`. `plug.get()` is the same
read as a method.

```python
from rig.spec import String

a.t << [1, 2, 3]
a   << String("label") << "hero"
print(a.t >> None, type(a.t >> None).__name__)  # [1. 2. 3.] ndarray
print((a.matrix >> None).shape)                 # (4, 4)
print(a.label >> None, a.tx.get())              # hero 1.0
```

A read gives Maya's evaluated value. rig's own queries (an attribute's
type, a plug's lookup) may make Maya evaluate dirty upstream nodes; how
often is not part of rig's behaviour, so an expression or scripted node
whose compute prints, counts or sets attributes can run a different
number of times than in 2.0.0a4. Values, connections and saved files are
the same.

Chaining: an attribute spec returns the new plug, so the value and the
modifier go next.

```python
from rig.spec import Float, lock

a << Float("weight", min=0, max=1) << 0.5 << lock
print(a.weight >> None, cmds.getAttr("a.weight", lock=True))   # 0.5 True
```

A plug looks up a child attribute first, then falls back to a *sibling* on
the same node, so a result plug still reaches its node's other attributes.

```python
total = a.tx + b.tx                          # a result plug on a sum node
print(str(total), str(total.input))  # add1.output add1.input
print(repr(a.matrix.ro))             # Plug("a.rotateOrder")  -- sibling of a typed-atomic plug
total.get_node().input[1] << 10              # get_node() is the owning node
print(total >> None)                         # 11.0
```

Plug introspection you will reach for:

```python
print(a.tx.get_alias(), a.tx.get_data_type(), a.t.get_child_count())  # translateX doubleLinear 3
print(a.wm.is_multi(), a.wm.get_data_type())                          # True matrix
print(str(a.tx), a.tx.get_full_name(), repr(a.tx.get_node()))         # a.translateX a.translateX Transform("a")
```

A plug has no properties: every member is a method, under the rule above
(bare, a name is the plug's compound child of that name if it has one, else
the method; with brackets, the method). A predicate named without brackets
has no truth value: `if a.tx.is_locked:` raises `TypeError` (`is_locked is a
method: call it (is_locked())`), where it would always pass, and so does a
comparison (`a.tx.is_locked == False`). Up to v2.0.0a5 the rows without
brackets were properties, and up to v2.0.0a9 the rows with brackets were
methods of that name:

| Was | Now |
|---|---|
| `plug.plug` | `plug.get_mplug()` |
| `plug.full_name` | `str(plug)` or `plug.get_full_name()` |
| `plug.node` / `plug.name` | `plug.get_node()` / `plug.get_name()` |
| `plug.alias`, `plug.alias = x` | `plug.get_alias()`, `plug.set_alias(x)` (None removes it) |
| `plug.attribute_type` / `plug.data_type` / `plug.enums` | `plug.get_attribute_type()` / `plug.get_data_type()` / `plug.get_enums()` |
| `plug.default_value`, `= v` | `plug.get_default_value()`, `plug.set_default_value(v)` |
| `plug.fn_set` / `plug.mobject` | `plug.get_fn_set()` / `plug.get_mobject()` |
| `plug.num_children` / `plug.num_elements` | `plug.get_child_count()` / `plug.get_element_count()` |
| `plug.is_locked`, `plug.is_locked = b` | `plug.is_locked()`, `plug.lock()` / `plug.unlock()` |
| `plug.is_keyable`, `= b` / `plug.is_channel_box`, `= b` | `plug.is_keyable()`, `plug.set_keyable(b)` / `plug.is_channel_box()`, `plug.set_channel_box(b)` |
| `plug.is_dynamic` / `is_connected` / `is_free_to_change` / `is_typed` / `is_multi` | the same names, called: `plug.is_multi()` |
| `multi.next_index` | `multi.get_next_available_index()` |
| `plug.get_num_children()` | `plug.get_child_count()` |
| `plug.get_num_elements()` | `plug.get_element_count()` |
| `plug.logical_index()` | `plug.get_logical_index()` |
| `plug.element_by_logical_index(i)` | `plug.get_element(i)` |
| `plug.element_by_physical_index(i)` | `plug.get_element(i, physical=True)` |
| `plug.delete_logical_index(i)` | `plug.delete_element(i)` |

An old spelling raises `AttributeError` naming the new one (`'a.translateX'
has no child or sibling attribute 'node'; plug.node is now
plug.get_node()`), unless the plug has a child or a sibling of that name:
then it is that plug, as the rule says (`renderLayer.adjustments[0].plug`,
a compound child named `alias`).

```python
try:
    a.tx.node
except AttributeError as err:
    print(str(err).split("; ")[1])                   # plug.node is now plug.get_node()
try:
    if a.tx.is_locked:                               # no brackets
        pass
except TypeError as err:
    print(err)                                       # is_locked is a method: call it (is_locked())
```

A node has no properties either (the same rule: bare, a name is the node's
Maya attribute of that name if it has one, else the method). `str(node)` is
its name, with no check. A bare predicate has no truth value (`if
ctl.is_locked:` and `ctl.is_valid == True` raise `TypeError`), and
`node.namespace = "ns"` is the `=
of a Maya attr `namespace` like any other name. Up to v2.0.0a5 the rows
without brackets were properties, and up to v2.0.0a9 the rows with brackets
were methods of that name:

| Was | Now |
|---|---|
| `node.name` | `str(node)` or `node.get_name()` |
| `node.long_name` / `short_name` / `clean_name` | `node.get_long_name()` / `get_short_name()` / `get_short_name(namespace=False)` |
| `node.uuid` / `node.node_type` | `node.get_uuid()` / `node.get_node_type()` |
| `node.namespace`, `node.namespace = ns` | `node.get_namespace()`, `node.set_namespace(ns)` |
| `node.mobject` / `fn_set` / `mdagpath` | `node.get_mobject()` / `get_fn_set()` / `get_mdagpath()` |
| `node.is_valid` / `is_shape` / `is_default` | the same names, called: `node.is_valid()` (and the new `node.is_locked()`) |
| `geo.local_shape_attr` / `world_shape_attr` / `injection_node` / `component_tags` | `geo.get_output_attr()` / `get_output_attr(world_space=True)` / `get_injection_node()` / `get_tag_names()` |
| `mesh.num_vertices` / `num_polygons` / `num_weight_points` / `uv_sets` / `current_uv_set` / `paintable_maps` | `mesh.get_vertex_count()` / `get_face_count()` / `get_weight_point_count()` / `get_uv_sets()` / `get_current_uv_set()` / `get_map_names()` |
| `curve.num_cvs` / `num_weight_points` | `curve.get_cv_count()` / `get_weight_point_count()` |
| `material.engine`, `blendShape.num_targets`, `animCurve.num_keys` | `material.get_engine()`, `get_target_count()`, `get_key_count()` |
| `ref.file_path` / `ref.file_path_with_copy_number` | `ref.get_file_path()` / `ref.get_file_path(copy_number=True)` |
| `node.ensure_valid()` | `node.is_valid(failfast=True)`, a statement: `node.is_valid()` answers False where this raised |
| `node.get_clean_name()` | `node.get_short_name(namespace=False)` |
| `dg_node.get_clean_name(name)` | `dg_node.get_short_name(name, namespace=False)` |
| `DisplayLayer.for_node(node)`, `for_node(name)` | `DisplayLayer.of(node)`, a list: `[layer]` or `[]`, never None; a node, not a name: `DisplayLayer.of(Node(name))` |
| `animCurve.get_num_keys()` | `animCurve.get_key_count()` |
| `follicle.set_uv_values(uv)` | `follicle.set_uv(uv)` |
| `geo.get_local_shape_attr()` | `geo.get_output_attr()` |
| `geo.get_world_shape_attr()` | `geo.get_output_attr(world_space=True)` |
| `geo.add_component_tag(key)` | `geo.add_tag(key)` |
| `geo.remove_component_tag(tag)` | `geo.delete_tag(tag)` |
| `geo.rename_component_tag(tag, new_key)` | `geo.rename_tag(tag, new_key)` |
| `geo.set_component_tag_contents(tag, contents)` | `geo.set_tag_contents(tag, contents)` |
| `geo.select_component_tag_contents(key)` | `geo.select_tag_contents(key)` |
| `geo.get_component_tags()` | `geo.get_tag_names()` |
| `geo.has_component_tag(tag)` | `geo.has_tag(tag)` |
| `geo.get_component_tag_index(key)` | `geo.get_tag_index(key)` |
| `geo.get_component_tag_name(i)` | `geo.get_tag_name(i)` |
| `geo.component_tag_expression_subset_state(expr)` | `geo.get_tag_subset_state(expr)` |
| `geo.get_component_tag_history()` | `geo.get_tag_history()` |
| `geo.get_component_tag_category(tag)` | `geo.get_tag_category(tag)` |
| `geo.set_component_tag_category(tag, category)` | `geo.set_tag_category(tag, category)` |
| `geo.get_component_tag_contents(tag)` | `geo.get_tag_contents(tag)` |
| `geo.get_component_tag_indices(tag)` | `geo.get_tag_component_indices(tag)` |
| `geo.is_component_tag_empty(tag)` | `geo.is_tag_empty(tag)` |
| `geo.get_component_tag_data(tag)` | `geo.get_tag_data(tag)` |
| `geo.serialize_component_tags()` | `geo.serialize_tags()` |
| `geo.get_num_weight_points()` | `geo.get_weight_point_count()` |
| `mesh.transfer_component_tags(tags, other)` | `mesh.transfer_tags(tags, other)` |
| `mesh.get_num_vertices()` | `mesh.get_vertex_count()` |
| `mesh.get_num_polygons()` | `mesh.get_face_count()` |
| `mesh.get_per_face_vertex_normals()` | `mesh.get_face_vertex_normals()` |
| `mesh.get_paintable_maps()` | `mesh.get_map_names()` |
| `mesh.paint_map(map_name)` | `mesh.enter_paint_tool(map_name)` |
| `mesh.sanitize_map_values(values)` | `mesh.set_map_values(map_attr, values)` fits them to the vertex count |
| `mesh.merge_maps(...)` | gone: a stub, never implemented |
| `mesh.merge_maps_list(...)` | gone: a stub, never implemented |
| `curve.get_num_cvs()` | `curve.get_cv_count()` |
| `joint.convert_orients_to_rotation()` | `joint.orients_to_rotations()` |
| `joint.convert_rotation_to_orients()` | `joint.rotations_to_orients()` |
| `joint.hierarchy_to_rotations()` | `joint.orients_to_rotations(hierarchy=True)` |
| `joint.hierarchy_to_orients()` | `joint.rotations_to_orients(hierarchy=True)` |
| `joint.orient_joint(aim_axis, up_axis, root_joint)` | `joint.orient(aim_axis, up_axis, root_joint=root_joint)` |
| `joint.orient_chain(aim_axis, up_axis)` | `joint.orient(aim_axis, up_axis, hierarchy=True)` |
| `blendShape.target_data_attrs(index)` | `blendShape.get_target_data_attrs(index)` |
| `blendShape.get_num_targets()` | `blendShape.get_target_count()` |
| `blendShape.set_targets_data(morphs)` | `blendShape.set_target_data(morphs)`, as it takes one `MorphData` |
| `SkinCluster.copy_skincluster(source_meshes, target_vertices)` | `SkinCluster.transfer_from_meshes(source_meshes, target_vertices)` |
| `skin.connect_bind_pre_matrices(search_func)` | `skin.connect_bind_pre_matrix(drivers)`, a mapping `{influence: driver}`: `{j: "drv_" + j.get_short_name() for j in skin.get_influence_objects()}` |
| `transform.set_xfrom_attrs_locked(locked)` | `transform.set_xform_attrs_locked(locked)` |

An old spelling raises naming the new one, unless the node has a Maya attr of
that name (an `aiAOV`'s `name`, a rigger's `uuid`): then it is that plug. The
hint comes on a node (`node.old()`); a method called through its class
(`Mesh.old(mesh)`) and the `dg_node` function above raise the plain
`AttributeError` of a name they lack.

```python
try:
    a.uuid
except AttributeError as err:
    print(str(err).split("; ")[1])                   # node.uuid is now node.get_uuid()
print(str(a), a.get_name(), a.is_valid())            # a a True
```

The objects that are neither nodes nor plugs follow the same split, by what
they are. One that points into the scene reads through methods: a
`Components` (section 10), a `ColorSet` ([nodetypes CHEATSHEET](nodetypes/CHEATSHEET.md)),
`rig.container` (`get_stack()`, `is_active()`) and the membership tokens
(`-layer`, `Blinn()`: a token's name is `str(token)`). A value you hold
keeps its data as attributes, which never call Maya and read the same until
you change the object: keys (`keys.values`, read-only arrays), a `Tag`
(`Tag("cap").name`), an astype `Conversion` (`report.parked`), a spec
(`Float("w").kargs`; the shared `lock` / `unlock` / `hide` / `unhide` keep a
read-only one), an error (`err.door`, read once with the message). The
process-wide options are read on `ContainerOptions`, which is read-only, and
set with `set_options` (section 12). Up to v2.0.0a5, and for the last two
rows up to v2.0.0a9:

| Was | Now |
|---|---|
| `faces.indices` / `count` / `names` / `kind` / `shape` | `faces.get_indices()` / `get_count()` / `get_names()` / `get_kind()` / `get_shape()` |
| `faces.geometry` | `faces.get_shape().get_node_type()` |
| `cset.name` / `mesh` / `representation`, `cset.data`, `cset.data = c` | `cset.get_name()` / `get_mesh()` / `get_representation()`, `cset.get_data()`, `cset.set_data(c)` |
| `rig.container.stack`, `rig.container.containers` | `rig.container.get_stack()`: `(name, Container or None)` tuples |
| `(-layer).name`, `(-red).name` | `str(-layer)`, `str(-red)` |
| `ContainerOptions.flag = x` | `rig.set_options(flag=x)` |
| `err.uuid`, `err.node_class` (`NodeNotFoundError`) | `err.by_uuid`; the class is private |
| `sg.assign(members)` | `members << sg` (or `<< red`, the material): `assign` raises, naming it |
| `cset.as_current_color_set()` | `cset.as_current()` |
| `keys.num_keys` | `keys.key_count` |

An old spelling raises naming the new one here too (`faces.count`: `'Components'
object has no attribute 'count'; c.count is now c.get_count()`). The one
class nested in a handle is a set of constants, `ColorSet.Representation`
(`ColorSet.Representation.RGBA`).

A value refuses a typo, as cgmath's objects do: assigning a public attribute
its class does not declare raises an `AttributeError` instead of making an
attribute nobody reads. This holds for a `Tag`, the membership tokens, rig's
errors, keys, the specs, `undo_chunk` and `NodeOp`; their real fields still
take a value (`Float("w").notes = "..."`), and an error keeps Python's own
(`args`, `add_note`, `raise ... from ...`). `TYPED_DATA_NAMES`
(`rig.nodetypes.transform`) is a read-only mapping.

```python
from rig import Tag

try:
    Tag("cap").nmae = "lip"
except AttributeError as err:
    print(err)        # 'Tag' has no attribute 'nmae'; public attributes must be declared
```

A plug is owned by the node you read it from: `plug.get_node()` is that very
node object, shared by the plug's children and elements. A node with two
instance paths names its plugs through the path you took, and a world space
array (`worldMatrix`, `worldInverseMatrix`, `worldMesh`, ...) read through a
path is that instance's element; `cmds` reads the same name. A plug built from a string has no owner to follow:
`Plug("|T2|S.v")` is named as Maya names it, through the first path.

```python
print(a.tx.get_node() is a, a.t[0].get_node() is a, (a.tx.get_node() >> None) is (a >> None))  # True True True
Node.create("transform", name="T1")
t2 = Node.create("transform", name="T2")
cmds.createNode("transform", name="S", parent="T1")
cmds.parent("T1|S", "T2", add=True, relative=True)     # S now has two paths
t2.tx << 7
s1, s2 = Node("|T1|S"), Node("|T2|S")
print(s1.v, s2.v, Plug("|T2|S.v"))                                       # T1|S.visibility T2|S.visibility T1|S.visibility
print(s2.worldMatrix, s2.worldMatrix[0])                                 # T2|S.worldMatrix T2|S.worldMatrix[0]
print(cmds.getAttr(s2.worldMatrix)[12], (s1.worldMatrix >> None)[3, 0])  # 7.0 0.0  -- T2's matrix, then T1's
```

---

## 3. Plug — compounds, multis, aliases

`plug << [a, b, c]` fans one slot per channel. Each slot speaks the whole
vocabulary: a number sets, a plug connects, `None` disconnects, a modifier
applies, `skip` leaves the channel alone.

```python
from rig.spec import lock, skip, unlock

src = Node.create("transform", name="src")
dst = Node.create("transform", name="dst")
src.t << [11, 22, 33]

dst.t << [src.tx, 0, src.tz]                 # connect, set, connect
print(dst.t >> None)                         # [11.  0. 33.]
dst.t << [None, 4.0, None]                   # disconnect x and z, set y
print(dst.t >> None)                         # [11.  4. 33.]
dst.t << [lock, skip, lock]
print([cmds.getAttr(f"dst.t{ax}", lock=True) for ax in "xyz"])   # [True, False, True]
dst.t << [unlock, skip, unlock]
dst.t << 7                                   # a scalar broadcasts across the compound
print(dst.t >> None)                         # [7. 7. 7.]
```

A compound indexes and slices like a sequence; the slice is a `List`.

```python
print(str(dst.t[0]), str(dst.t[-1]))  # dst.translateX dst.translateZ
print(repr(dst.t[::-1]))              # List([Plug("dst.translateZ"), Plug("dst.translateY"), Plug("dst.translateX")])
dst.t[:] << [1, 2, 3]
print(dst.t >> None)                         # [1. 2. 3.]
```

Shape mismatches are refused, numpy style: the source must match the
channel count or be a single value. A string in a numeric slot is refused
before the first channel is set, so the compound keeps all its values.

```python
try:
    dst.t << [1, 2]
except ValueError as err:
    print(str(err)[:56])                     # Cannot inject sequence of size 2 into 3-channel compound
try:
    dst.t << [5, "abc", 7]
except RuntimeError as err:                  # an InjectionError
    print(type(err).__name__, dst.t >> None) # InjectionError [1. 2. 3.]  -- nothing set
```

The right side has an order: a `set`, `frozenset` or `dict` is a
`TypeError` before anything is written, and a generator or an iterator is
read into a list first.

```python
try:
    dst.t << {1, 2, 3}
except TypeError as err:
    print(str(err).split(": ")[1].split(",")[0])  # a set is unordered
dst.t << (v * 2 for v in (1, 2, 3))
print(dst.t >> None)                              # [2. 4. 6.]
```

Multi attributes: a bare multi `<< scalar` appends at the next free index,
`<< sequence` writes index by index, `[:]` slices the populated elements,
and a bounded slice or `[i]` addresses indices that are created on write.
A world space array read through a node's path (`worldMatrix`, section 2)
is that instance's element, so `<<` writes there instead of appending.
Rewiring an element replaces its input, also on a multi that is not
keyable; a plug object held across a disconnect made outside rig can
dangle, so take it again ([GUIDE](GUIDE.md#real-behaviour-verified)).

```python
from rig.spec import Float, Vector

net = Node.create("network", name="net")
net   << Float("w", multi=True)
net.w << 1.0
net.w << 2.0                                 # appended at [1]
print(net.w.get_next_available_index(), repr(net.w[:]))   # 2 List([Plug("net.w[0]"), Plug("net.w[1]")])
net.w[:4] << [10, 20, 30, 40]                # indices 0..3, the missing two created on write
print(net.w[:] >> None)                      # [10. 20. 30. 40.]
net.w << [100, 200]                          # the bare multi with a sequence: index by index from 0
print(net.w[:] >> None)                                # [100. 200.  30.  40.]
print(str(net.w.append(50.0)), net.w[[1, 4]] >> None)  # net.w[4] [200.  50.]  -- fancy indexing on a multi

net         << Vector("offsets", multi=True)
net.offsets << [[1, 2, 3], [4, 5, 6]]
print(net.offsets[:] >> None)                # [[1. 2. 3.] [4. 5. 6.]]

feed = Node.create("transform", name="feed")
net        << Float("drv", multi=True, keyable=False)
net.drv[0] << feed.tx
net.drv[0] << feed.ty                        # a rewire: the input is replaced
print(net.drv[0].get_inputs())               # List([Plug("feed.translateY")])
```

A `Typed` attribute holds any data (`addAttr -attributeType typed`, the
kind a choice node's input is; not keyable unless `keyable=True`). It
takes a plug whole, whatever it held before (no shorthand node, no split
into channels), a number as a value, and refuses anything else with a
`TypeError` before any edit. `<< None` also drops the data the old input
left, unless it is a number; the root reads as one value per element
([`spec` section 4](spec/CHEATSHEET.md#4-typed--string-matrix-message-meshattr-nurbscurveattr-nurbssurfaceattr-typed)).

```python
from rig.spec import Typed

mix = net << Typed("mix", multi=True)
mix[0] << feed.wm  # a matrix
mix[1] << feed.t   # a double3, connected whole
mix[0] << feed.r   # rewired across kinds: no composeMatrix
mix    << 2.5      # the root appends; a number is a value
print(mix[0].get_inputs(), mix >> None)      # List([Plug("feed.rotate")]) [array([0., 0., 0.]), array([0., 0., 0.]), 2.5]
mix[1] << None                               # disconnects, and drops the double3 it held
print(mix[1].get_data_type())                # Tdata
```

A blendShape aliases every `weight[i]` to its target name, and the DSL
resolves the alias.

```python
base    = cmds.polyCube(name="base", constructionHistory=False)[0]
targets = [cmds.polyCube(name=f"t{i}", constructionHistory=False)[0] for i in range(4)]
bs      = Node(cmds.blendShape(*targets, base, name="bs1")[0])

bs.weight[:4] << [0.1, 0.2, 0.3, 0.4]
print(np.round(bs.weight[:] >> None, 2))    # [0.1 0.2 0.3 0.4]
print(str(bs.t2), round(bs.t2 >> None, 2))  # bs1.t2 0.3  -- alias of weight[2]
bs.t3 << 1.0
print(bs.weight[3] >> None)                  # 1.0
```

---

## 4. Plug — connections, hashing, equality

Connection queries are methods, never operators, and always answer with a
`List` (empty when nothing is wired). Direct connections only: a
compound whose children are driven reports nothing, so slice it.

```python
cmds.file(new=True, force=True)
drv, ctrl, spare = (Node.create("transform", name=n) for n in ("drv", "ctrl", "spare"))
ctrl.tx  << drv.tx
spare.tx << ctrl.tx
spare.ty << ctrl.tx

print(repr(ctrl.tx.get_inputs()))                                # List([Plug("drv.translateX")])
print(repr(ctrl.tx.get_outputs()))                               # List([Plug("spare.translateX"), Plug("spare.translateY")])
print(repr(ctrl.ty.get_inputs()))                                # List([])
print(len(ctrl.t.get_inputs()), len(ctrl.t[:].get_inputs()[0]))  # 0 1
```

`==` on a plug builds a comparison node and returns *its output plug*, not
a bool, unless both sides are the same Maya plug: then `==` is `True`, `!=`
is `False`, and nothing is built (constant folding: `force_nodes()` builds
the node, section 12). A plug is never a node: `plug == node` is `False`.
`equals` is the same identity test as a method. Identity is the Maya plug:
hashing is by the node (a serial number never reused for another node) plus
the attribute and its indices, so plugs still work as dict and set keys, and
a rename, an alias or a delete to the undo queue keeps the key. One plug read
through two instance paths of a node (`Node("|T1|S").v`, `Node("|T2|S").v`)
is one key, though each is named through its own path; the world space
elements of two instances (`worldMatrix[0]`, `[1]`) are two plugs. A typed
`Attribute` of the same plug is the same key. A plain string is never a
plug's key: `plug == "a.tx"` is a `TypeError` (section 7), so `"a.tx" in
[plug]` is one too, while a `List` reads a string as the plug it names
(section 6).

A dict or set confirms a hash match with `==`, which folds, so a lookup
through any object of the plug builds nothing, matrix plugs included. A
plain `list` or `tuple` scan runs `==` against every element it passes, and
each *other* plug builds an `equal` node: `x in [a, b, x]` builds two. `List`
containment compares Maya plugs and builds nothing.

That is the one truth value a DSL comparison has: the result of `==` / `!=`
between two plugs answers "the same Maya plug?" (`False` for `ctrl.tx ==
drv.tx`), which is what a plain list, a dict and a set ask. A comparison
with a value (`ctrl.tx == 5`) has none: `if ctrl.tx == 5:` raises a
`TypeError` that names `.get()`, `condition` and `.equals()` (section 9).
`plug == None` and `plug != None` raise at once and build nothing: a plug
is never `None`, test it with `is None`.

```python
test = ctrl.tx == 5
print(repr(test), cmds.nodeType(test.get_node()))                                                          # Plug("equal1.output") equal
print(ctrl.tx == Node("ctrl").tx, ctrl.tx != ctrl.translateX)                                              # True False  -- one Maya plug: a bool, no node
print(ctrl.tx.equals(ctrl.tx), ctrl.tx.equals(drv.tx))                                                     # True False
print(len({ctrl.tx, ctrl.tx}), {ctrl.tx: "x"}[Node("ctrl").tx])                                            # 1 x
print(ctrl.tx in List([drv.tx, ctrl.tx]), len(cmds.ls(type="equal")))                                      # True 1  -- containment builds nothing
print("ctrl.translateX" in List([ctrl.tx]), "ctrl.tx" in List([ctrl.tx]), "ctrl.nope" in List([ctrl.tx]))  # True True False  -- the plug a string names
key = hash(ctrl.tx)
cmds.rename("ctrl", "rig_ctrl")
print(hash(Node("rig_ctrl").tx) == key, ctrl.tx.equals(Plug("rig_ctrl.tx")))           # True True  -- a rename keeps the key
cmds.rename("rig_ctrl", "ctrl")
print(bool(ctrl.tx == drv.tx), bool(ctrl.tx != drv.tx), ctrl.tx in [drv.tx, ctrl.tx])  # False True True  -- two plugs: the same plug?
try:
    ctrl.tx == None
except TypeError as err:
    print(err)                                                   # ctrl.translateX == None: a plug is never None: test it with `is None`
```

A `Plug` is a `str` subclass, so `cmds` accepts it directly and `in` is
substring containment. Every public `str` method name is a legal Maya
attribute name, so those names resolve as attributes; cast when you want
the string method.

```python
print(cmds.getAttr(ctrl.tx), "translate" in ctrl.tx)  # 0.0 True
print(str(ctrl.tx).upper())                           # CTRL.TRANSLATEX
```

---

## 5. Plug — `>>` clones and publishes

`plug >> Node` clones the attribute's spec onto another node (no value, no
connection). `plug >> "name"` clones onto the *same* node under a new name
and copies the value; `plug >> "other.name"` onto another node. Every form
refuses a name the target already has. A plug is a `str` but never a name
here: `plug >> other_plug` is a `TypeError` that spells the `<<` to write,
since `>>` never connects, and a membership node on the right (a layer, a
material) is refused with the `in` question to write (section 32). What
travels and what does not is in [`spec/CHEATSHEET.md`](spec/CHEATSHEET.md),
section 12.

```python
from rig.spec import Color, Float

src = Node.create("transform", name="src")
dst = Node.create("transform", name="dst")
src << Float("blend", min=0, max=1) << 0.25
src << Color("tint") << [0.1, 0.2, 0.3]

print(repr(src.blend >> dst),       dst.blend >> None)           # Plug("dst.blend") 0.0
print(repr(src.blend >> "blend2"),  src.blend2 >> None)          # Plug("src.blend2") 0.25
print(repr(src.tint >> "dst.tint"), dst.tint.get_child_count())  # Plug("dst.tint") 3
try:
    src.blend >> "tint"
except TypeError as err:
    print(str(err)[:37])                                  # 'src' already has an attribute 'tint'
try:
    src.blend >> dst.blend
except TypeError as err:
    print(str(err).split(", or")[0])                      # '>>' does not connect plugs: write dst.blend << src.blend
```

`plug >> container` publishes onto the active container (or an explicit
`Container`): an input if the plug is writable, an output if it is not.
The published name is a native `bindAttr` alias, so the return value is
the real inner plug.

```python
from rig import container

with container("box") as ctn:
    knob = Node.create("transform", name="knob")
    knob << Float("blend") << 0.5
    mul = Node.create("multiplyDivide", name="mul")
    mul.input1X << knob.blend
    mul.input2X << 2
    print(repr(knob.blend >> container))  # Plug("knob.blend")
    print(repr(mul.outputX >> ctn))       # Plug("mul.outputX")

print(cmds.container("box", query=True, publishName=True))     # ['blend', 'outputX']
print(cmds.getAttr("box.blend"), cmds.getAttr("box.outputX"))  # 0.5 1.0
print(repr(ctn.blend))                                         # Plug("knob.blend")  -- Container resolves the alias
```

Publishing is a no-op that returns the source plug when the scope is
flattened (nested under the default `flatten_containers=True`), when
`create_containers=False`, or when `publish_attributes=False`.

---

## 6. List

A `List` is a `list` whose attribute access and operators broadcast
over its elements. It is `rig.List`, not `typing.List`. It holds numbers
and rig objects:

| an element | in the List |
|---|---|
| a number (`int`, `float`, `bool`, a numpy scalar), `None` | as it is |
| a value: a tuple, list or array of numbers (a vector, a matrix), an operand row (`(c0.tx, 1, 2)`), an OpenMaya value (`MVector`, `MPoint`, `MMatrix`, `MEulerRotation`, `MQuaternion`, `MColor`, their arrays) | as it is |
| a node, a plug, components, a `Tag` / `Layer` / material token, an attribute spec, `AnimCurve` keys | as it is |
| a `List` (`List(other)`, `extend(other)`) | its elements, as they are |
| a str | the `Plug` (`"c0.tx"`) or node it names; a component range (`"pCube1.vtx[0:5]"`) its elements; a name that names nothing raises, as `Node(name)` does, and so does a range |
| an OpenMaya `MPlug` / `MObject` / `MDagPath` | its `Plug` / node |
| any other object | the node of its `uuid` when one node of the scene has it, else what its `str` names: a `TransformData` is the node it was serialized from (renamed or not, whatever else is named like it), so a `HierarchyData` gives its nodes; in another scene its name decides |
| anything else | a `TypeError` naming its index, its type and its str; nothing is added |

A `List` is a `list`, so `list`'s own methods (`count`, `index`, `remove`,
`copy`, `sort`, ...) are the List's: a Maya attr of one of those names does
not broadcast bare (`[x.count for x in nodes]` reads it).

Build one by calling it: `List([a, b])`. `List[a, b]` is Python's
type-alias syntax (`list[int]`) and makes no List; rig refuses it where it
arrives (a function's argument, the right of `<<`) with that hint.

The rule is the same for `List(items)`, `append`, `extend`, `insert`, `+=`
and item / slice assignment. A sequence of nodes, names or other objects
is no element (nest a `List`: `List([List([a, b]), List([c])])`). The Lists
rig returns (a broadcast, an operator's results, a slice, `multi[:]`) keep
their values, and so does a copy (`copy.copy`, `copy.deepcopy`, `pickle`).

```python
cmds.file(new=True, force=True)
for name in ("c0", "c1", "c2"):
    Node.create("transform", name=name)

nodes = List(["c0", "c1", "c2"])
print(repr(nodes.tx))                           # List([Plug("c0.translateX"), Plug("c1.translateX"), Plug("c2.translateX")])
print(repr(List([Node("c0"), 3.14, None]).ty))  # List([Plug("c0.translateY"), 3.14, None])

hier = Node("c0").serialize_hierarchy()             # a HierarchyData of TransformData
print(repr(List(hier)), List(hier)[0].tx.get())  # List([Transform("c0")]) 0.0
print(repr(List([(1, 2, 3)])))                   # List([(1, 2, 3)])
try:
    nodes.append({"c1": 1})
except TypeError as err:
    print(type(err).__name__, len(nodes))           # TypeError 3
```

`<<` takes one value for every element, or one each, by the rule of rig's
functions: a scalar, a plug or a sequence of one goes to all of them, and a
sequence as long as the List pairs element by element. Any other length is
a `ValueError` raised before an element is written: a shorter right side
does not repeat its last value, and a longer one is not cut at the List's
end. A plain list that is one value of the elements' shape (a vector's
channels, a matrix) goes to each of them whole, even when it is as long as
the List (numpy's rule); a `List` is always one value each, and so is a
`range`, which counts elements (`curve.cv[:] << range(4)` gives CV i the
value i).

```python
nodes.t  << 0          # every translate to the origin
nodes.tx << [1, 2, 3]  # one each
nodes.ty << [10]       # one for all
print(nodes.t >> None)                       # [[ 1. 10.  0.] [ 2. 10.  0.] [ 3. 10.  0.]]
nodes.s << [1, 2, 1]                         # one scale for each node: 3 channels, not 3 rows
print(nodes.sy >> None)                      # [2. 2. 2.]
nodes.s << 1
try:
    nodes.ty << [10, 20]                     # 2 values for 3 nodes: nothing is set
except ValueError as err:
    print(err)                               # List << [10, 20]: the List has 3 elements and the right side 2 values; give 1 value for all of them, or 3, one each
nodes.tz = 5                                 # assignment sugar broadcasts too
print(nodes.tz >> None)                      # [5. 5. 5.]
```

A List of plugs has its own `set(...)`: Maya's `setAttr` on each element
(on any other List the name reads as before; an empty List sets nothing).
One value is paired as `<<` pairs it: one number for all
(`nodes.tx.set(0)`), one value of the elements' shape for each
(`nodes.t.set([0, 5, 0])`), or one per element (`nodes.tx.set([1, 2, 3])`).
A length that fits none of them raises the `ValueError` of `<<`, and an
enum field name is read for every element, before anything is written.
Several values, or a keyword, go to each element as they are
(`nodes.t.set(1, 2, 3)`). As a plug's `set` does, it keeps the keys or the
constraint that drive an element. An element Maya refuses (locked, wired,
an expression, a compound with such a child, a child under such a parent)
raises `RuntimeError` before the first write, naming it
(`List(...).set(...): element [1] l1.translateX is locked or connected and
cannot be modified; nothing was changed`), where `<<` replaces a wire. The
call is one undo step, `rig.set`, and returns None; with flags only
(`nodes.tx.set(lock=True)`) it checks nothing.
[`nodetypes` section 5](nodetypes/CHEATSHEET.md#5-attribute) runs it.

A `_` name (`nodes.__tag__`, `nodes.__tag__ = 5`) broadcasts like any
Maya attr when every element has it, and one only some elements have
raises, setting nothing. Reading one no element has is an
`AttributeError` (Python's own probes, `__deepcopy__`, expect that), and
so is assigning one, as on a node (a `List` subclass declares its private
state in its class body, as a node class does).

Slicing keeps the type; a list, tuple or array key picks slots (fancy
indexing); an `int` returns the element.

```python
print(repr(nodes[1:]))                        # List([Transform("c1"), Transform("c2")])
print(repr(nodes.tx[[0, 2]]))                 # List([Plug("c0.translateX"), Plug("c2.translateX")])
print(repr(nodes[-1]), repr(nodes["ty"][0]))  # Transform("c2") Plug("c0.translateY")
```

`>> None` (or `.get()`) stacks the values into one array when the shapes
agree and falls back to a plain list otherwise. Arithmetic and comparisons
map element by element. A comparison gives a List of comparisons, which has
no truth value, as a numpy array has none: `if nodes.tx > 0:` raises a
`TypeError`; write `all(nodes.tx.get() > 0)` (section 9).

```python
print(nodes.tx >> None, (nodes.t >> None).shape, (nodes.matrix >> None).shape)  # [1. 2. 3.] (3, 3) (3, 4, 4)
print(type(nodes >> None).__name__, type((nodes >> None)[0]).__name__)          # list Transform
print(repr(nodes.tx + nodes.ty))                                                # List([Plug("add1.output"), Plug("add2.output"), Plug("add3.output")])
print((nodes.tx * 2) >> None)                                                   # [2. 4. 6.]
print(Node("c1") in nodes, nodes.index(Node("c2")))                             # True 2
```

`in`, `index`, `count` and `remove` read a plain string as the node or the
Maya plug it names, so every spelling of it matches (`"c0.tx"`,
`"c0.translateX"`, `"|c0.tx"`, an alias), and a string that names nothing
is simply not in the list. Nothing is built.

```python
print("c1" in nodes, "|c1" in nodes, "c9" in nodes)           # True True False
print(nodes.tx.index("c2.translateX"), "|c0.tx" in nodes.tx)  # 2 True
```

Connection queries are N-aligned: one `List` per element, so a slot is
never a `None` that `<<` would read as "disconnect".

```python
Node("c1").tx << Node("c0").tx
print(repr(nodes.tx.get_inputs()))  # List([List([]), List([Plug("c0.translateX")]), List([])])
print(nodes.tx.get_inputs().get())  # [[], array([1.]), []]  -- a query result reads as values
```

`lock()` / `unlock()` are the List's own, as `get()` is, and `set()` on a
List of plugs (other methods do not broadcast; `<< lock` routes to them; a method of each element, `List(shapes).save(path)`,
raises `TypeError` naming the loop, `[x.save(...) for x in items]`): every element, nodes and plugs, checked first, so a
refused one changes nothing. `lock()` locks the plugs, then the nodes in
one `lockNode`; `unlock()` the nodes, then the plugs. It is one undo step,
`rig.lock` / `rig.unlock`, and returns the List. `is_locked()` is a
method of a node and of a plug, which does not broadcast: `[x.is_locked()
for x in items]` (a bare `nodes.is_locked` has no truth value).

```python
from rig.spec import unlock

both = List([Node("c0"), Node("c0").tx, Node("c1")])
print(both.lock() is both,            cmds.undoInfo(query=True, undoName=True))  # True rig.lock
print([x.is_locked() for x in nodes], Node("c0").tx.is_locked())                 # [True, True, False] True
print((both << unlock) is both,       [x.is_locked() for x in nodes])            # True [False, False, False]
try:
    List([Node("c2"), 3]).lock()
except TypeError as err:
    print(err)                                                         # element [1] (3) is not a node or a plug: it has no lock
```

A List holds what is in the scene (the List rule). Once one of its
elements is deleted (to the undo queue) or freed (a new scene, a file open,
a reference unload, a flushed undo queue) -- a node, a plug or a `Components`
selection on one, a membership token of one, an element of a nested List --
every rig operation on the List raises one `RuntimeError` naming the first
such element: attribute broadcasts, `<<`, `>>`, `get()`, `lock()` /
`unlock()`, membership, `in` / `index` / `count` / `remove`, the operators,
`if lst:`, a copy (`List(lst)`, `lst[:]`, `copy.copy`), `np.array(lst)`, and
rig's functions and wrappers given it, positionally or as a keyword. Build a
new List from the scene to go on. Nothing is skipped, and nothing warns.

Python's own `len()`, integer indexing and iteration (`for`, `list(lst)`,
unpacking) still answer, as does `print`: Maya reads its arguments through
them, so `maya.cmds` given the List raises Maya's own error (the element's
str is its marked name) instead of crashing, as a positional argument or as
a flag value (`cmds.container("asset1", edit=True, addNode=ctls)`: "Cannot
find node 'c3 (deleted)'").

The check is state-based: an undo that brings the node back makes the same
List usable again, a redo makes it raise again, and once the undo queue is
flushed (or the scene replaced) the message says "deleted and freed". A List
cannot be built from a deleted element either (`List([gone])`, `append`,
`extend`, `insert`, `+=`, item assignment: "a List holds what is in the
scene"). A List of values (numbers, vectors, None) is never invalid.

```python
Node.create("transform", name="c3")
ctls = List(["c0", "c3", "c2"])
ctls.tx << [4, 5, 6]
cmds.delete("c3")
print(repr(ctls))               # List([Transform("c0"), Transform("c3", deleted), Transform("c2")])
print(len(ctls), str(ctls[1]))  # 3 c3 (deleted)
try:
    ctls.tx << 1
except RuntimeError as err:
    print(err)                            # List element [1] Transform("c3", deleted) was deleted: this List can no longer be used; build a new List
try:
    cmds.select(ctls)                     # Maya's own error, no crash
except TypeError as err:
    print(type(err).__name__)             # TypeError
cmds.undo()           # c3 is back: the same List works again
print(ctls.tx.get())  # [4. 5. 6.]
cmds.delete("c3")
ctls = List(cmds.ls("c0", "c2"))          # build a new List from the scene
print(ctls.tx.get())                      # [4. 6.]
```

---

## 7. Arithmetic

Every operator builds a node and returns its output plug. Numbers on
either side are fine (the reflected forms work), and the result reads back
through `>> None`.

```python
cmds.file(new=True, force=True)
a = Node.create("transform", name="a")
b = Node.create("transform", name="b")
a.tx << 6
b.tx << 4

print(repr(a.tx + b.tx),     (a.tx + b.tx) >> None)              # Plug("add1.output") 10.0
print((a.tx - b.tx) >> None, (10 - a.tx) >> None)                # 2.0 4.0
print((a.tx * b.tx) >> None, (a.tx / b.tx) >> None)              # 24.0 1.5
print((a.tx ** 2) >> None,   (2 ** b.tx) >> None)                # 36.0 16.0
print((a.tx // 4) >> None,   (a.tx % 4) >> None)                 # 1.0 2.0
print((-a.tx) >> None,       cmds.nodeType((-a.tx).get_node()))  # -6.0 negate
```

Repeated expressions dedupe: the same operands give the same node, not a
second one (section 13).

```python
first  = a.tx + b.tx
second = a.tx + b.tx
print(first.equals(second))                  # True
```

Compounds go through the same operators, channel by channel. A literal
vector is an operand too.

```python
a.t << [1, 2, 3]
b.t << [10, 20, 30]
print(repr(a.t + b.t), (a.t + b.t) >> None)     # Plug("add2.output3D") [11. 22. 33.]
print((a.t * 2) >> None, (a.t + b.tx) >> None)  # [2. 4. 6.] [11. 12. 13.]  -- a scalar broadcasts
print(([100, 100, 100] - a.t) >> None)          # [99. 98. 97.]
```

A plain string (or `bytes`) is not an operand, though a `Plug` is a `str`:
an operator or a math function given one (alone, or inside a list) raises
`TypeError` before it builds anything. Wrap a plug name with `Plug(...)`;
for text, use `str(plug)` or an f-string. Config strings (`side=`, `axis=`,
`name=`, ...) are not operands.

```python
nodes = len(cmds.ls())
for build in (lambda: a.tx == "b.ty", lambda: a.t + [1, "b.ty", 2], lambda: "%s" % a.tx):
    try:
        build()
    except TypeError as err:
        print(str(err).split(": ")[0])
# a.translateX == 'b.ty'
# a.translate + [1, 'b.ty', 2]
# '%s' % a.translateX
print(len(cmds.ls()) == nodes)                                       # True  -- nothing was built
print(cmds.nodeType((a.tx + Plug("b.tx")).get_node()), f"{a.tx}.x")  # sum a.translateX.x  -- the add1 above, deduped
```

| Operator | Scalar node (2024+ / legacy) | Compound |
|---|---|---|
| `+` | `sum` / `plusMinusAverage` | `plusMinusAverage.output3D` |
| `-` | `subtract` / `plusMinusAverage` | `plusMinusAverage.output3D` |
| `*` `/` `**` | `multiply` (`lerp` with a literal) `divide` `power` / `multiplyDivide` | `multiplyDivide.output` |
| `//` | a `floordiv` network: divide, subtract, cast to `long` | the same network, compound-wise |
| `%` | `modulo` / a divide-floor-multiply network | one `modulo` per channel / the network compound-wise |
| `-x` | `negate` / `multiplyDivide` by `-1` | `multiplyDivide` by `-1` |

`//` and `%` (and the legacy paths) are multi-node expressions, so they
are wrapped in their own container (`floordiv1`, `modulo1`) with published
`input1` / `input2` / `output`.

The sign of a `%` result on a plug follows the node that computes it. On
2024+ it is Maya's `modulo` node, a truncating remainder with the sign of
the left operand: `x % 4` is `-1` at `x = -5`. The legacy network floors,
as Python does, and gives `3`. For a remainder that is never negative on
either path, write `(x % n + n) % n`.

---

## 8. Matrices and quaternions

`*` on matrix plugs chains a `multMatrix`; a vector against a matrix is a
point transform. `-` between matrices multiplies by the inverse. Matrix
times scalar is undefined; `**` is the fractional transform toward
identity.

```python
a.t << [10, 0, 0]
b.t << [0, 5, 0]
print(repr(a.wm * b.wim))                                  # Plug("multMatrix1.matrixSum")
print(np.round((a.wm * b.wim) >> None, 3)[3])              # [10. -5.  0.  1.]  -- a in b's space
print(repr([1, 0, 0] * a.wm), ([1, 0, 0] * a.wm) >> None)  # Plug("multiplyPointByMatrix1.output") [11.  0.  0.]
print(np.round((a.wm - b.wm) >> None, 3)[3])               # [10. -5.  0.  1.]  -- a.wm * inverse(b.wm)
print(np.round((a.wm ** 0.5) >> None, 3)[3])               # [5. 0. 0. 1.]  -- halfway to identity
try:
    a.wm * 0.5
except TypeError as err:
    print(str(err)[:30])                     # matrix * scalar is undefined;
```

A 4-channel compound is a quaternion: `*` is `quatProd`, `+` / `-` are
`quatAdd` / `quatSub`, `**` is the fractional rotation.

```python
from rig.spec import Quat

a << Quat("qa") << [0, 0, 0, 1]
b << Quat("qb") << [0, 0.7071, 0, 0.7071]
print(repr(a.qa * b.qb), repr(a.qa + b.qb))  # Plug("quatProd1.outputQuat") Plug("quatAdd1.outputQuat")
print(np.round((a.qa * b.qb) >> None, 4))    # [0.     0.7071 0.     0.7071]
```

Type-aware shorthand: connecting a matrix into a transform channel inserts
a `decomposeMatrix`; a bare `node << matrix_plug` wires translate, rotate,
scale and shear at once. A static numpy matrix decomposes in Python and
sets the channels. A static matrix (a 4x4 or 3x3 numpy array or nested
list) written to a transform (`d << m`, `d.matrix << m`,
`d.worldMatrix << m`, `d.t` / `d.r` / `d.s << m`) or to a quaternion
attribute removes every input of the channels it writes first, keys and
constraints included, and logs nothing, where a plain value keeps a driver
Maya sets a value over (section 2).

```python
c = Node.create("transform", name="c")
c.t << a.wm                                  # decomposeMatrix.outputTranslate -> c.t
print(cmds.listConnections("c.t", source=True, plugs=True))   # ['decomposeMatrix1.outputTranslate']
c.r << a.wm                                  # same decomposeMatrix, reused
print(len(cmds.ls(type="decomposeMatrix")))  # 1

d = Node.create("transform", name="d")
d << a.matrix                                # t / r / s / shear all driven
print(set(cmds.listConnections("d", source=True, type="decomposeMatrix")))   # {'decomposeMatrix2'}  -- a.matrix, not a.wm: a second node

m        = np.eye(4)
m[3, :3] = [1, 2, 3]
d << m                                       # static: decomposed here, channels set, drivers removed
print(d.t >> None, cmds.listConnections("d.t", source=True))   # [1. 2. 3.] None
d.s << np.diag([2.0, 3.0, 4.0, 1.0])         # a single channel takes just its component
print(d.s >> None, d.t >> None)              # [2. 3. 4.] [1. 2. 3.]
```

---

## 9. Logic, comparisons, `condition`, `constant`

`& | ^` build AND / OR / XOR networks and `~` is logical NOT; every
comparison builds a comparison node (`==` / `!=` of one Maya plug fold,
section 4). On a compound they fan out per channel inside a published
container and return its assembled output.

A list of plugs is a vector, as a compound plug is: `s * [a.tx, a.ty, a.tz]`
is three products, for every operator and every function that fans out per
channel. A list into a scalar attribute raises, as a list of numbers does
(`a.tx << [b.tx, b.ty]`).

```python
cmds.file(new=True, force=True)
a = Node.create("transform", name="a")
b = Node.create("transform", name="b")
a.tx << 6
b.tx << 4

print(repr(a.tx > b.tx), (a.tx > b.tx) >> None)  # Plug("greater1.output") True
print(repr(a.tx == 6),   repr(a.tx >= 6))        # Plug("equal1.output") Plug("greater_or_equal1.outColorR")
print(repr(a.tx & b.tx), (a.tx & 0) >> None)     # Plug("logical_and1.output") False
print(repr(a.tx | b.tx), repr(a.tx ^ b.tx))      # Plug("logical_or1.output") Plug("equal2.output")  -- xor is a network in a logical_xor1 container
print((~a.tx) >> None,   (~(a.tx * 0)) >> None)  # False True

a.t << [0, 1, 0]
zero = a.t == 0                                  # three equal nodes in a condition1 container
print(repr(zero), zero >> None)             # Plug("output_plug1.value") [1. 0. 1.]
print(repr(zero.input1))                    # Plug("condition1_attributes.input1")  -- the published interface
print((b.tx * [a.tx, a.ty, a.tz]) >> None)  # [0. 4. 0.] -- a list of plugs is a vector
```

An ordering result (`<`, `<=`, `>`, `>=`) has no truth value, as a numpy
array has none: its value is only known when Maya evaluates it. `if a.tx >
b.tx:`, `sorted(plugs)`, `min` / `max` and a chained `0 < a.tx < 1` raise a
`TypeError`. Read the value with `>> None`, pick with `condition`, or order
plugs by name with `key=str`. The same holds for every DSL result but one
(the end of this section).

```python
try:
    sorted([b.tx, a.tx])
except TypeError as err:
    print(type(err).__name__, "ordering" in str(err))   # TypeError True
print(sorted([b.tx, a.tx], key=str))                   # [Plug("a.translateX"), Plug("b.translateX")]
```

`condition(test, if_true, if_false)` is the value picker (a `condition`
node); a numeric test short-circuits in Python, so its branches may be any
value but a set or a dict, while a plug test makes them operands (no plain
strings, section 7).
`constant(values)` holds a literal in a `network` node (a `holdMatrix` for
matrix shapes) and dedupes.

```python
from rig import condition, constant

a.tx << 6                                        # the a.t write above zeroed it
pick = condition(a.tx > b.tx, a.tx, b.tx)
print(repr(pick), pick >> None)                              # Plug("condition2.outColorR") 6.0
print(repr(condition(a.tx > b.tx, a.t, [0, 0, 0])))          # Plug("condition3.outColor")
print(condition(1, "yes", "no"), condition(0, "yes", "no"))  # yes no

k = constant(5.0)
print(repr(k), k >> None, constant(5.0).equals(k))             # Plug("constant1.value") 5.0 True
print(repr(constant([1, 2, 3])), constant([1, 2, 3]) >> None)  # Plug("constant2.value") [1. 2. 3.]
print(repr(constant(np.eye(4))))                               # Plug("constant3.outMatrix")
```

**Python's `if` and DSL comparisons.** Python asks a truth value once, now,
and runs one branch; a DSL comparison is only known when Maya evaluates it,
every frame. So only the result of `==` / `!=` between two plugs has a truth
value: whether they are the same Maya plug (section 4). Everything else
raises a `TypeError` in `if`, `while`, `and`, `or`, `not`, `assert`, `any()`
and `all()`, naming the way to an answer:

- an ordering (above);
- a comparison with a value (`a.tx == 6`, `a.tx != 0`): read the values
  first (`a.tx.get() == 6`), pick with `condition`, or compare plugs by
  identity with `.equals()`. On a Maya attr named like a method (`ctl` with
  a Maya attr `is_locked`), the message names the method too:
  `ctl.is_locked == True` is a plug, `ctl.is_locked()` is the method;
- a plug on its own, a typed `Attribute` (a `find_attr` result) and any other
  DSL result (`a.tx & b.tx`, `condition(...)`): "a plug has no truth value".
  Read it with `.get()`; test a missing plug with `is None`
  (`node.find_attr("speed", quiet=True) is None`, not `if
  node.find_attr(...)`, and `getattr(node, "speed", None) is None`, not `...
  or 0`);
- a List of comparisons (`ctls.tx > 0`, `List(a) == List(b)`), as a numpy
  array: use `all()` / `any()` on the values (`all(ctls.tx.get() > 0)`). Its
  `&`, `|`, `^`, `~`, slices and copies are Lists of comparisons too;
  arithmetic, `List(...)`, `len()`, indexing and iteration are as on any
  List.

The node a refused comparison built stays in the scene, as any comparison's
does: undo removes it.

rig never rewrites your code, so nothing can turn a Python `if` into a
network: Python runs one branch, once, while a rig needs both branches alive
in Maya, picked every frame. That is a `condition` node, one line: `b.ty <<
condition(a.tx > 0, 1, 2)`. The Script Editor, line by line, and a sourced
script behave the same.

```python
from rig import List

ctl = Node.create("transform", name="ctl")
cmds.addAttr("ctl", longName="is_locked", attributeType="bool")
ctls = List([a, b])
said = []
for test in (lambda: a.tx != 0, lambda: ctl.is_locked == True, lambda: ctl.is_locked, lambda: ctls.tx > 0):
    try:
        if test():
            said.append("then")
    except TypeError as err:
        said.append(str(err).split(":")[0])
print(said[0])                                                   # the truth value of 'not_equal3.outColorR', the output of a comparison with a value (!= 0), is only known when Maya evaluates it
print(said[1])                                                   # the truth value of 'equal6.output', the output of a comparison with a value (== True), is only known when Maya evaluates it
print(said[2])                                                   # a plug has no truth value ('ctl.is_locked')
print(said[3])                                                   # the truth value of a List of comparisons is ambiguous, as a numpy array's is
print(a.tx.get() != 0, ctl.is_locked(), all(ctls.tx.get() > 0))  # True False True
print(a.find_attr("speed", quiet=True) is None)                  # True
```

---

## 10. Components

Point components are plugs: `vtx` / `cv` / `pt` / `map` resolve to the
shape's `controlPoints` / `uvpt`, through a transform with one geometry
shape. A slice is a `List`, a list key is fancy indexing, and `<<` pairs a
slice as it pairs any List (section 6): one value for every element or one
each, one point for all of them, and a `ValueError` for any other length,
before a point moves.

```python
cmds.file(new=True, force=True)
cube  = Node(cmds.polyCube(name="pCube1", constructionHistory=False)[0])
shape = Node("pCube1Shape")

print(repr(cube.vtx), len(cube.vtx[:]))  # Plug("pCube1Shape.controlPoints") 8
print(repr(shape.vtx[[0, 7]]))           # List([Plug("pCube1Shape.controlPoints[0]"), Plug("pCube1Shape.controlPoints[7]")])

cube.vtx[::2] << [0, 0, 0]                   # one point value, broadcast to the four even vertices
print(cmds.pointPosition("pCube1.vtx[2]", local=True))   # [0.0, 0.0, 0.0]
cube.vtx[::2] << [[1, 0, 0], [0, 2, 0], [0, 0, 3], [4, 4, 4]]   # one value per element
print(cmds.pointPosition("pCube1.vtx[6]", local=True))   # [4.0, 4.0, 4.0]
cube.vtx[:] << np.arange(24).reshape(8, 3)   # an (8, 3) array: one row per vertex
print(cmds.pointPosition("pCube1.vtx[7]", local=True))   # [21.0, 22.0, 23.0]
try:
    cube.vtx[:] << range(100)                # 100 values for 8 vertices: none moves
except ValueError as err:
    print(err)   # List << range(0, 100): the List has 8 elements and the right side 100 values; give 1 value for all of them, or 8, one each
```

Faces and edges have no plug, so `cube.f` / `cube.e` are a `Components`:
an opaque, sorted, unique selection that costs no plugs. `>> None` reads
the native ids. It points into the scene, so, as on a node or a plug, you
read it through methods: `get_indices()`, `get_count()`, `get_names()`,
`get_kind()`, `get_shape()` (its type: `get_shape().get_node_type()`) and
`is_all()`. On the whole kind (`cube.f`) the ids and the count are read
from the shape at each call.

```python
from rig import Components

print(repr(cube.f), repr(cube.e[[4, 0]]))    # Components("|pCube1|pCube1Shape.f[*]") Components("|pCube1|pCube1Shape.e[0] e[4]")
faces = cube.f[:3]
print(faces.get_indices(), faces.get_count(), faces.get_names())                    # [0 1 2] 3 ['|pCube1|pCube1Shape.f[0:2]']
print(faces.get_kind(), faces.get_shape().get_node_type(), str(faces.get_shape()))  # f mesh pCube1Shape
print(faces.is_all(), cube.f.is_all())                                              # False True
print(cube.e[[4, 0]] >> None, cube.f >> None)                                       # [0 4] [0 1 2 3 4 5]
print(cube.f[[5, 2]] == cube.f[[2, 5]], bool(cube.f[6:]))                           # True False
```

`Components(node, kind, ids)` is the explicit carrier for every point kind
(a numpy array in, no `List` built), and `Components("pCube1.f[0:3]")`
reads a Maya component string.

```python
verts = Components(cube, "vtx", np.array([4, 0, 2, 2]))
print(repr(verts), verts.get_count())                                          # Components("|pCube1|pCube1Shape.vtx[0] vtx[2] vtx[4]") 3
print(repr(Components("pCube1.f[0:3]")), Components(shape, "uv").get_count())  # Components("|pCube1|pCube1Shape.f[0:3]") 14
cmds.select(cube.f[[0, 1, 2, 5]].get_names())                                  # the names are selectable, compact tokens
print(cmds.ls(selection=True))                                                 # ['pCube1.f[0:2]', 'pCube1.f[5]']
```

A NURBS surface `cv` and a lattice `pt` index per axis, numpy style. A
lattice int key that leaves two or three axes open (`lat.pt[0]`) is an
`IndexError` that names the spellings: `pt[0, :, :]` for the slab,
`pt[s, t, u]` for one point (a chained `pt[0][1]` would pick from the
flattened slab).

```python
surface = Node(cmds.nurbsPlane(name="plane1")[0])
print(repr(surface.cv[1, 2]), len(surface.cv[:, 0]), len(surface.cv[:]))  # ComponentPlug("plane1Shape.cv[1][2]") 4 16
print(Components(surface, "cv")[:2].get_names())                          # ['|plane1|plane1Shape.cv[0][0:1]']

lat = Node(cmds.lattice("pCube1", divisions=(3, 4, 5), name="ffd")[1])
print(repr(lat.pt[0, 1, 2]), len(lat.pt[0, 1]), len(lat.pt[0, :, :]))    # ComponentPlug("ffdLatticeShape.pt[0][1][2]") 5 20
try:
    lat.pt[0]
except IndexError as err:
    print(str(err).split(",")[0])                                          # ffdLatticeShape.pt[0] leaves 2 of 3 axes unspecified
```

Real attributes always win over the fallback: `curveShape.f` is `form`.
A transform with two geometry shapes raises an `AttributeError` naming
them.

---

## 11. Containers

`with container("name"):` creates a Maya container and every node made
inside joins it. Nested blocks flatten by default: no inner container, the
nodes go into the outer one with a `name_` prefix. `preserve=True` forces a
real sub-container, `enabled=False` makes a scope-only block.

```python
from rig import container, Container

cmds.file(new=True, force=True)
outside = Node.create("transform", name="outside")

with container("arm") as arm:
    ctrl = Node.create("transform", name="ctrl")
    with container("fk") as fk:
        fk_ctrl = Node.create("transform", name="ctrl")
    with container("ik", preserve=True) as ik:
        ik_ctrl = Node.create("transform", name="ctrl")
    with container("scratch", enabled=False) as scratch:
        tmp = Node.create("transform", name="tmp")
    container.add(outside)                          # adopt a node made elsewhere
    loose = Node.create("multiplyDivide", name="loose", container=False)   # create, but do not add

print(repr(arm), fk, repr(ik), scratch)                          # Container("arm") None Container("ik") None
print(str(fk_ctrl), str(ik_ctrl), str(tmp))                      # fk_ctrl ctrl1 scratch_tmp
print(sorted(cmds.container("arm", query=True, nodeList=True)))  # ['ctrl', 'fk_ctrl', 'ik', 'outside', 'scratch_tmp']
print(cmds.container(query=True, findContainer="loose"))         # None
print(container.is_active(), container.get_stack())              # False ()
```

Every scope prefixes the names it creates, the real sub-container `ik` is
itself a member of `arm`, and a disabled scope makes no container of its
own but still hands its nodes to the enclosing one. Containers are not
DAG parents, so the second `ctrl` is `ctrl1`. Inside the blocks,
`container.get_stack()` lists the open ones, outermost first, as read-only
`(name, Container or None)` tuples (`(("arm", Container("arm")), ("fk",
None))` in `fk`), and `container.is_active()` says whether one is open.

A `Container` is a `Node`: it takes attribute specs, and a published name
resolves to the real plug behind it (section 5). A published name counts as
an attribute for the name rule, so it may be a method's name: bare,
`ctn.rename` is the published plug, and `ctn.rename()` renames the
container (only a private member's name, `_name`, is refused).

```python
from rig.spec import Float

arm << Float("stretch") << 1.5
print(repr(arm.stretch), Container("arm").stretch >> None)   # Plug("arm.stretch") 1.5
with container("lerp1") as lerp:
    w   = container.publish_input(0.25, "weight", min=0, max=1)          # a knob with no inner home
    out = container.publish_output((ctrl.tx - outside.tx) * w, "output")
print(repr(w), repr(lerp.weight), cmds.container("lerp1", query=True, publishName=True))   # Plug("lerp1_attributes.weight") Plug("lerp1_attributes.weight") ['weight', 'output']
```

The math operators register their nodes with the active scope too, so a
whole expression lands in one container:

```python
with container("offset1") as box:
    outside.ty << ctrl.tx * 2 + 1
print(sorted(cmds.nodeType(n) for n in cmds.container("offset1", query=True, nodeList=True)))   # ['lerp', 'sum']
```

So do the typed creators of [`rig.nodetypes`](nodetypes/README.md)
(`Transform.create`, `Joint.create`, `Mesh.create`, `SkinCluster.create`, a
subclass of your own), by the rules of `Node.create`: an explicit name takes
the flattened prefix, and `container=False` leaves the node out, and the curves
its keywords key (`Transform.create(container=False, tx=AnimCurve([0, 1]))`). A
shape made under an existing transform (`Mesh.create(data, transform="ctl")`,
the same for `NurbsCurve` and `NurbsSurface`) joins alone: the transform stays out,
and its default name, `ctlShape`, is the transform's, in the transform's
namespace, without the prefix. Display layers, sets, shading engines,
materials and references are scene registries, found again by name: they stay
out unless `container=True`.
`Transform.define("x")` in a scope keys the name the create would make (with
the prefix), and finds only a node the containers of the scope own: a
re-run of a build in the same scene is refused, naming the container to
delete.

```python
from rig.nodetypes import DisplayLayer, Joint

with container("leg"):
    hip = Joint.create(name="hip")
    with container("lower"):
        knee = Joint.create(name="knee", parent=hip)  # flattened: the inner prefix
    geo = DisplayLayer.create(name="leg_geo")         # a registry: stays out
print(str(knee), knee.get_parent(), sorted(cmds.container("leg", query=True, nodeList=True)))   # lower_knee hip ['hip', 'lower_knee']
```

Lock a container after its block: a locked container takes no new member,
so `hand.lock()` inside its own `with` block is refused, and so is a node a
scope would make inside a locked container (before it is made). Its lock
locks every member, and its unlock unlocks every member, also one locked on
its own; a member's `unlock()` is refused, naming the container.

```python
from rig import InjectionError

with container("hand") as hand:
    palm = Node.create("multiplyDivide", name="palm")
    try:
        hand.lock()
    except InjectionError as err:
        print(err)                                # lock 'hand' after its with block: a locked container takes no new member. Nothing was changed
hand.lock()
print(palm.is_locked())                           # True
try:
    palm.unlock()
except InjectionError as err:
    print(str(err).split(":")[0])                 # 'palm' is locked by its container 'hand' (a locked container locks its members)
hand.unlock()
print(palm.is_locked())                           # False
```

**When a new node joins.** A node rig makes with `createNode` in a
statement (an `rc` / `rn` call, an operator or function network, a `List`
broadcast) joins its container when the statement ends: one
`container -edit -addNode` for all the nodes the statement made. A typed
create such as `Transform.create` or `Lambert.create(container=True)` adds
its nodes as soon as it has made them, in the same undo step as the
create. Code you run between statements, and every query it makes, sees
the node as a member, and so do rig's own container calls (they send the
pending adds first). Code of yours that runs inside the statement can see
the node outside its container: a callback (an `MMessage` callback such
as `MDGMessage` / `MNodeMessage` / `MDagMessage`, or a `scriptJob`) that
fires there, as a `nodeAdded` callback always did since Maya runs it as
the node is made, and a `_create` / `post_create` override, which runs
before its own node joins. In a script with no undo chunk, single undo
steps take an end-of-statement membership back first, then the
node (section 38).

```python
from maya.api import OpenMaya
from rig import functions as rf

cmds.file(new=True, force=True)
knob = Node.create("transform", name="knob")

def on_connect(msg, plug, other, _):
    if msg & OpenMaya.MNodeMessage.kConnectionMade:
        name = OpenMaya.MFnDependencyNode(other.node()).name()
        print("callback:", name, cmds.container(query=True, findContainer=name))

cid = OpenMaya.MNodeMessage.addAttributeChangedCallback(knob.get_mobject(), on_connect)
with container("limit"):
    out = rf.clamp(knob.tx, 0, 1)                 # callback: clamp1 None  -- inside the statement
    print(cmds.container(query=True, findContainer=str(out.get_node())))   # limit  -- the statement has ended
OpenMaya.MMessage.removeCallback(cid)
```

---

## 12. Options, `force_nodes`, `cleanup`

`set_options` / `get_options` mirror numpy's print options: a setter that
returns `None` and a getter that returns a snapshot. `ContainerOptions` is
the class the flags live on, read-only: read a flag there
(`ContainerOptions.create_containers`), set it with `set_options`. An
assignment raises `AttributeError` naming `set_options`, the one route that
keeps rig consistent (`maya_version` also retargets the dispatch and clears
the caches).

```python
from rig import ContainerOptions, get_options, set_options

print(get_options())
# {'create_containers': True, 'use_shorthand': True, 'skip_selection': True, 'cleanup_on_exit': False,
#  'cleanup_tags': False, 'maya_version': None, 'flatten_containers': True, 'publish_attributes': True,
#  'absorb_unit_conversions': False, 'native_multi_publish': False, 'constant_folding': True,
#  'fuse': False, 'uuids': False}
set_options(create_containers=False)          # every with container(): becomes scope-only
with container("ghost") as ghost:
    Node.create("transform", name="free")
print(ghost, cmds.ls(type="container"), ContainerOptions.create_containers)   # None ['arm', 'ik', 'leg', 'lerp1', 'offset1'] False
set_options(create_containers=True)
try:
    ContainerOptions.create_containers = False
except AttributeError as err:
    print(err)   # ContainerOptions is read-only: write rig.set_options(create_containers=...) (rig.get_options() reads them all)
```

| Option | Default | Effect |
|---|---|---|
| `create_containers` | `True` | `False`: no Maya containers at all; scopes stay logical |
| `use_shorthand` | `True` | type-aware translation (`t << wm` inserts a `decomposeMatrix`) |
| `skip_selection` | `True` | `createNode(skipSelect=True)` |
| `cleanup_on_exit` | `False` | run `cleanup()` when a `with container():` block exits |
| `cleanup_tags` | `False` | stamp the hidden `__rig__` tag, so `cleanup()` works after a save / reopen |
| `maya_version` | `None` | target an older Maya's node set (section 15) |
| `flatten_containers` | `True` | `False`: nested blocks create real sub-containers and publish |
| `publish_attributes` | `True` | `False`: every publish is a passthrough |
| `absorb_unit_conversions` | `False` | pull auto-inserted `unitConversion` nodes into the container |
| `native_multi_publish` | `False` | publish multi attrs natively (Maya renders them badly) |
| `constant_folding` | `True` | all-literal math returns a Python value instead of a node |
| `uuids` | `False` | `True`: a create from cgmath data not given `uuids=` takes the data's uuids, and finds by uuid what it builds on (`rig.uuids()`, section 42) |

Constant folding: a function given only numbers returns a number.
`force_nodes()` turns that off for a block so you can inspect the network
a literal call would build; dedupe still applies inside.

```python
from rig import force_nodes, functions as f

print(f.abs(-5), type(f.abs(-5)).__name__)   # 5 int
with force_nodes():
    plug = f.abs(-5)
    print(repr(plug), plug.equals(f.abs(-5)), get_options()["constant_folding"])   # Plug("abs1.output") True False
print(get_options()["constant_folding"])     # True
```

`cleanup()` garbage-collects the utility nodes the DSL created that have no
downstream consumer, iterating until a fixpoint, and deletes containers it
has emptied. Three filters keep it safe: only nodes rig made
(`Node.create` / the operators), only DG utility types (never a
transform, joint, shape, light, set, layer or shading node), and only
when every consumer is also going. User-made nodes, locked nodes and
referenced nodes are never touched, and a locked container is kept, even
an empty one.

rig remembers the nodes it made in memory, so **`cleanup()` works within
the Maya session that built the nodes**: nothing is written to the scene,
an undone create stops counting and a redone one counts again, and a new
or opened scene starts with none. `set_options(cleanup_tags=True)` (off
by default) also stamps a hidden, locked `__rig__` bool on each of them,
which the file keeps, so **`cleanup()` works after a save and a reopen**
too; a node that carries the tag (a file an older rig built) is always a
candidate. The tag is written through the API and has no undo step of
its own: undoing the node's creation removes it with the node.

```python
from rig import cleanup

cmds.file(new=True, force=True)
cmds.createNode("multiplyDivide", name="user_mul")     # made outside the DSL: never a candidate
with container("gc") as gc:
    keep = Node.create("transform",      name="keep")
    live = Node.create("multiplyDivide", name="live")
    dead = Node.create("multiplyDivide", name="dead")
    keep.tx << live.outputX
    orphan_chain = dead.outputX * 2                     # dead -> multiply, nothing reads the product

print(cleanup(container="gc", dry_run=True))
# {'by_owner': {'gc': ['dead', 'mul1']}, 'deleted_containers': [], 'memoize_entries_pruned': 0, 'dry_run': True}
report = cleanup(container="gc")
print(sorted(report["by_owner"]["gc"]), report["memoize_entries_pruned"] > 0)   # ['dead', 'mul1'] True
print([cmds.objExists(n) for n in ("keep", "live", "dead", "user_mul", "gc")])  # [True, True, False, True, True]
print(repr(gc.cleanup()["by_owner"]))                                           # {}  -- the Container method, same call scoped to itself
```

```python
cmds.container(name="shelf")                                   # an empty container, locked
Node("shelf").lock()
print(cleanup()["deleted_containers"], cmds.objExists("shelf"))  # [] True
Node("shelf").unlock()
```

```python
set_options(cleanup_tags=True)                      # for cleanup() in a later session
tagged = Node.create("multiplyDivide", name="tagged")
set_options(cleanup_tags=False)
print([cmds.attributeQuery("__rig__", node=n, exists=True) for n in ("tagged", "live")])   # [True, False]
cmds.delete("tagged")
```

`cleanup_on_exit=True` (per block or globally) runs it as the block exits,
and `cleanup()` with no `container=` sweeps the whole scene, including
nodes made with `create_containers=False`.

---

## 13. `memoize`, `vectorize`, `prune_memoize_caches`

`@memoize` caches a function's return keyed on the identity of every
`Plug` / `Node` / `List` argument and the value of every number. The
key survives renames; an entry is dropped when any node it returned has
been deleted, and when a dynamic attribute a plug argument names was
deleted or renamed since (a new attribute of that name gets a new network).
The operators (through `NodeOp`, section 15) and the library functions are
memoized this way, which is why repeated expressions dedupe.

```python
from rig import memoize, prune_memoize_caches

cmds.file(new=True, force=True)
a     = Node.create("transform", name="a")
calls = []

@memoize
def double(plug):
    calls.append(str(plug))
    node = Node.create("multiplyDivide", name="double1")
    node.input1X << plug
    node.input2X << 2
    return node.outputX

print(repr(double(a.tx)), repr(double(a.tx)), len(calls))  # Plug("double1.outputX") Plug("double1.outputX") 1
cmds.rename("a", "renamed")
print(repr(double(Node("renamed").tx)), len(calls))        # Plug("double1.outputX") 1  -- identity, not name
cmds.delete("double1")
print(repr(double(Node("renamed").tx)), len(calls))        # Plug("double1.outputX") 2  -- stale entry recomputed: a new node, the freed name reused
```

`@memoize(foldable="scalar")` (or `"reduce"`, or a predicate) declares that
the function returns a plain value when every input is a literal; such
calls fold before the cache and are never cached.

```python
@memoize(foldable="scalar")
def half(x):
    if isinstance(x, (int, float)):
        return x / 2
    return x / 2.0                              # a Plug: builds a divide node

print(half(8), repr(half(Node("renamed").tx)), half._foldable)   # 4.0 Plug("div1.output") scalar
```

`@vectorize` with no layout broadcasts a call across its `List`
arguments with numpy's strict rule: every list must be the same length, or
length one, or a scalar. One row returns the bare result; more return a
`List`.

```python
from rig import vectorize

for name in ("p", "q", "r"):
    Node.create("transform", name=name)
ctrls = List(["p", "q", "r"])

@vectorize
def offset(plug, amount):
    return plug + amount

print(repr(offset(ctrls.tx, 1)))             # List([Plug("add1.output"), Plug("add2.output"), Plug("add3.output")])
print(repr(offset(ctrls.tx, [10, 20, 30])))  # List([Plug("add4.output"), Plug("add5.output"), Plug("add6.output")])
print(repr(offset(List([ctrls.tx[0]]), 5)))  # Plug("add7.output")  -- one row, unwrapped
try:
    offset(ctrls.tx, [1, 2])
except ValueError as err:
    print(str(err)[:53])                      # vectorize('offset'): cannot broadcast lengths [2, 3]
```

`@vectorize("...")` declares what one call of the function takes: a layout
string, as numpy and numba write them, in rig's dialect. Every library
function has one (section 17 lists them), and it ends the function's
docstring, so `help()` shows it. A parameter past the layout is a setting,
given to every call as it is.

| Core | One value is |
|---|---|
| `()` | one value: a number, or a plug a per-channel function computes channel by channel |
| `(3)`, `(4)` | 3 or 4 channels: a vector, a quaternion |
| `(4,4)` | a matrix; a 16-number, 9-number or 3x3 literal too |
| `(n)` | any number of channels; a name used twice must agree (`lerp(a.t, uv, 0.5)` is 3 against 2) |
| `(n?)`, `(3?)` | a scalar or a vector (of 3): a scalar end meets a vector end |
| `[k]`, `[k](n?)` | a whole list, a reducer's data: of anything, or of scalars or vectors |
| `a\|b` | either core: `(3)\|(4,4)` is a vector or a matrix |
| `*core` | each `*args` argument |
| `->...` | the results: one, several (`->(3),()`), or `->node` |

A call broadcasts by what its arguments hold:

- a plain list, tuple, range or array is one value when it fits the core
  whole (`[0, 0, 10]` in a `(3)`), and rows when each of its elements does
  (`[a.t, b.t]` in a `(3)`, `[0.25, 0.5]` in a `()`); an N x 3 array is N
  rows, and a `List` is always rows;
- in a `()` parameter, a flat list of scalars is one vector when it lines
  up with a vector's channels in another `()` parameter
  (`f.clamp(p.t, [0, 0, 0], 1)`), and rows otherwise
  (`f.clamp([p.tx, q.tx], 0, 1)` is two clamps);
- rows meet single values and rows of one or of the same length, as `<<`
  and the `List` operators pair (section 6); any other length is a
  `ValueError`, and a value that fits neither way a `TypeError`, both
  raised before a node is built, naming the parameter and the layout;
- a call with rows returns a `List` of its results, even of one or of
  none; a call without rows returns its one value.

```python
from rig import vector as v, functions as f

p, q, r = ctrls
p.t << (10, 0, 0)
q.t << (0, 10, 0)
print(v.slerp.__doc__.strip().splitlines()[-1].strip())                                # Layout ``(3),(3),()->(3)``: input1 (3), input2 (3), weight ().
print(len(v.slerp(p.t, q.t, [0.25, 0.5, 0.75])))                                       # 3  -- three weights, three slerps
print(type(v.slerp(p.t, q.t, [0.5])).__name__, type(v.slerp(p.t, q.t, 0.5)).__name__)  # List Plug  -- a list in, a List out
print(len(v.lerp([p.t, q.t], [0, 0, 10], 0.5)))                                        # 2  -- a list of vectors is rows; [0, 0, 10] is one vector
print(len(f.clamp([p.tx, q.tx], 0, 1)), type(f.clamp(p.t, [0, 0, 0], 1)).__name__)     # 2 Plug
try:
    v.slerp([p.t, q.t], r.t, [0.25, 0.5, 0.75])
except ValueError as err:
    print(err)  # rig.vector.slerp(): input1 has 2 rows and weight has 3 rows; each must have 1 row or 3 (layout (3),(3),()->(3))


@vectorize("(3),()->(3)")
def scaled(point, k):
    return point * k


print(len(scaled(ctrls.t, [1, 2, 3])), type(scaled(p.t, 2)).__name__)  # 3 Plug
try:
    scaled(p.tx, 2)
except TypeError as err:
    print(str(err).split("(): ", 1)[1])  # point takes a 3-channel vector (3), or rows of them (a List or a list of them); got a scalar plug (layout (3),()->(3))
```

`prune_memoize_caches()` walks every `@memoize` and `NodeOp` cache and
drops entries whose nodes are gone; `cleanup()` calls it for you, and so does
every reference unload, reload and remove. A new scene or a file open clears
every cache instead, since it frees every node they could hold: a `@memoize`
function that returned a plain value, such as a node name, runs again in the
new scene. A deleted node's entry is still dropped only by its next lookup or
by a prune.

```python
cmds.delete("add1", "add2", "add3")
print(prune_memoize_caches() >= 3)            # True
```

---

## 14. `sequences` and `arguments`

Two asymmetric generators, for scripts of your own. Pure Python, no Maya.
Scalars and strings repeat; a shorter sequence caps to its last entry.

```python
from rig import arguments, sequences

print(list(sequences([1, 2, 3], 5)))                      # [[1, 5], [2, 5], [3, 5]]
print(list(sequences([1, 2, 3, 4], ["a", "b"], "xy")))    # [[1, 'a', 'xy'], [2, 'b', 'xy'], [3, 'b', 'xy'], [4, 'b', 'xy']]
print(list(arguments([1, 2], scale=[10, 20], name="n")))  # [([1], {'scale': 10, 'name': 'n'}), ([2], {'scale': 20, 'name': 'n'})]
print(list(sequences()), list(arguments()))               # [] []
```

`sequences` is the permissive rule, and none of rig's broadcasts uses it:
`<<`, `>>`, a `List`'s operators and `@vectorize` check lengths first and
raise instead of capping (section 6).

---

## 15. `NodeOp` and the target Maya version

A `NodeOp` is one operation with several version-keyed implementations.
At call time it picks the highest `since` that is at or below the *target*
Maya version, falls through on `NotImplementedError`, folds all-numeric
calls through `scalar_fn`, memoizes like `@memoize`, and fans a
`scope="scalar"` impl out per channel for compound input inside a
published container.

```python
from rig import NodeOp

cmds.file(new=True, force=True)
a     = Node.create("transform", name="a")
twice = NodeOp("twice", scalar_fn=lambda x: x * 2)

@twice.impl(since=2024, scope="scalar")
def _twice_native(x):
    node = Node.create("multiply", name="twice1")
    node.input[0] << x
    node.input[1] << 2
    return node.output

@twice.impl(since=0, scope="scalar")
def _twice_legacy(x):
    node = Node.create("multiplyDivide", name="twice1")
    node.input1X << x
    node.input2X << 2
    return node.outputX

a.tx << 3
print(twice(3), repr(twice(a.tx)), twice(a.tx) >> None)        # 6 Plug("twice1.output") 6.0
print(repr(twice(a.t)), cmds.nodeType(twice(a.t).get_node()))  # Plug("output_plug1.value") network  -- one assembled output
print(len(cmds.ls(type="multiply")))                           # 4  -- twice1 plus one per channel of a.t
```

`set_options(maya_version=N)` retargets the whole DSL: every `NodeOp` and
every `is_at_least` check reads the target, and the caches are cleared so
the next call re-dispatches. `None` reverts to the running Maya.

```python
from rig import set_options
from rig._internal.maya_version import get_maya_version, get_target_version, is_at_least

set_options(maya_version=2022)
print(get_target_version(), is_at_least(2024))                        # 2022 False
print(cmds.nodeType(twice(a.tx).get_node()), repr(a.tx + a.ty))       # multiplyDivide Plug("add1.output1D")
set_options(maya_version=None)
print(get_target_version() == get_maya_version(), repr(a.tx + a.ty))  # True Plug("add2.output")
```

`rig._internal.maya_version.set_target_version(N)` is the raw switch
underneath: it moves the target without clearing the `@memoize` caches, so
prefer `set_options`. A few operations have no legacy network at all and
raise `RuntimeError` when the target is below 2024.

---

## 16. `InjectionError`

`<<` asserts the desired state of a plug. A plug or keys replace whatever
drives it (a wire, a curve, a constraint, a pairBlend); a value replaces a
wire or an expression, and over keys, a constraint or a pairBlend sets as
Maya's `setAttr` does and keeps them (section 2), except a static matrix
written to a transform, which removes them (section 8). The one barrier it
respects is a lock: setting or connecting into a locked attribute raises
`InjectionError` (a `RuntimeError`), and a compound with a single locked
child mutates nothing. Disconnecting is still allowed. The other refusal is
a child whose compound is connected whole by an input that cannot be split
per child (a `unitConversion` between unit kinds feeds it, or a plug the
split would connect into is locked: a sibling with no input of its own, or
a plug below a nested compound the split goes into, section 2): the error
names `g.t << None`, and nothing is changed. A value on a child with keys
of its own there splits nothing and is set as Maya sets it. A locked plug
refuses even the value it already holds, so a build that ends with
`<< lock` unlocks before it runs again; the error names the unlock
(`Plug('b.translateY').unlock()`, with `Node('b').unlock()` first when the
node is locked too). The lock verbs refuse with `InjectionError` too
(section 1).

```python
from rig import InjectionError
from rig.spec import lock, unlock

cmds.file(new=True, force=True)
a = Node.create("transform", name="a")
b = Node.create("transform", name="b")
b.tx << a.tx
b.ty << 1
b.ty << lock

try:
    b.ty << 5
except InjectionError as err:
    print(type(err).__name__, isinstance(err, RuntimeError))   # InjectionError True
try:
    b.t << [7, 7, 7]
except InjectionError:
    print(b.t >> None)                       # [0. 1. 0.]  -- all or nothing
try:
    b.ty << 1                                # the value it holds: refused all the same
except InjectionError as err:
    print(str(err).split("Unlock first: ")[1].split(" (")[0])   # Plug('b.translateY').unlock()
b.ty << None                                 # a disconnect is fine on a locked plug
b.ty << unlock << 5
print(b.ty >> None)                          # 5.0
```

---

## 17. Function libraries: the map

Nine submodules and twelve top-level verbs. Every function takes plugs
or literals, builds a small network, and returns the output `Plug` —
ready for `<<` or the next call. The node names in the comments below
come from a fresh scene on Maya 2025; the suffix numbers move, the node
types do not.

```python
cmds.file(new=True, force=True)

import math

from rig import Node, Plug, List
from rig import functions as f, trigonometry as trig
from rig import matrix as m, vector as v, quaternion as q, euler as e
from rig import interpolate as ip, tween as tw, random as r
from rig import (dist, lerp, slerp, blend, elerp, normalize, inverse,
                 angle, angle_degrees, to_euler, to_quaternion, to_matrix)


def kind(plug):
    """The node type behind a plug -- what the call built."""
    return cmds.nodeType(str(plug).split(".")[0])


src = Node.create("transform", name="src")
src.t << (1, 2, 3)

out = f.abs(src.tx)
print(repr(out), kind(out))                 # Plug("abs1.output") absolute
print(out >> None)                          # 1.0 -- the live value
print(f.abs(-2.5))                          # 2.5 -- all-literal input folds to a float, no node
print(str(f.abs(src.tx)) == str(out))       # True -- same call, same plug (memoised)
print(repr(f.abs(List([src.tx, src.ty]))))  # List([Plug("abs1.output"), Plug("abs2.output")]) -- broadcast; abs1 reused
```

| Module | Import as | Holds |
|---|---|---|
| `rig.functions` | `f` | scalar math, reducers over lists, `frame` / `pi` / `inf`, comparison and logic wrappers |
| `rig.trigonometry` | `trig` | `sin` .. `atan2` in radians, `sind` .. `atan2d` in degrees, `degrees` / `radians` |
| `rig.matrix` | `m` | decompose / compose / aim, multiply / add / inverse, `lerp` / `blend` / `slerp` / `pow`, extraction helpers |
| `rig.vector` | `v` | `dot` / `cross` / `length` / `normalize` / `dist` / `angle` / `rotate`, `lerp` / `slerp` / `elerp`, the `X` `Y` `Z` constants |
| `rig.quaternion` | `q` | Hamilton arithmetic, `slerp` / `pow`, axis-angle, conversions |
| `rig.euler` | `e` | `reorder`, `to_matrix` / `to_quaternion` / `slerp` |
| `rig.interpolate` | `ip` | `sequence`, `interp`, `smoothstep` / `smootherstep`, `inverse_lerp` |
| `rig.tween` | `tw` | 42 Penner easing curves |
| `rig.random` | `r` | LCG pseudo-random networks, scalar and 3D |
| `rig.*` verbs | flat | `dist` `lerp` `slerp` `blend` `elerp` `normalize` `inverse` `angle` `angle_degrees` `to_euler` `to_quaternion` `to_matrix` — type-dispatched |

Seven rules that hold everywhere:

| Rule | What it means |
|---|---|
| Literals fold | all-number input returns a Python number and builds nothing (`f.clamp(5, 0, 1)` is `1`). `random` is the exception: it always builds |
| Calls are memoised | the same function with the same arguments returns the same plug, so a value used twice costs one network |
| A list is one value or rows | each function's layout (section 13, the table below) says what one call takes: a plain list that fits it whole is one value (`v.lerp(a.t, [0, 0, 10], 0.5)`), one whose elements each fit is rows (`v.slerp(a.t, b.t, [0.25, 0.5, 0.75])` is three slerps, `v.slerp([a.t, b.t], c.t, 0.5)` two, `f.abs([a.tx, b.tx])` two absolutes), and a `List` is always rows. Rows pair as `<<` and the `List` operators pair: one for all, or one each, and any other length is a `ValueError` before a node is built. A call with rows returns a `List`, even of one |
| Maya 2024+ gets native nodes | `absolute`, `clampRange`, `sin`, `dotProduct`, `lerp`, `smoothStep` … Older Maya gets the equivalent legacy network — same value, more nodes. Each section's table says which |
| `functions` shadows builtins | `abs`, `int`, `round`, `min`, `max`, `sum`, `pow`, `all`, `any` … Always `from rig import functions as f`, never `import *` |
| A plain string is not an operand | `f.abs("src.tx")` and `v.lerp(a, [1, "src.tx", 0])` raise `TypeError` before any node is built; write `Plug("src.tx")`. Config strings pass through: `side=`, `axis=`, `name=`, `dtype=`. `method=` takes a callable; `rotate_order` takes a name (`"zxy"`, matched like an enum plug's fields, so `"ZXY"` too), a number or a plug, and any other string is a `TypeError` |
| An operand has an order | a `set`, `frozenset` or `dict` raises `TypeError` before any node is built; a generator or an iterator is read into a list first, so `f.sum(c.tx for c in ctrls)` works |

What one call of each function takes, its layout (section 13); a `()`
value is a number, or a plug computed channel by channel:

| Module | Layouts |
|---|---|
| `functions` | `()->()` abs, ceil, exp, floor, int, logical_not, rev, sign, sqrt, trunc · `(),()->()` greater_than, greater_or_equal, less_than, less_or_equal, not_equal, logical_and, logical_or, logical_xor, log, pow, round · `(),(),()->()` clamp, equal · `[k](n?)->(n?)` sum, avg, max, min · `[k]->()` all, any, argmin, argmax, choice · `[k],()->()` searchsorted; `cumsum` and `diff` take a list and return one |
| `trigonometry` | `()->()` sin, cos, tan, asin, acos, atan, their degree forms (`sind` ... `atand`), degrees, radians · `(),()->()` atan2, atan2d |
| `vector` | `(n?),(n?),()->(n?)` lerp, elerp · `(3),(3),()->(3)` slerp, rotate · `(3),(3)->(3)` cross · `(3),(3)->()` dot, angle, angle_degrees · `(3),(3),(3)->()` triple_product · `(3)->(3)` normalize · `(n)\|(4,4)->()` length · `(3)\|(4,4),(3)\|(4,4)->()` dist (`matrix.dist` too) |
| `matrix` | `(4,4)->(4,4)` inverse, transpose, normalize · `(4,4),(4,4),()->(4,4)` lerp, blend, slerp · `(4,4),()->(4,4)` pow · `*(4,4)->(4,4)` add · `*(4,4)\|(3)->(4,4)\|(3)` multiply · `(4,4)->(3)` translation, rotation, scale_of · `(4,4),()->(3)` axis, to_euler · `(4,4),()->(4)` column · `(4,4),()->(4)\|(3)` row · `(4,4)->(4)` to_quaternion · `(4,4)->()` determinant · `(4,4),()->node` decompose · `(3?),(3)\|(4),(3?),(3?),()->(4,4)` compose · `(3),(3),(3),(3)->(4,4)` aim, fourbyfour · `(3),(4,4)->(3)` transform_point, transform_vector |
| `quaternion` | `(4)->(4)` conjugate, inverse, negate, normalize · `(4),(4)->(4)` add, subtract, multiply · `(4),(4),()->(4)` slerp · `(4),()->(4)` pow · `(4),(4)->()` angle, angle_degrees · `(3),()->(4)` from_axis_angle · `(4),()->(3)` to_euler · `(4)->(3)` to_vector · `(4)->(3),()` to_axis_angle · `(4)->(4,4)` to_matrix |
| `euler` | `(3),(3),()->(3)` slerp · `(3),(),()->(3)` reorder · `(3),()->(4)` to_quaternion · `(3),()->(4,4)` to_matrix |
| `interpolate` | `(),(),()->()` smoothstep, smootherstep, inverse_lerp · `(),[k],[k]->()` sequence; `interp` takes numpy's arguments as they are |
| `tween` | `()->()` all 42 curves |
| `random` | `()->()` value · `(),(),()->()` uniform, randint · `()->(3)` value3D · `(3?),(3?),()->(3)` uniform3D, randint3D |

With the default options every composite function's container is
flattened, so you get the raw node plugs shown here.
`rig.set_options(flatten_containers=False)` turns each one into a real
container with a published `input` / `output` (or `input1` / `input2` /
`weight`) interface instead. A function that builds one node (`m.axis`,
`m.aim`, `m.compose`, `q.slerp`, `v.rotate` on 2024+ ...) has no container
of its own, with any option: you get that node's plug.

---

## 18. `functions` — scalar math

Rounding, truncation and sign. `int` truncates toward zero, as `trunc`;
`trunc` / `floor` / `ceil` are the 2024+ nodes of the same name, one per
channel on a vector (exact at the integers: Maya rounds a float piped into
an int attribute, so the older path offsets by 0.4999999).

```python
x = Node.create("transform", name="x")
x.tx << -3.7

for name in ("abs", "int", "trunc", "floor", "ceil", "sign"):
    out = getattr(f, name)(x.tx)
    print(f"{name:6s} {kind(out):10s} {out >> None}")
# abs    absolute   3.7
# int    truncate   -3.0
# trunc  truncate   -3.0
# floor  floor      -4.0
# ceil   ceil       -3.0
# sign   condition  -1.0
```

`round` takes a digit count; `clamp` is `clampRange`, one per channel on
a vector. With `lo > hi`, a value above `hi` gives `hi` and any other gives
`lo` (clampRange's rule).

```python
x.tx << 3.14159
print(repr(f.round(x.tx, 2)), kind(f.round(x.tx, 2)), f.round(x.tx, 2) >> None)           # Plug("div1.output") divide 3.14
print(repr(f.round(x.tx)), kind(f.round(x.tx)))                                           # Plug("round3.output") round
print(repr(f.clamp(x.tx, 0, 1)), kind(f.clamp(x.tx, 0, 1)), f.clamp(x.tx, 0, 1) >> None)  # Plug("clamp1.output") clampRange 1.0
```

Powers and logs all land on the 2024+ `power` node; `log` has no
pre-2024 fallback and raises `RuntimeError` there.

```python
x.tx << 16.0
print(kind(f.sqrt(x.tx)),       f.sqrt(x.tx) >> None)         # power 4.0
print(kind(f.pow(x.tx, 0.25)),  f.pow(x.tx, 0.25) >> None)    # power 2.0
print(kind(f.exp(x.tx)))                                      # power
print(kind(f.log(x.tx)),        f.log(x.tx, base=2) >> None)  # log 4.0
print(kind(f.rev(x.tx)),        f.rev(x.tx) >> None)          # reverse -15.0  (1 - x)
print(f.sqrt(16), f.pow(2, 8), f.log(100, base=10))           # 4.0 256 2.0 -- literals fold
```

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `abs` | `absolute` | `condition(x < 0, -x, x)` |
| `clamp` | `clampRange` (one per channel on a vector) | two nested `condition` |
| `round` | `round` (`digits=0`), or scale → `round` → divide | long cast trick |
| `floor` / `ceil` / `trunc` | `floor` / `ceil` / `truncate` (one per channel on a vector) | long cast / `condition(ceil, floor)` |
| `sqrt` / `pow` / `exp` | `power` | `multiplyDivide` op 3 |
| `log` | `log` | raises `RuntimeError` |
| `int` / `sign` / `rev` | `truncate` / `condition` / `reverse` | long-cast `network` / same / same |

---

## 19. `functions` — lists: reduce, pick, search

The reducers take **one list** as their argument, not `*args`; a
generator is read into a list, so `f.sum(c.tx for c in ctrls)` works. The
`max` or `min` of one entry is that entry, as it is (no node).

```python
p = Node.create("transform", name="p")
p.t << (1, 5, 3)
chans = [p.tx, p.ty, p.tz]

for name in ("sum", "avg", "max", "min", "argmax", "argmin", "all", "any"):
    out = getattr(f, name)(chans)
    print(f"{name:7s} {kind(out):10s} {out >> None}")
# sum     sum        9.0
# avg     average    3.0
# max     max        5.0
# min     min        1.0
# argmax  condition  1.0
# argmin  condition  0.0
# all     condition  1.0
# any     condition  1.0
```

`diff` and `cumsum` return a `List`, one plug per output:

```python
print(repr(f.diff(chans)))                   # List([Plug("sub7.output"), Plug("sub8.output")])
print([d >> None for d in f.diff(chans)])    # [4.0, -2.0]
print([c >> None for c in f.cumsum(chans)])  # [1.0, 6.0, 9.0]
```

`choice` wraps Maya's `choice` node; `searchsorted` is
`numpy.searchsorted` as a `condition` ladder (`side="left"` or `"right"`;
anything else is a `ValueError` before a node is built):

```python
pick = f.choice(chans, selector=2)
print(repr(pick), kind(pick), pick >> None)        # Plug("choice1.output") choice 3.0

p.tx << 1.5
idx = f.searchsorted([0.0, 1.0, 2.0, 3.0], p.tx)
print(kind(idx), idx >> None)                                                  # condition 1.0 -- segment index
print(f.searchsorted([0.0, 1.0, 2.0, 3.0], p.tx, return_index=False) >> None)  # 1.0 -- the knot value instead
print(f.sum([1, 2, 3]), f.max([1, 5, 3]), f.argmin([5.0, 1.0, 3.0]))           # 6 5 1 -- literals fold
```

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `sum` / `avg` | `sum` / `average` | `plusMinusAverage` (op 1 / 3) — also used for compound inputs on any version |
| `max` / `min` | `max` / `min` | nested `condition` |
| `all` / `any` / `argmin` / `argmax` / `searchsorted` | `condition` networks | same |
| `diff` / `cumsum` / `choice` | `subtract` / `sum` / `choice` | `plusMinusAverage` / `choice` |

---

## 20. `functions` — time, constants, comparison and logic

`frame()` is an `animCurveTL` with two linear keys and linear infinity:
it ticks one unit per frame.

```python
fr = f.frame()
print(repr(fr), kind(fr))  # Plug("frame1.output") animCurveTL
cmds.currentTime(10)
print(fr >> None)          # 10.0
print(f.inf())             # inf -- a plain float, no node
```

`pi()` is the native `pi` node on 2024+, and its output is a
`doubleAngle`: pi radians internally, which reads back as `180.0` in a
degrees scene and lands as `180.0` on a unitless plug such as `tx`.
Wire it into angle plugs; for plain scalar math use `math.pi`.

```python
pi = f.pi()
print(repr(pi), kind(pi), pi >> None)    # Plug("pi1.output") pi 180.0
```

`equal` is the fuzzy one (an `epsilon`); the other five comparison
wrappers are exactly the `==` `!=` `<` `>` `<=` `>=` operators on
`Plug`, for people who prefer names.

```python
c = Node.create("transform", name="c")
c.tx << 1.0
c.ty << 1.0001
print(kind(f.equal(c.tx, c.ty, eps=1e-3)), f.equal(c.tx, c.ty, eps=1e-3) >> None)                      # equal True
print(f.equal(c.tx, c.ty) >> None)                                                                     # False -- default eps is 1e-6
print(kind(f.not_equal(c.tx, c.ty)), kind(f.greater_than(c.tx, c.ty)), kind(f.less_than(c.tx, c.ty)))  # condition greaterThan lessThan
print(kind(f.greater_or_equal(c.tx, c.ty)), kind(f.less_or_equal(c.tx, c.ty)))                         # condition condition
print(f.greater_than(c.tx, c.ty) >> None, f.less_or_equal(c.tx, c.ty) >> None)                         # False 1.0
```

The logical wrappers are `&` `|` `^` `~`:

```python
c.tz << 0.0
print(kind(f.logical_and(c.tx, c.tz)), f.logical_and(c.tx, c.tz) >> None)  # and False
print(kind(f.logical_or(c.tx, c.tz)),  f.logical_or(c.tx, c.tz) >> None)   # or True
print(kind(f.logical_xor(c.tx, c.tz)), f.logical_xor(c.tx, c.tz) >> None)  # equal True  (built as (a!=0)+(b!=0) == 1)
print(kind(f.logical_not(c.tz)),       f.logical_not(c.tz) >> None)        # not True
```

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `pi` | `pi` (`doubleAngle` out) | a `network` constant holding `math.pi` |
| `equal` | `equal` | `abs(a - b) <= eps` |
| `greater_than` / `less_than` | `greaterThan` / `lessThan` | `condition` |
| `not_equal` / `greater_or_equal` / `less_or_equal` | `condition` | same |
| `logical_and` / `logical_or` / `logical_not` | `and` / `or` / `not` | `condition` networks |
| `logical_xor` | `(a != 0) + (b != 0) == 1` | same |

---

## 21. `trigonometry`

Two spellings of everything: `sind` / `cosd` / … take and return
**degrees**, `sin` / `cos` / … take and return **radians**. The degree
variants are the native 2024+ nodes; the radian ones wrap them in a
conversion. `sin(x)` is `sind(degrees(x))`, so you still get the `sin`
node's plug; `asin(x)` is `radians(asind(x))`, so you get the
conversion's `multiply`.

```python
h = Node.create("transform", name="h")
h.tx << 45.0
for name in ("sind", "cosd", "tand"):
    out = getattr(trig, name)(h.tx)
    print(name, repr(out), kind(out), round(out >> None, 6))
# sind Plug("sin1.output") sin 0.707107
# cosd Plug("cos1.output") cos 0.707107
# tand Plug("tan1.output") tan 1.0

h.tx << math.pi / 4
for name in ("sin", "cos", "tan"):
    out = getattr(trig, name)(h.tx)
    print(name, repr(out), kind(out), round(out >> None, 6))
# sin Plug("sin3.output") sin 0.707107
# cos Plug("cos3.output") cos 0.707107
# tan Plug("tan3.output") tan 1.0
```

The inverse functions return angles: `asind` / `acosd` / `atand` /
`atan2d` hand back the native node's `doubleAngle` output (reads as
degrees, connects to a rotate channel with no conversion); `asin` /
`acos` / `atan` / `atan2` convert to radians.

```python
h.tx << 1.0
h.ty << 0.0
print(kind(trig.asind(h.tx)),        trig.asind(h.tx) >> None)                  # asin 90.0
print(kind(trig.acosd(h.tx)),        trig.acosd(h.tx) >> None)                  # acos 0.0
print(kind(trig.atand(h.tx)),        trig.atand(h.tx) >> None)                  # atan 45.0
print(kind(trig.atan2d(h.tx, h.ty)), trig.atan2d(h.tx, h.ty) >> None)           # atan2 90.0
print(kind(trig.asin(h.tx)),         round(trig.asin(h.tx) >> None, 6))         # lerp 1.570796
print(kind(trig.acos(h.tx)),         trig.acos(h.tx) >> None)                   # lerp 0.0
print(kind(trig.atan(h.tx)),         round(trig.atan(h.tx) >> None, 6))         # lerp 0.785398
print(kind(trig.atan2(h.tx, h.ty)),  round(trig.atan2(h.tx, h.ty) >> None, 6))  # lerp 1.570796
```

`degrees` and `radians` are a multiply by `180/pi` or `pi/180`;
literals fold everywhere.

```python
print(kind(trig.degrees(h.tx)), round(trig.degrees(h.tx) >> None, 4))  # lerp 57.2958
print(kind(trig.radians(h.tx)), round(trig.radians(h.tx) >> None, 6))  # lerp 0.017453
print(trig.sind(90), trig.atan2(1, 1), trig.degrees(math.pi))          # 1.0 0.7853981633974483 180.0
```

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `sind` / `cosd` | `sin` / `cos` | `eulerToQuat` (`outputQuatX` = sin(x/2), `outputQuatW` = cos(x/2), fed `2x`) |
| `tand` | `tan` | `sind / cosd` with divide-by-zero quieting |
| `asind` / `acosd` / `atand` | `asin` / `acos` / `atan` | an `angleBetween` triangle trick |
| `atan2d` / `atan2` | `atan2` | `atan(y / x)` plus `condition` quadrant fix-ups |
| `sin` / `cos` / `tan` / `asin` / `acos` / `atan` | the degree variant wrapped in `degrees` / `radians` | same |
| `degrees` / `radians` | `multiply` | `multiplyDivide` |

The legacy `sind` / `cosd` / `asind` / `acosd` paths need the
`quatNodes` plugin; it is loaded for you.

---

## 22. `matrix` — read a matrix

`decompose` returns the `decomposeMatrix` node's `.outputTranslate`;
its siblings (`.outputRotate`, `.outputScale`, `.outputShear`,
`.outputQuat`) are one attribute lookup away, because a `Plug` falls
back to a sibling attribute when it has no child of that name.

```python
drv = Node.create("transform", name="drv")
drv.t << (10, 0, 0)
drv.r << (0, 90, 0)
drv.s << (3, 1, 1)

dec = m.decompose(drv.matrix)
print(repr(dec), kind(dec))                               # Plug("decomposeMatrix1.outputTranslate") decomposeMatrix
print(repr(dec.outputRotate), dec.outputRotate >> None)   # Plug("decomposeMatrix1.outputRotate") [-0. 90.  0.]
print(repr(m.to_euler(drv.matrix, rotate_order=drv.ro)))  # Plug("decomposeMatrix2.outputRotate")
print(m.to_quaternion(drv.matrix) >> None)                # [0.         0.70710678 0.         0.70710678]
```

On 2024+ the one-channel extractors are single native nodes:

```python
for name in ("translation", "rotation", "scale_of"):
    out = getattr(m, name)(drv.matrix)
    print(f"{name:12s} {repr(out):32s} {kind(out):22s} {out >> None}")
# translation  Plug("translation1.output")      translationFromMatrix  [10.  0.  0.]
# rotation     Plug("rotation1.output")         rotationFromMatrix     [-0. 90.  0.]
# scale_of     Plug("scale_of1.output")         scaleFromMatrix        [3. 1. 1.]
```

`scale_of`, not `scale` — the name dodges `compose(scale=...)`.

Maya matrices are row-major: rows 0-2 are the basis vectors, row 3 is
the translation. `axis` gives a basis vector with its scale still in;
`row` / `column` give the raw 4-vectors.

```python
print(m.axis(drv.matrix, "x") >> None)                                                         # [ 0.  0. -3.] -- +X after a 90 about Y, times scale 3
print(m.axis(drv.matrix, 2) >> None)                                                           # [1. 0. 0.]
print(m.row(drv.matrix, 3) >> None)                                                            # [10.  0.  0.  1.] -- translation lives in row 3
print(m.column(drv.matrix, 3) >> None)                                                         # [0. 0. 0. 1.]    -- column 3 is the homogeneous column
print(kind(m.axis(drv.matrix, 0)), kind(m.row(drv.matrix, 0)), kind(m.column(drv.matrix, 0)))  # axisFromMatrix rowFromMatrix columnFromMatrix
```

`determinant` and `dist` (translation to translation) round it off:

```python
origin = Node.create("transform", name="origin")
print(kind(m.determinant(drv.matrix)), m.determinant(drv.matrix) >> None)                  # determinant 3.0
print(kind(m.dist(origin.matrix, drv.matrix)), m.dist(origin.matrix, drv.matrix) >> None)  # distanceBetween 10.0
```

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `decompose` / `to_euler` / `to_quaternion` | `decomposeMatrix` | same |
| `translation` / `rotation` / `scale_of` | `translationFromMatrix` / `rotationFromMatrix` / `scaleFromMatrix` | `decomposeMatrix` outputs |
| `axis` | `axisFromMatrix` | `vectorProduct` op 3 |
| `row` | `rowFromMatrix` | `axis` (rows 0-2) or `translation` (row 3), literal index only |
| `column` | `columnFromMatrix` | raises `RuntimeError` |
| `determinant` | `determinant` | expanded 3x3 from three `pointMatrixMult` |
| `dist` | `distanceBetween` on `inMatrix1` / `inMatrix2` | same |

---

## 23. `matrix` — build and transform

`compose` is a `composeMatrix`; `rotate=` takes a 3-channel euler or a
4-channel quaternion and routes it to the right input.

```python
built = m.compose(translate=drv.t, rotate=drv.r, scale=drv.s, rotate_order=drv.ro)
print(repr(built), kind(built), m.rotation(built) >> None)  # Plug("composeMatrix1.outputMatrix") composeMatrix [-0. 90.  0.]
print(kind(m.compose(rotate=to_quaternion(drv.r))))         # composeMatrix -- four channels go to inputQuat
```

`fourbyfour` fills rows from vectors (identity for anything omitted);
`aim` is an `aimMatrix` — an aim constraint as a matrix, and the only
vector-to-orientation primitive. Convert its output with `to_euler` /
`to_quaternion`.

```python
basis = m.fourbyfour(x=[0, 0, -1], z=[1, 0, 0], position=[5, 5, 5])
print(repr(basis), kind(basis), m.translation(basis) >> None)   # Plug("fourbyfour1.output") fourByFourMatrix [5. 5. 5.]

fwd = Node.create("transform", name="fwd")
fwd.t << (0, 0, -1)
orient = m.aim(fwd.t, [0, 1, 0])                  # aim_axis=X, up_axis=Y by default
print(repr(orient), kind(orient), to_euler(orient) >> None)     # Plug("matrix_aim1.outputMatrix") aimMatrix [-0. 90.  0.]
```

Arithmetic:

```python
print(kind(m.multiply(drv.matrix, drv.matrix)), m.translation(m.multiply(drv.matrix, drv.matrix)) >> None)  # multMatrix [ 10.   0. -30.]
print(kind(m.add(drv.matrix, drv.matrix)))                                                                  # addMatrix
print(kind(m.add(drv.matrix, drv.matrix, weights=[0.25, 0.75])))                                            # wtAddMatrix
inv = m.inverse(drv.matrix)
print(repr(inv), kind(inv), m.translation(inv) >> None)                             # Plug("inverseMatrix1.outputMatrix") inverseMatrix [ -0.  -0. -10.]
print(kind(m.transpose(drv.matrix)), m.column(m.transpose(drv.matrix), 3) >> None)  # transposeMatrix [10.  0.  0.  1.]
rigid = m.normalize(drv.matrix)
print(kind(rigid), m.scale_of(rigid) >> None, m.translation(rigid) >> None)   # composeMatrix [1. 1. 1.] [10.  0.  0.] -- scale and shear dropped
```

Moving a point through a matrix, with and without its translation:

```python
pnt = Node.create("transform", name="pnt")
pnt.t << (1, 0, 0)
print(kind(m.transform_point(pnt.t, drv.matrix)),  m.transform_point(pnt.t, drv.matrix) >> None)   # multiplyPointByMatrix [10.  0. -3.]
print(kind(m.transform_vector(pnt.t, drv.matrix)), m.transform_vector(pnt.t, drv.matrix) >> None)  # multiplyVectorByMatrix [ 0.  0. -3.]
print(kind(m.multiply(pnt.t, drv.matrix)))                                                         # multiplyPointByMatrix -- two args, one a vector: a point transform
```

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `compose` / `fourbyfour` / `aim` | `composeMatrix` / `fourByFourMatrix` / `aimMatrix` | same |
| `multiply` | `multMatrix`; vector x matrix → `multiplyPointByMatrix` | `multMatrix` / `pointMatrixMult` |
| `add` | `addMatrix`, or `wtAddMatrix` with `weights=` | same |
| `inverse` / `transpose` | `inverseMatrix` / `transposeMatrix` | same |
| `normalize` | `decomposeMatrix` → `composeMatrix` (rotate + translate only) | same |
| `transform_point` | `multiplyPointByMatrix` | `pointMatrixMult` |
| `transform_vector` | `multiplyVectorByMatrix` | `vectorProduct` op 3 |

---

## 24. `matrix` — blend

Four ways to get from one matrix to another. Pick by what you want
interpolated.

```python
rest = Node.create("transform", name="rest")      # identity

def trs(mtx):
    """(translate, rotate, scale) of a matrix plug, rounded for reading."""
    return tuple((fn(mtx) >> None).round(3) for fn in (m.translation, m.rotation, m.scale_of))


for name in ("lerp", "blend", "slerp"):
    out = getattr(m, name)(rest.matrix, drv.matrix, 0.5)
    print(f"{name:6s} {kind(out):13s}", *trs(out))
half = m.pow(drv.matrix, 0.5)
print(f"pow    {kind(half):13s}", *trs(half))
# lerp   wtAddMatrix   [5. 0. 0.] [ 0.    71.565  0.   ] [1.581 1.    0.632]   -- raw elements, not a transform
# blend  blendMatrix   [5. 0. 0.] [ 0. 45.  0.] [2. 1. 1.]
# slerp  composeMatrix [0. 0. 0.] [ 0. 45.  0.] [1. 1. 1.]
# pow    blendMatrix   [5. 0. 0.] [ 0. 45.  0.] [2. 1. 1.]
```

| Function | Interpolates | Builds | Use it for |
|---|---|---|---|
| `lerp(m0, m1, w)` | the 16 elements, `[1-w, w]` weights | `wtAddMatrix` | additive blends of matrices you know are compatible |
| `blend(m0, m1, w)` | translate and scale linearly, rotation by quaternion slerp, shear natively | `blendMatrix` | a full transform blend — the usual answer |
| `slerp(m0, m1, w)` | rotation **only**; returns a pure rotation matrix | `decomposeMatrix` → `quatSlerp` → `composeMatrix` | orientation blends |
| `pow(m, w)` | `blend(identity, m, w)` | `blendMatrix` with its `inputMatrix` left at identity | a fraction of a transform |

None of them clamp: `w < 0` and `w > 1` extrapolate. A list of weights is
one result per weight: `blend(m0, m1, [0.25, 0.5, 0.75])` is a `List` of
three.

---

## 25. `vector`

`X`, `Y`, `Z` are the unit axes as tuples. The products are the 2024+
`dotProduct` / `crossProduct` nodes unless you ask for `normalize=True`,
which only the legacy `vectorProduct` offers.

```python
ex = Node.create("transform", name="ex")
ey = Node.create("transform", name="ey")
ex.t << v.X
ey.t << v.Y
print(v.X, v.Y, v.Z)                                            # (1, 0, 0) (0, 1, 0) (0, 0, 1)

d = v.dot(ex.t, ey.t);   print(repr(d), kind(d), d >> None)      # Plug("dot1.output") dotProduct 0.0
c = v.cross(ex.t, ey.t); print(repr(c), kind(c), c >> None)      # Plug("cross1.output") crossProduct [0. 0. 1.]
print(repr(v.dot(ex.t, ey.t, normalize=True)), kind(v.dot(ex.t, ey.t, normalize=True)))    # Plug("dot2.outputX") vectorProduct
print(kind(v.triple_product(ex.t, ey.t, v.Z)), v.triple_product(ex.t, ey.t, v.Z) >> None)  # determinant 1.0
```

Length, unit and distance. A matrix given to `length` or `dist` means
its translation.

```python
leg = Node.create("transform", name="leg")
leg.t << (3, 4, 0)
print(kind(v.length(leg.t)),      v.length(leg.t) >> None)                # length 5.0
print(kind(v.normalize(leg.t)),   v.normalize(leg.t) >> None)             # normalize [0.6 0.8 0. ]
print(kind(v.dist(ex.t, leg.t)),  round(v.dist(ex.t, leg.t) >> None, 4))  # distanceBetween 4.4721
print(kind(v.length(drv.matrix)), v.length(drv.matrix) >> None)           # distanceBetween 10.0
print(v.length([3, 4, 0]))                                                # 5.0 -- literal folds
```

`angle` is radians, `angle_degrees` is the `atan2` node's own
`doubleAngle` output; `rotate` spins a vector by an euler.

```python
print(kind(v.angle(ex.t, ey.t)),         round(v.angle(ex.t, ey.t) >> None, 6))  # lerp 1.570796
print(kind(v.angle_degrees(ex.t, ey.t)), v.angle_degrees(ex.t, ey.t) >> None)    # atan2 90.0

spin = Node.create("transform", name="spin")
spin.r << (0, 0, 90)
print(kind(v.rotate(ex.t, spin.r)), v.rotate(ex.t, spin.r) >> None)   # rotateVector [0. 1. 0.]
```

`lerp` is linear, `slerp` walks the arc between the two vectors (and
blends their magnitudes), `elerp` is the geometric blend for scale.

```python
p0 = Node.create("transform", name="p0")
p1 = Node.create("transform", name="p1")
p1.t << (10, 20, 30)
out = v.lerp(p0.t, p1.t, 0.25)
print(repr(out), kind(out), out >> None)                                     # Plug("lerp_out1.value") network [2.5 5.  7.5]
print(kind(v.lerp(p0.tx, p1.tx, 0.25)), v.lerp(p0.tx, p1.tx, 0.25) >> None)  # lerp 2.5 -- scalars get the native node
print(v.slerp([0, 0, 1], [1, 0, 0], 0.5) >> None)                            # [0.70710677 0.         0.70710677] -- on the arc, not the chord

p0.tx << 2.0
p1.tx << 8.0
print(kind(v.elerp(p0.tx, p1.tx, 0.5)), round(v.elerp(p0.tx, p1.tx, 0.5) >> None, 6))  # multiply 4.0
print(v.lerp(0.0, 10.0, 0.5), round(v.elerp(2.0, 8.0, 0.5), 6))                        # 5.0 4.0 -- literals fold
```

`slerp` never takes the antipodal shortcut a quaternion would past 90
degrees, and falls back to `lerp` when the inputs are parallel or
opposite, so the result is always finite.

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `dot` / `cross` | `dotProduct` / `crossProduct` | `vectorProduct` op 1 / 2 (also for `normalize=True`) |
| `length` | `length` | `distanceBetween` (always, for a matrix) |
| `normalize` | `normalize` | `v / length(v)` with divide-by-zero quieting |
| `dist` | `distanceBetween` | same |
| `angle` / `angle_degrees` | `atan2(|a x b|, a . b)` through the nodes above | same |
| `rotate` | `rotateVector` | `composeMatrix` + `vectorProduct` op 3 |
| `triple_product` | `fourByFourMatrix` + `determinant` | expanded 3x3 |
| `lerp` | `lerp` for scalars; per-channel `blendWeighted` + a `network` gather for vectors | `blendWeighted` |
| `slerp` | `angleBetween` + `sin` + `condition` | same |
| `elerp` | `a ** (1-w) * b ** w` | same |

---

## 26. `quaternion`

The `quat*` nodes come from the `quatNodes` plugin on every Maya
version; the module loads it for you. Quaternions are `(x, y, z, w)`,
scalar last.

```python
qa = to_quaternion(p0.r)    # identity -- p0 is unrotated
qb = to_quaternion(spin.r)  # 90 degrees about Z
print(repr(qb), kind(qb), (qb >> None).round(4))    # Plug("eulerToQuat3.outputQuat") eulerToQuat [0.     0.     0.7071 0.7071]

for name in ("add", "multiply", "subtract"):
    out = getattr(q, name)(qb, qb)
    print(f"{name:9s} {repr(out):30s} {kind(out)}")
# add       Plug("quatAdd1.outputQuat")    quatAdd
# multiply  Plug("quatProd1.outputQuat")   quatProd
# subtract  Plug("quatSub1.outputQuat")    quatSub
print(to_euler(q.multiply(qb, qb)) >> None)     # [  0.  -0. 180.] -- two 90s

for name in ("negate", "normalize", "inverse", "conjugate"):
    out = getattr(q, name)(qb)
    print(f"{name:10s} {kind(out):14s} {(out >> None).round(4)}")
# negate     quatNegate     [-0.     -0.     -0.7071 -0.7071]
# normalize  quatNormalize  [0.     0.     0.7071 0.7071]
# inverse    quatInvert     [-0.     -0.     -0.7071  0.7071]
# conjugate  quatConjugate  [-0.     -0.     -0.7071  0.7071]
```

The shortest-arc angle between two quaternions, and the conversions
out:

```python
print(kind(q.angle(qa, qb)), round(q.angle(qa, qb) >> None, 6))                      # lerp 1.570796
print(kind(q.angle_degrees(qa, qb)), q.angle_degrees(qa, qb) >> None)                # lerp 90.0
print(repr(q.to_euler(qb, rotate_order=3)), q.to_euler(qb, rotate_order=3) >> None)  # Plug("quatToEuler2.outputRotate") [ 0.  0. 90.]
print(kind(q.to_matrix(qb)), m.rotation(q.to_matrix(qb)) >> None)                    # composeMatrix [ 0. -0. 90.]
print(kind(q.to_vector(qb)), (q.to_vector(qb) >> None).round(4))                     # network [0.     0.     0.7071]
```

`slerp` is a `quatSlerp`; `pow` is the same node slerping from identity,
so it is the true power of a unit quaternion and extrapolates.

```python
print(kind(q.slerp(qa, qb, 0.5)), to_euler(q.slerp(qa, qb, 0.5)) >> None)  # quatSlerp [ 0. -0. 45.]
print(kind(q.pow(qb, 0.5)), to_euler(q.pow(qb, 0.5)) >> None)              # quatSlerp [ 0. -0. 45.]
print(to_euler(q.pow(qb, 2.0)) >> None)                                    # [  0.  -0. 180.]
```

Axis-angle both ways. The angle plug is a `doubleAngle`, so a literal
or a unitless plug is read in the scene's angle unit — degrees by
default: pass `90`, not `math.pi / 2`, or feed it an angle plug and the
units take care of themselves.

```python
ax = q.from_axis_angle([0, 0, 1], 90)
print(repr(ax), kind(ax), (ax >> None).round(4))   # Plug("from_axis_angle1.outputQuat") axisAngleToQuat [0.     0.     0.7071 0.7071]

axis_plug, angle_plug = q.to_axis_angle(qb)     # a 2-tuple of plugs
print(repr(axis_plug), repr(angle_plug))      # Plug("to_axis_angle1.outputAxis") Plug("to_axis_angle1.outputAngle")
print(axis_plug >> None, angle_plug >> None)  # [0. 0. 1.] 90.0
```

---

## 27. `euler`

Rotate orders are Maya's: `xyz=0 yzx=1 zxy=2 xzy=3 yxz=4 zyx=5`. Every
`rotate_order` argument (and `reorder`'s two) takes the name, the number or
a plug (`tilt.ro`), and a name and its number are the same call. Names match
the way an enum plug matches its field names (section 2): case, outer spaces,
`_` and a `-` between letters are ignored, so `"XYZ"`, `" xyz"` and `"x_y_z"`
are all 0, in `rotate_order="XYZ"` and in `tilt.ro << "XYZ"` alike. Any other
string (`"xy"`) is a `TypeError` before anything is built. `reorder` needs
**both** orders, positionally; it goes through quaternion space, so what
comes back is a `quatToEuler`.

```python
tilt = Node.create("transform", name="tilt")
tilt.r << (30, 45, 60)
zyx = e.reorder(tilt.r, "xyz", "zyx")
print(repr(zyx), kind(zyx), (zyx >> None).round(3))                       # Plug("quatToEuler6.outputRotate") quatToEuler [-24.597  47.663  58.334]
print(e.reorder(tilt.r, 0, 5).equals(zyx), e.reorder(zyx, 5, 0) >> None)  # True [30. 45. 60.] -- the numbers are the same call; a round trip
print(e.reorder(tilt.r, "XYZ", "ZYX").equals(zyx))                        # True -- names ignore case, as on a plug
try:
    e.reorder(tilt.r, "xy", "zyx")
except TypeError as err:
    print(str(err).split(";")[0])  # rig.euler.reorder() argument 'rotate_order0': 'xy' is not a rotate order
tilt.ro << "zxy"
print(tilt.ro >> None)             # 2
tilt.ro << "XYZ"                   # the same loose match
print(tilt.ro >> None)                                                                           # 0

print(kind(e.to_matrix(tilt.r, rotate_order=tilt.ro)), m.rotation(e.to_matrix(tilt.r)) >> None)  # composeMatrix [30. 45. 60.]
print(kind(e.to_quaternion(spin.r)), (e.to_quaternion(spin.r) >> None).round(4))                 # eulerToQuat [0.     0.     0.7071 0.7071]
print(kind(e.slerp(p0.r, spin.r, 0.5)), e.slerp(p0.r, spin.r, 0.5) >> None)                      # quatToEuler [ 0. -0. 45.] -- shortest arc, XYZ out
```

There is no `euler.to_euler`: the module converts *from* eulers. To
land somewhere as an euler, call `to_euler` on a quaternion or a matrix.

---

## 28. `interpolate`

`sequence(x, xp, yp)` samples a piecewise curve: `searchsorted` picks
the segment, `choice` nodes pull its ends, and `method` (default
`rig.lerp`, any callable; a name such as `"lerp"` is a `TypeError` before
anything is built) blends them. `xp` is a list of scalars, `yp` a list of
scalars or of vectors. Past either end the end segment keeps going
(`ends="extrapolate"`, the default); `ends="hold"` keeps the end values,
as `numpy.interp` does, and a plug for `ends` holds while it is non-zero,
so the mode can switch live (`ends=ctrl.holdEnds`).

```python
xs = Node.create("transform", name="xs")
xs.tx << 2.5
knots = [0.0, 1.0, 2.0, 3.0]
seq   = ip.sequence(xs.tx, knots, [10.0, 20.0, 30.0, 40.0])
print(repr(seq), kind(seq), seq >> None)                                                    # Plug("lerp6.output") lerp 35.0
print(round(ip.sequence(xs.tx, knots, [10.0, 20.0, 30.0, 40.0], method=elerp) >> None, 4))  # 34.641 -- geometric mean of 30 and 40

eased = ip.sequence(xs.tx, knots, [10.0, 20.0, 30.0, 40.0],
                    method=lambda y0, y1, weight: lerp(y0, y1, tw.in_out_quad(weight)))
xs.tx << 2.25
print(eased >> None)                          # 31.25 -- in_out_quad(0.25) is 0.125
xs.tx << 5.0
print(seq >> None)                            # 60.0 -- extrapolated past the last knot
held = ip.sequence(xs.tx, knots, [10.0, 20.0, 30.0, 40.0], ends="hold")
print(held >> None)                           # 40.0 -- held at the last knot, as numpy.interp does
```

`interp(x, xp, fp, left=None, right=None, period=None)` (also
`rig.interp`) is `numpy.interp`: the same signature and the same
semantics. Beyond the ends it holds `fp[0]` / `fp[-1]`, or `left` /
`right` when given, and `period` wraps `x` and `xp`. Numbers fold to
numpy's own result; plugs build `sequence(..., ends="hold")`, with a
`choice` per `left` / `right` (a `choice` keeps doubles). The values are
scalars, as numpy's are; vectors go through `sequence`. A list of `x`
gives one value per `x`.

```python
print(ip.interp(2.5, [1, 2, 3], [3, 2, 0]))                          # 1.0 -- numbers fold to numpy's result
xs.tx << 7.0
print(ip.interp(xs.tx, [1, 2, 3], [3, 2, 0]) >> None)                        # 0.0 -- held at fp[-1]
print(ip.interp(xs.tx, [1, 2, 3], [3, 2, 0], right=-1.0) >> None)            # -1.0
print(ip.interp(-185.0, [190, -190, 350, -350], [5, 10, 3, 4], period=360))  # 8.75 -- numpy's period example
```

`method` is any callable with the shape `method(y0, y1, weight=w)`:
`rig.slerp` for rotations, `rig.elerp` for scale, or a lambda that
runs the weight through a `tween` first.

`smoothstep` / `smootherstep` take the two edges and the sample
position as `weight`, as GLSL's `smoothstep(edge0, edge1, x)` does, and
return the 0-1 value; `normalize=True` remaps it into the edges' range.
Literals, scalar plugs and vector plugs give the same answer.
`inverse_lerp` is the `t` that `lerp` would need.

```python
wt = Node.create("transform", name="wt")
wt.tx << 0.25
print(kind(ip.smoothstep(0.0, 1.0, weight=wt.tx)),   ip.smoothstep(0.0, 1.0, weight=wt.tx) >> None)    # smoothStep 0.15625
print(kind(ip.smootherstep(0.0, 1.0, weight=wt.tx)), ip.smootherstep(0.0, 1.0, weight=wt.tx) >> None)  # multiply 0.103515625
print(ip.smoothstep(0.0, 1.0, weight=0.25),          ip.smootherstep(0.0, 1.0, weight=0.25))           # 0.15625 0.103515625 -- literals fold

wt.tx << 12.5
print(ip.smoothstep(10.0, 20.0, weight=wt.tx) >> None, ip.smoothstep(10.0, 20.0, weight=wt.tx, normalize=True) >> None)   # 0.15625 11.5625

wt.tx << 2.5
print(kind(ip.inverse_lerp(0.0, 10.0, wt.tx)), ip.inverse_lerp(0.0, 10.0, wt.tx) >> None)   # inverseLerp 0.25
```

| Function | Maya 2024+ | Older Maya |
|---|---|---|
| `sequence` | `condition` ladder + `choice` + `method` (+ `clampRange` for `ends="hold"`) | same |
| `interp` | `sequence` with `ends="hold"`, + a `choice` per `left` / `right` | same |
| `smoothstep` | `smoothStep` when all inputs are scalar | `clamp` + arithmetic (also for vector inputs on any version) |
| `smootherstep` | `clamp` + arithmetic | same |
| `inverse_lerp` | `inverseLerp` when all inputs are scalar | `(x - a) / (b - a)` |

---

## 29. `tween`

42 easing curves. Each takes one normalised `t` and returns the eased
plug.

| Family | Curves |
|---|---|
| linear | `in_linear` `out_linear` |
| quadratic `t^2` | `in_quad` `out_quad` `in_out_quad` `out_in_quad` |
| cubic `t^3` | `in_cubic` `out_cubic` `in_out_cubic` `out_in_cubic` |
| quartic `t^4` | `in_quart` `out_quart` `in_out_quart` `out_in_quart` |
| quintic `t^5` | `in_quint` `out_quint` `in_out_quint` `out_in_quint` |
| sinusoidal | `in_sine` `out_sine` `in_out_sine` `out_in_sine` |
| exponential `2^t` | `in_expo` `out_expo` `in_out_expo` `out_in_expo` |
| circular | `in_circ` `out_circ` `in_out_circ` `out_in_circ` |
| elastic (decaying sine) | `in_elastic` `out_elastic` `in_out_elastic` `out_in_elastic` |
| back (overshooting cubic) | `in_back` `out_back` `in_out_back` `out_in_back` |
| bounce | `in_bounce` `out_bounce` `in_out_bounce` `out_in_bounce` |

`in_*` accelerates from rest, `out_*` decelerates to rest, `in_out_*`
does both around the midpoint and `out_in_*` is its mirror.

```python
tt = Node.create("transform", name="tt")
tt.tx << 0.5

built = {name: getattr(tw, name)(tt.tx) for name in tw.__all__}
print(len(built), all(isinstance(plug, Plug) for plug in built.values()))   # 42 True

for name in ("in_quad", "out_quad", "in_out_quad", "out_in_quad"):
    print(f"{name:12s} {repr(built[name]):34s} {kind(built[name]):10s} {built[name] >> None}")
# in_quad      Plug("pow4.output")                power      0.25
# out_quad     Plug("mul17.output")               multiply   0.75
# in_out_quad  Plug("condition17.outColorR")      condition  0.5
# out_in_quad  Plug("in_out_quad1_condition2.outColorR") condition  0.5

families = ("linear", "quad", "cubic", "quart", "quint", "sine", "expo", "circ", "elastic", "back", "bounce")
print({fam: round(built["in_" + fam] >> None, 4) for fam in families})
# {'linear': 0.5, 'quad': 0.25, 'cubic': 0.125, 'quart': 0.0625, 'quint': 0.0312, 'sine': 0.2929,
#  'expo': 0.0312, 'circ': 0.134, 'elastic': -0.0156, 'back': -0.0877, 'bounce': 0.2344}
```

Nothing is clamped: `t` outside `[0, 1]` extrapolates, which is what
anticipation and follow-through want from `back` and `elastic`. Clamp
the input yourself when you want a hold. A number folds, as everywhere
in rig: the curve's value, and nothing built.

```python
tt.tx << 1.2
print(round(built["in_back"] >> None, 4), built["in_quad"] >> None)  # 2.2181 1.44
print(tw.in_quad(f.clamp(tt.tx, 0, 1)) >> None)                      # 1.0
print(tw.in_quad(0.5), round(tw.in_back(1.2), 4))                    # 0.25 2.2181 -- numbers in, numbers out
```

Every tween is built from `functions` and `trigonometry`, so the node
mix is `power` / `multiply` / `sum` / `sin` / `cos` / `condition` on
2024+ and the `multiplyDivide` / `plusMinusAverage` equivalents before.

---

## 30. `random`

A linear congruential generator as a self-feeding cycle in the DG.
`value()` is a scalar in `[0, 1)` that re-rolls every frame (its
default trigger is `frame()`) or whenever the `trigger` plug you pass
changes. An explicit `seed` memoises the call; no seed means a fresh,
independent stream every call.

```python
cmds.currentTime(1)
rnd = r.value(seed=42)
print(repr(rnd), kind(rnd))               # Plug("div12.output") divide
print(0.0 <= (rnd >> None) < 1.0)         # True
print(str(r.value(seed=42)) == str(rnd))  # True  -- explicit seed: one network
print(str(r.value()) == str(r.value()))   # False -- no seed: a new stream each call

samples = []
for frame in (2, 3, 4):
    cmds.currentTime(frame)
    samples.append(rnd >> None)
print(len(set(samples)))                          # 3 -- a new value per frame

trg    = Node.create("transform", name="trg")
seeded = r.value(trigger=trg.tx, seed=7)
before = seeded >> None
trg.tx << 1.0
print(before != (seeded >> None))                 # True -- re-rolls when the trigger changes
```

`uniform` / `randint` remap it; the `3D` variants run three independent
LCGs, one per channel, and take a **three-element** `seed`, or none
(three fresh seeds). Any other `seed` is a `TypeError` before anything is
made.

```python
cmds.currentTime(1)
u  = r.uniform(5, 15, seed=42)
i  = r.randint(1, 10, seed=42)
v3 = r.value3D(seed=[1, 2, 3])
u3 = r.uniform3D([0, 0, 0], [10, 10, 10], seed=[1, 2, 3])
i3 = r.randint3D([0, 0, 0], [10, 10, 10], seed=[1, 2, 3])

print(repr(u),  kind(u),  5 <= (u >> None) < 15)          # Plug("add33.output") sum True
print(repr(i),  kind(i),  float(i >> None).is_integer())  # Plug("constant9.value") network True
print(repr(v3), kind(v3), (v3 >> None).shape)             # Plug("constant10.value") network (3,)
print(repr(u3), kind(u3), (u3 >> None).shape)             # Plug("add34.output3D") plusMinusAverage (3,)
print(repr(i3), kind(i3), (i3 >> None).dtype)             # Plug("constant11.value") network int32
```

The cycle is intentional and evaluates correctly, but Maya will print
its usual cycle warning when a scene holding one loads;
`cmds.cycleCheck(e=False)` silences it. The stdlib `random` is
untouched — this module is only ever `rig.random`.

---

## 31. The cross-type verbs at `rig.*`

Twelve verbs classify their first argument (scalar, vector, matrix,
quaternion, euler) and call the matching per-type function from the
sections above. Use them when the operand type is not fixed at the call
site; call `matrix.slerp` / `vector.lerp` / … directly when it is.

| Verb | scalar | vector | matrix | quaternion | euler |
|---|---|---|---|---|---|
| `dist` | — | `distanceBetween` | `distanceBetween` | — | — |
| `lerp` | `lerp` | `blendWeighted` + gather | `wtAddMatrix` | rejected | rejected |
| `slerp` | — | arc network | `composeMatrix` (rotation only) | `quatSlerp` | `quatToEuler` |
| `blend` | — | — | `blendMatrix` | — | — |
| `elerp` | `power` / `multiply` | `power` / `multiply` | — | rejected | rejected |
| `normalize` | — | `normalize` | `composeMatrix` (orthonormalise) | `quatNormalize` | — |
| `inverse` | — | — | `inverseMatrix` | `quatInvert` | — |
| `angle` / `angle_degrees` | — | radians / degrees | — | radians / degrees | — |
| `to_euler` | — | — | `decomposeMatrix` | `quatToEuler` | — |
| `to_quaternion` | — | — | `decomposeMatrix` | — | `eulerToQuat` |
| `to_matrix` | — | rejected, use `matrix.aim` | — | `composeMatrix` | `composeMatrix` |

A dash is a `TypeError`; the rejected cells raise one with a hint.
`dist(vector, matrix)` mixes types inside one `distanceBetween`.

```python
print(kind(dist(p0.t, p1.t)), kind(dist(p0.matrix, p1.matrix)), kind(dist(p0.t, p1.matrix)))                          # distanceBetween distanceBetween distanceBetween
print(kind(lerp(p0.tx, p1.tx)), kind(lerp(p0.t, p1.t)), kind(lerp(p0.matrix, p1.matrix)))                             # lerp network wtAddMatrix
print(kind(slerp(p0.t, p1.t)), kind(slerp(qa, qb)), kind(slerp(p0.r, spin.r)), kind(slerp(rest.matrix, drv.matrix)))  # condition quatSlerp quatToEuler composeMatrix
print(kind(blend(rest.matrix, drv.matrix)), kind(elerp(p0.tx, p1.tx)))                                                # blendMatrix multiply
print(kind(normalize(leg.t)), kind(normalize(qb)), kind(normalize(drv.matrix)))                                       # normalize quatNormalize composeMatrix
print(kind(inverse(drv.matrix)), kind(inverse(qb)))                                                                   # inverseMatrix quatInvert
print(kind(angle(ex.t, ey.t)), kind(angle_degrees(ex.t, ey.t)), kind(angle(qa, qb)), kind(angle_degrees(qa, qb)))     # lerp atan2 lerp lerp
print(repr(to_euler(qb)),          repr(to_euler(drv.matrix)))                                                        # Plug("quatToEuler10.outputRotate") Plug("decomposeMatrix1.outputRotate")
print(repr(to_quaternion(spin.r)), repr(to_quaternion(drv.matrix)))                                                   # Plug("eulerToQuat3.outputQuat") Plug("decomposeMatrix1.outputQuat")
print(repr(to_matrix(spin.r)),     repr(to_matrix(qb)))                                                               # Plug("composeMatrix9.outputMatrix") Plug("composeMatrix5.outputMatrix")
```

`slerp` on a matrix is orientation only; `blend` is the full
transform. `lerp` and `elerp` refuse rotations on purpose:

```python
for call in (lambda: lerp(qa, qb), lambda: to_matrix(p0.t), lambda: dist(1.0, 2.0), lambda: blend(p0.t, p1.t)):
    try:
        call()
    except TypeError as err:
        print(err)
# lerp() does not support quaternion operands; use slerp() for rotations
# to_matrix() does not support vector operands; build an orientation from aim/up vectors with matrix.aim()
# dist() does not support scalar operands
# blend() does not support vector operands
```

A `List` operand, or a plain list of vectors, is classified by its first
element and broadcast:

```python
out = lerp(List([p0.t, p1.t]), List([p1.t, p0.t]), weight=0.5)
print(repr(out), len(out))                                # List([Plug("lerp_out2.value"), Plug("lerp_out3.value")]) 2
print(len(lerp([p0.t, p1.t], [p1.t, p0.t], weight=0.5)))  # 2  -- the same two rows
```

---

## 32. The membership grammar

Everything below builds its own geometry; `make()` returns a `maya.cmds`
creator's transform as a node, `members()` reads a shading engine's
membership the way `cmds.sets` prints it.

```python
cmds.file(new=True, force=True)

from rig import Components, Default, Tag, Layer, container, lock, NodeNotFoundError
from rig.nodetypes import DisplayLayer, ShadingEngine
from rig.nodetypes import Blinn, Lambert, Phong, Material
from rig.bridges import nodes as rn


def make(command, name, **kwargs):
    """Run a maya.cmds creator and return its transform node."""
    return Node(command(name=name, **kwargs)[0])


def members(engine):
    """A shading engine's membership, as cmds.sets prints it."""
    return cmds.sets(str(engine), query=True) or []


sph = make(cmds.polySphere, "sph")      # a polySphere ships no procedural tags: safe for every example
print(sph, sph.f.get_count(), sph.vtx)  # sph 400 sphShape.controlPoints
```

Three kinds of collection ship: component tags (`Tag`, which live on a
geometry node), display layers (`Layer`, the `DisplayLayer` node class)
and materials (`Blinn`, `Lambert`, ..., the shader node classes of
`rig.nodetypes`; a `ShadingEngine` node names one engine exactly; `Default()`,
in `rig.membership`, is `initialShadingGroup`'s). A layer or a
material is a node, and is named, defined or created like any other
(section 1): `Blinn("red")` refers to an existing blinn and never creates
one, `Blinn.define("red", color=...)` finds or makes it,
`Blinn.create(name="red")` makes a new one. A tag is a declaration, like
an attribute spec: `Tag("cap")` is a value that finds or makes the tag on
the node it is applied to. Every kind uses the same spellings:

| Verb | Spelling | `Tag` | Material (`red = Blinn.define("red")`) | Layer (`L = Layer.define("L")`) |
|---|---|---|---|---|
| add | `x << c` | members into the tag (made with them when missing); a **node** on the left makes the tag itself, empty | move into the material's shading engine (exclusive) | move the node into the layer (exclusive) |
| remove these | `c.remove(x)`, shorthand `x << -c` | out of the tag, which stays; `.remove` takes members only (a node is a `TypeError` naming `.delete(node)`), while `node << -Tag('x')` deletes the tag | leave the engine: those faces are in **no** engine (green) | back to `defaultLayer` |
| purge | `x << Kind()` | out of every editable tag of that category; a node on the left deletes every editable tag | out of every engine (green); `Default()` reverts | `defaultLayer` |
| yes / no | `x in c`, `x not in c` | every member of `x` is in the tag | every face of `x` wears it | the node is in it |
| ids | `x >> c` | ndarray of the ids of `x` in the tag, in its own category; a node reads the whole tag | ndarray of the face ids of `x` wearing it; all faces when object-level | refused: a layer has no ids (ask with `in`) |
| enumerate | `x >> Kind()` == `Kind.of(x)` | `[Tag('a'), ...]` holding `x` | `[Blinn("red"), ...]` typed by the live node type | `DisplayLayer("L")` or `None` (`Layer.of` gives `[]` / `[DisplayLayer("L")]`) |
| methods | | `.remove(x)` `.set(members)` `.clear(node)` `.rename(node, new)` `.delete(node)` | `.remove(x)` `.rename(new)` `.delete()` `.astype(Phong)` `.get_engine()` (an engine: `sg.remove(x)`) | `.remove(x)` `.clear()` `.rename(new)` `.delete()` |

`Kind()` is the class called with no name: `Tag()`, `Material()` (every
material; `Blinn()` every blinn), `Layer()`. `c.remove(x)` is the method of
the removal, and `x << -c` its shorthand: the same writes, the same
refusals before any write, one undo step, and both return `x` (as every
membership `<<` returns its left-hand side). The method also takes a plain
list (`red.remove([a, b])`), which cannot sit on the left of `<<`. `-c` is
the removal token of `c`. A token is no node: it has no attributes, and its
methods are the protocol the operators call, `token.inject(x)` (`x <<
token`), `token.query(x)` (`x >> token`) and `token.contains(x)` (`x in
token`): write the operators (`(-red).remove(x)` is an `AttributeError`). Its name is
`str(token)` (`str(-red)` is `"red"`; the repr shows it too). `Tag("cap")`
is a value, so `Tag("cap").name` is its name. `Tag("cap").remove(x)` takes
members only: a node there is a `TypeError` naming `Tag("cap").delete(node)`,
which deletes the tag (`node << -Tag("cap")` still does too).

Three rules hold for every kind. `<<` returns what the next `<<` should
target: an attribute spec returns the new plug (a value goes next), a
membership `<<` returns the **left-hand side** unchanged, so kinds chain. A
name on the right never creates: `Blinn("blue")` or `Layer("nope")` raises
`NodeNotFoundError` when it is missing, before `<<`, `>>` or `in` runs, so
a query or a removal never makes what it asks about. And membership takes
nodes and components: an **attribute plug on the left** of `<<` or `>>` is
a `TypeError` naming the node-left form, while in `in` a plug stands for
its node; component plugs (`sph.vtx[:3]`) are members.

```python
faces  = sph.f[:3]
red    = Blinn.define("red")                # found, or made now: red, redSG, materialInfo
geo    = Layer.define("geometry")           # DisplayLayer("geometry")
result = faces << Tag("lid") << Tag("rim")  # every membership << returns the LHS
print(result is faces)                                      # True
print(sph >> Tag("lid"))                                    # [0 1 2] -- a query is a plain value, like plug >> None
print(sph >> Tag())                                         # [Tag('lid'), Tag('rim')]

print(sph << red << geo is sph)                             # True -- a node on the left: its shapes wear red, it sits in 'geometry'
print(sph in red, faces in red, sph in geo, sph.tx in geo)  # True True True True
print((sph >> red).size, sph >> Layer(), Material.of(sph))  # 400 geometry [Blinn("red")]
```

The removal, the method first, then its shorthand:

```python
print(red.remove(sph.f[:2]))  # Components("|sph|sphShape.f[0:1]") -- returns the left-hand side, as << does
print(sph.f[:4] >> red)       # [2 3]
sph.f[2] << -red                                # the shorthand: the same removal
print(sph.f[:4] >> red)                         # [3]
```

A missing layer or material raises at the reference, naming the `define`
that makes it; a missing tag holds nothing, so `in` is `False` and `>>`
reads no ids, with the node or its components on the left. The refusals
write nothing.

```python
for bad in (
    lambda: sph << Blinn("blue"),               # no such blinn: a reference never creates
    lambda: sph in Layer("nope"),
    lambda: sph.tx << red,                      # an attribute plug on the left
    lambda: sph >> geo,                         # a layer has no ids
):
    try:
        bad()
    except (NodeNotFoundError, TypeError) as err:
        print(str(err)[:58])
# no blinn named 'blue'; Blinn.define('blue') finds or makes
# no displayLayer named 'nope'; DisplayLayer.define('nope')
# 'sph.translateX' is a plug; membership takes the node: sph
# a layer holds whole objects and has no ids; ask with sph i

print(sph in Tag("nope"), sph.vtx[:3] >> Tag("nope"), sph >> Tag("nope"))   # False [] []
```

The rejected spellings are `TypeError`s that write nothing: members never
ride on the right, `-Kind()` is a double negative, `~c` is unassigned,
`Kind(None)` is refused (a failed lookup must never mean every
collection: `Material()` is the purge), and `<< None` is never a clear (on
a plug it disconnects).

```python
for bad in (
    lambda: Tag("xx", [0, 1, 2]),               # members belong on the left
    lambda: -Material(),                        # double negative
    lambda: ~red,                               # unassigned
    lambda: sph << Blinn(None),                 # None names no material
    lambda: sph.f[:2] << Tag("zz") << None,     # the first << ran; '<< None' refuses
):
    try:
        bad()
    except TypeError as err:
        print(type(err).__name__)
```

---

## 33. Components as members

Section 10 covers the `Components` carrier itself (`get_indices()`,
`get_count()`, `get_names()`, `>> None`, the explicit constructor). On the left of a membership
operator the bare handle means the whole kind: `sph.f` is every face, and
`sph.vtx`, the bare `controlPoints` multi, means **all points** at no cost,
while `sph.vtx[:3]` is a `List` of element plugs. Surfaces index as
`srf.cv[u, v]`, lattices as `lat.pt[s, t, u]`.

```python
print(sph.f, sph.f.is_all(), sph.f[:3])  # Components("|sph|sphShape.f[*]") True Components("|sph|sphShape.f[0:2]")
print(repr(sph.vtx), len(sph.vtx[:3]))   # Plug("sphShape.controlPoints") 3
```

`Components` has no `__len__` and no `__iter__` on purpose: a `List`
keeps it as one opaque element and broadcasts it as a scalar, so a list of
selections pairs with a list of collections.

```python
List([sph.f[:2], sph.f[2:4]]) << [Tag("aa"), Tag("bb")]
print(sph >> Tag("aa"), sph >> Tag("bb"))       # [0 1] [2 3]
```

---

## 34. Tag

A tag lives on one geometry node — its injection node: the shape, or the
Orig once a deformer exists — and holds **one category** (vertices / CVs /
lattice points, edges, or faces). Deformers read tags by name through
`input[i].componentTagExpression`; Maya 2025 creates no deformer sets.

```python
cmds.file(new=True, force=True)
sph = make(cmds.polySphere, "sph")

sph.vtx[:8]   << Tag("cap")  # created WITH vtx[0:7] at the injection node (the shape here)
sph.vtx[3:10] << Tag("cap")  # add is a union
print(sph >> Tag("cap"))                        # [0 1 2 3 4 5 6 7 8 9]
sph << Tag("empty")                             # node on the left: the tag itself, created empty
print(sph >> Tag("empty"))                      # []
sph.f[:3] << Tag("lid")                      # a face tag; sph.e[[0, 4]] << Tag('ed') makes an edge tag
print(sph >> Tag("lid"))                        # [0 1 2]   ids in the tag's own category
sph.vtx << Tag("allv")                     # the bare handle is every vertex
print(len(sph >> Tag("allv")))                  # 382
```

One category per tag: Maya reads a tag as one component type, the first
one stored, so faces into a vertex tag that holds vertices is a
`TypeError` (raw Maya returns `False` silently). A query answers by
contents: faces are simply not in a vertex tag. `.set()` replaces the
contents and may flip the category.

```python
try:
    sph.f[:2] << Tag("cap")
except TypeError as err:
    print("vertex tag" in str(err))             # True
print(sph.f[:2] in Tag("cap"), sph.f[:2] >> Tag("cap"))   # False []
Tag("cap").set(sph.f[:2])                       # replace: 'cap' is a face tag now
print(sph >> Tag("cap"))                        # [0 1]
Tag("cap").set(sph.vtx[:8])                     # and back
```

A name follows Maya's rule (the one `add_tag` checks): at least
two characters, letters, digits and `_`, starting with a letter or `_`,
with single `.` or `:` between characters. A name Maya stores otherwise is
the tag Maya stores: the ends trimmed, a space inside made `_`.

```python
sph.vtx[:2] << Tag("lid rim")                   # the tag 'lid_rim'
print(sph >> Tag("lid_rim"), Tag(" lid rim ") == Tag("lid_rim"))   # [0 1] True
Tag("lid_rim").delete(sph)                      # delete the tag (sph << -Tag("lid_rim") too)
try:
    Tag("a:")                                   # ValueError: Maya refuses it ('b', '1a', 'a-b', 'a..b' too)
except ValueError as err:
    print("Maya takes" in str(err))             # True
```

Remove members, empty, delete, purge. An empty tag is a legal state (it
deforms nothing and silences a deformer's "Missing componentTags").

```python
Tag("cap").remove(sph.vtx[:1])                  # remove these; the tag survives
sph.vtx[1] << -Tag("cap")                       # the shorthand of the same removal
print(sph >> Tag("cap"))                        # [2 3 4 5 6 7]
Tag("cap").remove(sph.vtx)                      # empty it
print((sph >> Tag("cap")).shape)                # (0,)
Tag("empty").delete(sph)                        # delete the tag; Tag("empty").remove(sph) is a TypeError: members only

sph.vtx[:4]  << Tag("aa")
sph.vtx[2:6] << Tag("bb")
sph.vtx[:3]  << Tag()                           # out of every editable VERTEX tag; the face tag is untouched
print(sph >> Tag("aa"), sph >> Tag("bb"), sph >> Tag("lid"))   # [3] [3 4 5] [0 1 2]
sph << Tag()                           # delete every editable tag on the node
print(Tag.of(sph))                              # []
```

Queries return plain arrays: the ids of the LHS that are in the tag, in
the tag's own category; `in` is `True` when every one of them is.
`>> Tag()` is `Tag.of`, the tags holding the LHS. The ids go back in
through the handle by fancy indexing.

```python
sph.vtx[:8] << Tag("cap")
sph.f[:3]   << Tag("lid")
print(sph.vtx[4:12] >> Tag("cap"))                                 # [4 5 6 7]
print(sph.vtx[[7, 0, 9]] >> Tag("cap"))                            # [0 7]
print(sph.vtx[:8] in Tag("cap"), sph.vtx[:9] in Tag("cap"))        # True False
print(sph >> Tag())                                                # [Tag('cap'), Tag('lid')]   == Tag.of(sph)
print(sph.vtx[3] >> Tag(), Tag.of(sph.f[1]), Tag.of(sph.vtx[20]))  # [Tag('cap')] [Tag('lid')] []
sph.vtx[sph >> Tag("cap")] << Tag("copy")       # round trip through the handle
print((sph >> Tag("copy")).size)                # 8

srf = make(cmds.sphere, "srf")                  # NURBS: cv[u, v]
srf.cv[1:3, 2:4] << Tag("rim")
print(srf >> Tag("rim"))                        # [[1 2] [1 3] [2 2] [2 3]]   (N, 2) on a surface, (N, 3) on a lattice
```

The methods take the node. A deformer's `componentTagExpression` plug is
the one string plug that receives a `Tag`'s **name** (the expression
sugar); expressions stay plain strings. Deleting or renaming a tag a
deformer references refuses without `force=True`; a forced rename rewrites
exact-token references.

```python
sph     = make(cmds.polySphere, "clustered", ch=False)
cluster = Node(cmds.cluster(str(sph))[0])       # the injection node is now the Orig shape
expr    = cluster.input[0].componentTagExpression
sph.vtx[:4] << Tag("cap")
expr        << Tag("cap")                              # writes 'cap'; warns when the tag is absent on the deformer's input
print(expr >> None)                             # cap
expr << "cap + lid"                             # expressions stay plain strings
try:
    Tag("cap").delete(sph)
except RuntimeError as err:
    print("force=True" in str(err))             # True   referenced by cluster1.input[0].componentTagExpression
Tag("cap").rename(sph, "crown", force=True)     # rewrites the reference
print(expr >> None)                             # crown + lid
Tag("crown").clear(sph)                         # empty, name survives
print((sph >> Tag("crown")).shape)              # (0,)
Tag("crown").delete(sph, force=True)            # Tag('crown', force=True).delete(sph) does the same
print(Tag.of(sph))                              # []
```

The `polyCube` trap: with history, a polyCube ships six **procedural**
face tags owned by `polyCube1`. They read fine and refuse edits; `at=` is
the consent to shadow one with an editable tag on the shape (raw Maya
would silently create a vertex shadow). A `polyCube(ch=False)` bakes them
into the shape, where they edit normally.

```python
cube = make(cmds.polyCube, "cube")              # WITH history
print(Tag.of(cube))        # [Tag('back'), Tag('bottom'), Tag('front'), Tag('left'), Tag('right'), Tag('top')]
print(cube >> Tag("top"))  # [1]
try:
    cube.f[:3] << Tag("top")
except TypeError as err:
    print("PROCEDURAL" in str(err))             # True   ... shadow it on purpose with Tag('top', at='cubeShape')
cube.f[:3] << Tag("top", at=cube)               # an editable shadow on cubeShape; later edits find it without at=
cube.f[3]  << Tag("top")
print(cube >> Tag("top"))                       # [0 1 2 3]
Tag("top").delete(cube)                         # delete the shadow: the procedural tag shows again
print(cube >> Tag("top"))                       # [1]

baked = make(cmds.polyCube, "baked", ch=False)
baked.f[:3] << Tag("top")                       # baked tags edit through the shape's own componentTags multi
print(baked >> Tag("top"))                      # [0 1 2]
```

`at=` takes any shape of the geometry chain, Maya's
`deformableShape -tagInjectionList`: the shape, its Orig, and every mesh
upstream along its main geometry input (`inMesh` <- `outMesh` /
`worldMesh`, a deformer's input geometry, a poly modifier's input mesh),
with tags of its own or none. The tag is stored on that node at the ids
given, as that node's ids, and it and every mesh downstream of it read it.
Shapes and deformers keep the ids; a node that changes the topology on the
way (polySmooth, polyTriangulate, deleteComponent ...) maps them as it maps
the components, so the shape may read other ids. A mesh that feeds the
shape from the side (a blendShape target, a wrap's driver, a polyUnite
operand) is refused: Maya would store the tag there, and the shape never
reads it at those ids. So is a referenced node, which holds no tag.

```python
cmds.file(new=True, force=True)
a, b, c = (make(cmds.polySphere, n, ch=False) for n in "abc")
cmds.connectAttr("aShape.outMesh", "bShape.inMesh")
cmds.connectAttr("bShape.outMesh", "cShape.inMesh")   # a -> b -> c
c.vtx[:2] << Tag("mid", at=b)                   # stored on bShape: b and c read it, a does not
print(b >> Tag("mid"), c >> Tag("mid"))  # [0 1] [0 1]
print(Tag("mid") in Tag.of(a))           # False
tgt = make(cmds.polySphere, "tgt", ch=False)
cmds.blendShape("tgt", "c")
try:
    c.vtx[:2] << Tag("side", at=tgt)
except TypeError as err:
    print("not in the geometry chain" in str(err))  # True   c never reads a blendShape target's tags
```

---

## 35. Layer

`Layer` is the display layer node class (`Layer is DisplayLayer`, repr
`DisplayLayer("x")`). Layers hold **objects** — the node itself, never its
subtree (children draw with the parent's override through the DAG without
joining) — and a node is in exactly one. A component on the left is a
`TypeError` (Maya would silently store the shape). `defaultLayer` reads
as "no layer".

```python
cmds.file(new=True, force=True)
cube  = make(cmds.polyCube, "cube", ch=False)
other = make(cmds.polyCube, "other", ch=False)

geometry = Layer.define("geometry")                              # found, or made (empty)
ref      = Layer.define("ref", displayType=2, visibility=False)  # made, or found: the attributes are set either way
print(Layer is DisplayLayer, repr(ref))                         # True DisplayLayer("ref")
cube << geometry  # returns cube
cube << ref       # exclusive: cube leaves 'geometry'
print(cube in geometry, cube in ref, cube.tx in ref)                        # False True True -- in `in`, a plug stands for its node
print(cube >> Layer(), other >> Layer())                                    # ref None -- the one layer, or None
print(Layer.of(cube), Layer.of(other))                                      # [DisplayLayer("ref")] [] -- defaultLayer is no layer
print(Layer.define("ref", visibility=True) == ref, ref.visibility >> None)  # True True -- found, and set
Layer.define("ref", visibility=False, update=False)                         # update=False: a found layer is left as it is
print(ref.visibility >> None)                                               # True
rig_layer = Layer.define("rig")
List([cube, other]) << rig_layer                                # one editDisplayLayerMembers call
```

`Layer("x")` is the reference, for a layer that exists; a missing one is
a `NodeNotFoundError` with nothing written. An attribute plug on the left
of `<<` is refused (the node is the member).

```python
grp = Node(cmds.group(str(cube), name="grp"))
grp << Layer.define("bg", visibility=False)
bg = Layer("bg")
print(cube >> Layer(), cube in bg)              # rig False -- the child stays where it was, and draws hidden through grp
for bad in (lambda: cube.f[:2] << bg, lambda: cube.tx << bg, lambda: cube << Layer("nope")):
    try:
        bad()
    except (TypeError, ValueError) as err:
        print(str(err)[:37])
# layers hold objects, not components (
# 'cube.translateX' is a plug; membersh
# no displayLayer named 'nope'; Display
```

`layer.remove(x)` (shorthand `x << -layer`) and `x << Layer()` both land
in `defaultLayer`. The layer node is the
handle: its attributes are plugs, `.rename()` keeps the node object,
`.clear()` sends the members to `defaultLayer` and keeps the layer,
`.delete()` sends them there and deletes it. A new layer never joins the
active rig container, and `Layer.create(name=...)` always makes a new one.

```python
cube << bg
bg.remove(cube)         # back to defaultLayer (cube << -bg is the shorthand)
print(cube >> Layer())  # None
other << Layer()                                # the purge is defaultLayer too
print(Layer.of(other))                 # []

print(bg.visibility << True)           # bg.visibility
bg.rename("background")                # the node object follows the name
print(bg, cmds.objExists("bg"))        # background False
rig_layer.clear()                      # members to defaultLayer, the layer stays
bg.delete()                            # members to defaultLayer, the layer is gone
print(cmds.ls(type="displayLayer"))    # ['defaultLayer', 'geometry', 'ref', 'rig']
print(repr(Layer.create(name="rig")))  # DisplayLayer("rig1")
```

---

## 36. Materials

The shader classes are node classes, one per Maya type — `Lambert`,
`Blinn`, `Phong`, `PhongE`, `SurfaceShader`, `StandardSurface`,
`OpenPBRSurface` — and `Material`, the reference that takes any surface
shader (and the class of a surface type with no class of its own, such as
a plug-in shader). A material is a shader **and** its shading engine:
`Blinn.define("red", ...)` finds `red`, or builds the network — `red`,
`redSG`, its materialInfo and the render-partition / shader-list wiring —
with the attributes set; `Blinn.create(name="red")` always builds a new
network; `Blinn("red")` refers to one that exists. The node on the right of
`<<` moves the left-hand side into its engine in one `cmds.sets`.
`Default()` is `initialShadingGroup`, the default engine.

```python
cmds.file(new=True, force=True)
cube  = make(cmds.polyCube, "cube", ch=False)
other = make(cmds.polyCube, "other", ch=False)

red   = Blinn.define("red", color=(1, 0, 0))      # made now: red + redSG + materialInfo, color set
print(repr(red), repr(red.get_engine()))                                          # Blinn("red") ShadingEngine("redSG")
print(cube << red)                                                                # cube -- returns the LHS; assigns
print(cmds.nodeType("red"), members("redSG"))                                     # blinn ['cubeShape']
print(Blinn.define("red", color=(0, 0, 1)) == red, cmds.getAttr("red.color")[0])  # True (0.0, 0.0, 1.0) -- found, and its colour set
Blinn.define("red", color=(1, 0, 0), update=False)                                # update=False: a found shader is left as it is
print(cmds.getAttr("red.color")[0])                                               # (0.0, 0.0, 1.0)
```

The material is the node: its attributes are plugs, and the attributes
given to `define` / `create` are injections, as with the
`rig.bridges.nodes` factories: a value sets, a plug connects, a spec
(`lock`) applies. A name the type does not have raises before anything is
made.

```python
red.color << (0, 1, 0)
red.diffuse = 0.5                               # the same injection as sugar
print(red.diffuse >> None, Material("red") == red)   # 0.5 True

tex  = rn.file(name="tex")
skin = Blinn.define("skin", color=tex.outColor, diffuse=0.25, reflectivity=lock)
cube << skin
print(cmds.listConnections("skin.color", plugs=True), cmds.getAttr("skin.reflectivity", lock=True))   # ['tex.outColor'] True
```

A `List` on the left is one material, one engine, one `cmds.sets`.
`create` builds a fresh network each time (a look per object). A
material is a shared, scene-level asset: inside `with container():` a new
network stays out of the scope unless `container=True` (a per-asset
look); the geometry never joins.

```python
List([cube, other.f[:2]]) << Lambert.define("both")
print(sorted(members("bothSG")))                # ['cubeShape', 'other.f[0:1]'] -- one engine holds both entries

looks = [Lambert.create(name="plane") for _ in range(2)]
print(looks, [str(m.get_engine()) for m in looks])   # [Lambert("plane"), Lambert("plane1")] ['planeSG', 'plane1SG']

with container("look"):
    free   = Blinn.define("free")                         # stays out: a material is a scene asset
    inside = Blinn.create(name="inside", container=True)  # opts in: the network joins 'look'
print(cmds.container(query=True, findContainer=["free"]), cmds.container(query=True, findContainer=["inside"]))   # None look
```

Membership is exclusive and materials bind faces or whole objects (a
vertex, edge or UV on the left is a `TypeError`). Faces into an engine
that owns the whole shape carve it; faces into the engine that **already
owns their object** is the one permitted no-op of the grammar.

```python
decal = Lambert.define("decal")
cube       << red
cube.f[:3] << decal                             # faces 0-2 leave redSG for decalSG; rig carves the whole-shape membership
print(members("redSG"), members("decalSG"))     # ['cube.f[3:5]'] ['cube.f[0:2]']
other       << red
other.f[:2] << red                              # the one no-op: red already owns the whole object
print(sorted(members("redSG")))                 # ['cube.f[3:5]', 'otherShape']
```

`mat.remove(x)` (shorthand `x << -mat`; an engine: `sg.remove(x)`) leaves
faces in **no** engine (green); `Material()` (or `Blinn()`, every blinn)
does it for every engine; `Default()` reverts to `initialShadingGroup` and
`Default().remove(x)` leaves it.

```python
decal.remove(cube.f[[0]])                          # face 0 is green (cube.f[[0]] << -decal is the shorthand)
print(members("decalSG"), Material.of(cube.f[0]))  # ['cube.f[1:2]'] []
cube << Material()                              # green everywhere
print(Material.of(cube))                        # []
cube << Default()                               # initialShadingGroup again
print(Material.of(cube))                        # [ShadingEngine("initialShadingGroup")]
Default().remove(cube)                          # cube << -Default() is the shorthand
print(Material.of(cube))                        # []
```

`in` asks whether every face of the left wears the material; `>>` reads
face ids; `>> Material()` / `>> Blinn()` enumerate like `Material.of` /
`Blinn.of`, typed by the live node type (`Default()` for the faces the
default engine holds).

```python
cube       << Default()
cube.f[:3] << red
print(cube in red, cube.f[:3] in red, cube.f[:4] in red)      # False True False
print(cube >> red, cube.f[1:5] >> red)                        # [0 1 2] [1 2]
print(cube >> Default(), other >> red)                        # [3 4 5] [0 1 2 3 4 5] -- every face when object-level
print(cube >> Material(), cube >> Blinn(), Lambert.of(cube))  # [ShadingEngine("initialShadingGroup"), Blinn("red")] [Blinn("red")] []
cube.f[cube >> red] << decal                    # the ids go back through the handle
print(members("decalSG"))                       # ['cube.f[0:2]']
```

The readers, the network verbs and the two sweepers: `Material.of(x)` lists
what holds `x` (`Default()` for the default engine, whose shader is
`Default().get_material()`), a mesh's `get_material_bindings()` pairs each
material with its faces, `ShadingEngine.repair()` re-homes anything green
to `initialShadingGroup`, `ShadingEngine.tidy()` collapses all-faces
memberships to object level and deletes orphan groupIds. Both are off the operator path. `.delete()` and
`.rename()` act on the network (the shader, its engines and their
materialInfo); `cmds.delete("red")` deletes the shader alone.

```python
print(Material.of(cube))         # [ShadingEngine("initialShadingGroup"), Lambert("decal")]
print(Default().get_material())  # standardSurface1 -- Maya 2027: openPBR_shader1
for material, faces in cube.get_shape().get_material_bindings():
    print(material, faces)                      # decal [0 1 2] / standardSurface1 [3 4 5] -- Maya 2027: decal [0 1 2] / openPBR_shader1 [3 4 5]

decal.delete()                 # material + engine + materialInfo; members go green
print(Material.of(cube.f[0]))  # []
print(ShadingEngine.repair())  # List([Mesh("cubeShape")]) -- the shapes re-homed
print(cube >> Default())       # [0 1 2 3 4 5]

cube.f[:3] << red
cube.f[3:] << red                               # every face, as face components
print(sorted(members("redSG")))  # ['cube.f[0:5]', 'otherShape']
ShadingEngine.tidy()
print(sorted(members("redSG")))  # ['cubeShape', 'otherShape']

red.rename("crimson")            # the engine follows the <mat>SG convention; the node object follows the name
print(red, red.get_engine())     # crimson crimsonSG
for bad in (lambda: cube.vtx[:3] << red, lambda: cube << Lambert("crimson"), lambda: cube << Blinn("nope")):
    try:
        bad()
    except (TypeError, ValueError) as err:
        print(str(err).split(";")[0])
# materials bind faces or whole objects
# 'crimson' is a blinn, not a lambert
# no blinn named 'nope'
```

A typed class asserts its type: `Lambert("crimson")` on a blinn is a
`NodeTypeError` that names `Material("crimson")` (any surface shader) and
`astype` (section 37). `ShadingEngine("crimsonSG")` names exactly that
engine (`faces << ShadingEngine("altSG")`). `Material.define(name,
type=...)` / `Material.create(type=...)` build a shader with no class of
its own (`type="anisotropic"`, a plug-in's shader). `rn.blinn(name="x")`
makes the bare shader in the active scope, with no engine: the first `<<`
builds `xSG` beside it.

---

## 37. Shader conversion

`mat.astype(Phong)` (a class, or a type name: `"phong"`) converts a
material to another type **in place** and returns it (a material known by
its name: `Material("red").astype(Phong)`). Maya cannot change a node's type,
so a new node is built and the old one deleted: the new node keeps the
name, the engines and their members, the materialInfo, the
`defaultShaderList1` slot, the container, the dynamic attributes and the
locks, and `mat` itself is re-pointed to it, its class switched
(`type(mat)` is then `Phong`), all in one undo step. A `List` holding
`mat`, and `mat` as a dict or set key, keep working. Another object of the
old node, looked up separately, and the plugs taken from `mat` before,
raise `already deleted!` from then on (the old node's `str` is its aside
name, marked: `"red__rigold (deleted)"`). A class call never converts:
`Phong(mat)` on a blinn is a `NodeTypeError` that names `astype`.

```python
cmds.file(new=True, force=True)
cube = make(cmds.polyCube, "cube", ch=False)

mat  = Blinn.define("red", color=(1, 0, 0))
held = Blinn("red")                             # another object of the same node
cube << mat
p = mat.astype(Phong)                           # nothing set beyond color: no warning
print(p is mat, repr(mat), cmds.nodeType("red"), repr(mat.get_engine()), members("redSG"))   # True Phong("red") phong ShadingEngine("redSG") ['cubeShape']
try:
    held.get_name()                             # its str answers: red__rigold (deleted)
except RuntimeError as err:
    print(err)                                  # red__rigold already deleted!
mat.astype(Blinn, diffuse=0.4)                                        # attributes are checked against the target, then set in the same step
print(repr(mat), round(cmds.getAttr("red.diffuse"), 2), cube in mat)  # Blinn("red") 0.4 True
```

The loss policy: transfer what the target can hold, **park** what it
cannot. Every non-default value, wire or animCurve on an attribute the
target lacks is cloned onto the same node as a hidden `__attr__` of the
same type, rides through the conversion, and is restored the next time
the material becomes a type that has it. One `cmds.warning` names what
was parked, before anything moves. `dry_run=True` writes nothing and
returns the `Conversion` report instead: `str(report)` is that text.

```python
lossy = Blinn.define("lossy")
cube                  << lossy
lossy.eccentricity    << 0.66 << lock                    # a blinn-only value
lossy.specularRollOff << rn.ramp(name="ramp1").outAlpha  # a wire into a blinn-only attribute
lossy.diffuse         << 0.33                            # shared: carried

report = lossy.astype(Phong, dry_run=True)
print(str(report))
# rig.astype: 'lossy' blinn -> phong parks:
#    wire        ramp1.outAlpha -> specularRollOff
#    value       eccentricity = 0.66 [locked]
print(report.parked, "diffuse" in report.carried)          # ('eccentricity', 'specularRollOff') True

lossy.astype(Phong)                                        # the same text once, as a warning
print(cmds.listAttr("lossy", userDefined=True))            # ['__eccentricity__', '__specularRollOff__'] -- hidden, typed like the originals
print(cmds.listConnections("ramp1.outAlpha", plugs=True))  # ['lossy.__specularRollOff__'] -- the ramp survives, re-homed
```

The round trip restores everything and destroys the parked attributes.
`park=False` gives the drop-and-disconnect behaviour (sources kept in the
scene, values lost); `strict=True` refuses anything lossy with the same
text and writes nothing.

```python
lossy.astype(Blinn)                                                                                         # no warning
print(repr(lossy), round(cmds.getAttr("lossy.eccentricity"), 2))                                            # Blinn("lossy") 0.66
print(cmds.listConnections("lossy.specularRollOff", plugs=True), cmds.listAttr("lossy", userDefined=True))  # ['ramp1.outAlpha'] None

try:
    lossy.astype(Phong, strict=True)
except ValueError as err:
    print(str(err).splitlines()[0], cmds.nodeType("lossy"))   # rig.astype: 'lossy' blinn -> phong parks: blinn

drop = Blinn.define("drop")
cube              << drop
drop.eccentricity << 0.5
drop.astype(Phong, park=False)
# Warning: rig.astype: 'drop' blinn -> phong loses:
#    value       eccentricity = 0.5
print(cmds.listAttr("drop", userDefined=True))  # None
```

Refused before any write, none forceable: a type that is no surface
shader or is not registered (load its plug-in), a Maya default,
referenced or `lockNode`'d material, an engine (`Default()` is no
material), and a class call.

```python
for bad in (
    lambda: lossy.astype("ramp"),                    # TypeError: 'ramp' is a texture, not a surface shader
    lambda: lossy.astype("aiStandardSurface"),       # ValueError: not a registered surface shader (load its plugin)
    lambda: Lambert("lambert1").astype(Phong),       # RuntimeError: a Maya default node
    lambda: Material("initialShadingGroup"),         # NodeTypeError: an engine is no surface shader
    lambda: Phong(lossy),                            # NodeTypeError: a class call refers; astype converts
):
    try:
        bad()
    except (TypeError, ValueError, RuntimeError) as err:
        print(type(err).__name__)
print(cmds.nodeType("lossy"), cmds.ls(type="unknown"))   # blinn []
```

One `cmds.undo()` restores the old node, its uuid included, and puts it
and its class back on the converted object; `cmds.redo()` converts it
again.

```python
cmds.undoInfo(state=True, infinity=True)
uuid = lossy.get_uuid()
lossy.astype(Phong)                                                   # warns: parks again
print(cmds.undoInfo(query=True, undoName=True))                       # rig.Material.astype
print(repr(lossy), round(lossy.diffuse >> None, 2))                   # Phong("lossy") 0.33

cmds.undo()
print(cmds.nodeType("lossy"), repr(lossy), lossy.get_uuid() == uuid)  # blinn Blinn("lossy") True
cmds.redo()
print(repr(lossy))                                                    # Phong("lossy")
cmds.undo()
```

---

## 38. Undo

Everything rig does to the scene is undoable, with `cmds.undo()` or the
Edit menu. How many steps a statement makes depends on what it runs. A
*statement* is one call from your code into rig: `b.t << [1, 2, 3]`,
`hand.ty << arm.tx * 2 + 1`, `rf.clamp(x, 0, 1)`, `rn.multiplyDivide(input1X=2)`.

| What | Undo steps |
|---|---|
| a DSL statement (`<<`, an operator network, a `List` broadcast, `node << Float("w")`), an `rc` / `rn` call, `Node.create` | its connects and plain value sets together are **one** step, made through the API and rig's plug-in command; every Maya command it runs (`createNode`, a container's member add, a lock or keyable flag, `addAttr`, a set the API does not take) is a step of its own, so an operator network is still several. A set or a connect that is the whole statement is one step either way. With `cleanup_tags=True`, the hidden `__rig__` tag a node gets is no step of its own: undoing the creation removes it with the node |
| a typed `create` with attributes, a `define` that makes its node or sets values, a re-declaration that runs several commands | one, named `rig.create`, `rig.define`, `rig.attr` |
| a membership edit (`<< Tag("x")`, `<< layer`, `<< red`, a `List` of pairs), a shader conversion | one, named `rig.tag`, `rig.layer`, `rig.material`, `rig.membership`, `rig.Material.astype` |
| `node.lock()`, `plug.lock()` and their `unlock()` (`x << lock`) | one, Maya's own (`lockNode`, `setAttr -lock`); **none** when the object already is in that state |
| `slot << None` on a `Typed` slot (any typed attribute that holds any data) that held a matrix, a double3, geometry ... | one, named `rig.replace`: the disconnect and the drop of the data its input left (an API edit, journaled with the statement); one undo brings back the connection and the data together. A slot that held a number or nothing has no drop |
| a statement that removes a plug's input and then writes it: a value over a wired or expression-driven plug (over keys or a constraint a value other than a static matrix removes nothing: a plain set, as above), a rewire (`x << b` over `x << a`), a child of a compound connected whole (its input split per child), a plug or `None` on a compound whose children have inputs of their own (one driver per channel: those go too) | one, named `rig.replace`: the disconnects, the connects and the sets of the whole statement (a `List` broadcast included); its undo brings back a double drive that was there |
| `List.lock()` / `List.unlock()` (`List << lock`) over more than one command | one, named `rig.lock` / `rig.unlock` |
| `plug << AnimCurve(...)`, a compound, a `List` broadcast or pairs of keys, a per-channel list holding keys (section 39) | one, named `rig.animcurve`: the new curves, their keys and their connects; **none** when every curve holds those keys already. `AnimCurveTL.create(keys)` is one `rig.create`, a `define` that makes or updates a curve one `rig.define`, `curve.set_keys(...)` one `rig.AnimCurve.set_keys` |
| `Mesh.create`, `NurbsCurve.create`, `NurbsSurface.create` (with `transform=` too: the shape goes under the transform in that step), `SkinCluster.create`, `BlendShape.create`, `SkinCluster.set_weights(skin_data)`, `BlendShape.set_target_data`, `SkinCluster.connect_bind_pre_matrix` | one, named `rig.Mesh.create`, `rig.NurbsCurve.create`, `rig.NurbsSurface.create`, `rig.SkinCluster.create`, `rig.BlendShape.create`, `rig.SkinCluster.set_weights`, `rig.BlendShape.set_target_data`, `rig.SkinCluster.connect_bind_pre_matrix` |
| a load of a cgmath file: `Mesh.load(...)` (creates) and `Mesh('x').load(...)` (updates), the same for `NurbsCurve`, `NurbsSurface`, `SkinCluster`, `BlendShape`; `Joint.load_hierarchy(...)` | one, named `rig.Mesh.load`, `rig.NurbsCurve.load`, `rig.NurbsSurface.load`, `rig.SkinCluster.load`, `rig.BlendShape.load`, `rig.Joint.load_hierarchy` (`rig.Transform.load_hierarchy`); a `save` is a read: **none** |
| the transfers: `Mesh.transfer_maps`, `Mesh.transfer_tags`, `SkinCluster.transfer_to_mesh`, `SkinCluster.transfer_from_meshes` | one, named after the method: `rig.Mesh.transfer_maps` ... `rig.SkinCluster.transfer_from_meshes` |
| an API edit: `Mesh.set_points`, the UV and colour set edits, `SkinCluster.set_weights(array)` | one each, through rig's plug-in command `rigUndoableAPICommand`; [`nodetypes` section 21](nodetypes/CHEATSHEET.md#21-plugins--load_plugin-and-undo) puts your own API edit through it |

`rig.undo_chunk` makes any run of statements one named step:
`with rig.undo_chunk("build arm"):`, `@rig.undo_chunk` on a function or a
method (the step is named after its `__qualname__`), or
`@rig.undo_chunk("build arm")`. Chunks nest, rig's own included: the
outermost one is the step. A chunk closes when its block raises too, and
what the block did stays one step for one `cmds.undo()`. The decorator
opens a new chunk on every call; it refuses a class, a generator or a
coroutine function (their body runs after the call, outside the chunk)
and an empty name.

```python
import rig
from rig import Tag
from rig.bridges import commands as rc
from rig.spec import Float

cmds.file(new=True, force=True)
cmds.undoInfo(state=True, infinity=True)

with rig.undo_chunk("build arm"):
    arm  = Node.create("transform", name="arm")
    hand = Node.create("transform", name="hand")
    hand.ty << arm.tx * 2 + 1
print(cmds.undoInfo(query=True, undoName=True))  # build arm
cmds.undo()                                      # the nodes and the network, in one step
print(cmds.ls("arm", "hand"))                    # []
cmds.redo()
print(cmds.ls("arm", "hand"))                    # ['arm', 'hand']

@rig.undo_chunk
def build_leg(side):
    leg = Node.create("transform", name=f"{side}_leg")
    leg << Float("stretch", min=0) << 1
    return leg

build_leg("L")
print(cmds.undoInfo(query=True, undoName=True))  # build_leg

box = rc.polyCube(name="box", constructionHistory=False)[0]
box.f[:2] << Tag("lid")
print(cmds.undoInfo(query=True, undoName=True))  # rig.tag
```

A statement that raises keeps what it did before the error, as Maya's
own commands do, and the connects and sets it made are still its one
step: one `cmds.undo()` takes them back, and undo and redo walk the rest
of the build step by step as usual, bare or inside a `rig.undo_chunk`. A typo between two statements leaves the
statements before it, each with its steps.

```python
from rig import InjectionError
from rig.spec import lock

cmds.file(new=True, force=True)
cmds.undoInfo(state=True, infinity=True)
riders = List([Node.create("transform", name=n) for n in ("r1", "r2", "r3")])

riders.t << [[1, 1, 1], [2, 2, 2], [3, 3, 3]]    # nine value sets, one statement
cmds.undo()               # one step takes the nine back
print(riders.tx >> None)  # [0. 0. 0.]

riders[2].tz << lock
try:
    riders.t << [[1, 1, 1], [2, 2, 2], [3, 3, 3]]  # r3.tz is locked: raises at r3
except InjectionError:
    print(riders.tx >> None)                     # [1. 2. 0.]  -- r1 and r2 were set before the error
cmds.undo()                                                 # one step: those six sets
print(riders.tx >> None, cmds.getAttr("r3.tz", lock=True))  # [0. 0. 0.] True
```

**rig's undo plug-in.** A statement's step goes on the queue through
`rigUndoableAPICommand`, from the plug-in `undoable_api_command` that
ships in `rig/plugins`. rig loads it itself at the first such
edit of a session: by full path from its own folder, else by name from
`MAYA_PLUG_IN_PATH`. Nothing needs configuring; with
`rig/plugins` on `MAYA_PLUG_IN_PATH` (a module file's
`MAYA_PLUG_IN_PATH+:=` line), that first load costs about 8 ms instead of
about 165 ms. If it cannot be loaded:

* `Mesh.set_points`, the UV and colour set edits, skin weights and an
  attribute's default or hidden flag re-declared raise a `RuntimeError`:
  rig needs its undo plug-in for that edit, where it looked, and Maya's
  reason. Nothing is changed.
* Connects and value sets take the `cmds` route, one step per command as
  before, with one warning per session that builds run slower.
* When Maya refuses to initialise the file, rig does not try it again in
  that session: once it is fixed, load it yourself
  (`load_plugin("undoable_api_command")`, section 21 of the
  [`nodetypes` cheatsheet](nodetypes/CHEATSHEET.md#21-plugins--load_plugin-and-undo)).

While a build's steps are on the undo queue, Maya refuses
`cmds.unloadPlugin("undoable_api_command")` (the plug-in is still in
use): run `cmds.flushUndo()` first, and rig loads it again at its next
edit. An unload forced anyway (`force=True`) leaves those steps inert:
undoing them does nothing, which is not an error; rig's plug-in edits
then raise with the way back (`cmds.flushUndo()`, then
`cmds.unloadPlugin("undoable_api_command")`).

```python
riders.ty << 5                                   # a step through rig's plug-in
try:
    cmds.unloadPlugin("undoable_api_command")
except RuntimeError as e:
    print(str(e).strip())                        # Plug-in, "undoable_api_command", cannot be unloaded because it is still in use
```

Where the per-statement step meets the rest of Maya:

* A callback of yours (a `scriptJob`, an `MMessage` callback) that
  deletes a node or unloads, removes, loads or imports a reference while
  a statement runs splits the statement's step there, so the queue keeps
  the order of the edits. Any other `cmds` edit such a callback makes
  lands before the statement's step: the scene after a full undo or redo
  is the same, the states in between can differ.
* An edit made with undo off (`undoInfo(stateWithoutFlush=False)`) that
  replaced or removed a connection a statement made is passed over
  silently when that statement is undone.
* After an undo or a redo, while Maya's redo queue is not empty, the next
  statement's first API edit is a step of its own: it clears the redo
  queue where a `cmds` edit would.
* A connect Maya refuses for its types (a string into a double) prints
  one more `Error:` line (Maya's line for the API attempt), then
  raises.
* Echo All Commands in the Script Editor shows no `connectAttr` /
  `setAttr` line for the edits that went through the API, and no
  `addAttr` / `setAttr` for the `__rig__` tag (`cleanup_tags=True`).
* A node a statement makes with `createNode` inside `with container()`
  joins its container when the statement ends (section 11): one
  `cmds.container` edit, a step of its own, for all the nodes the
  statement made. In a script with no undo chunk, single undo steps take
  the membership back first, then the node. A typed create
  (`Transform.create`, `Lambert.create(container=True)`) adds its nodes
  as it makes them, in its own step. Inside a `rig.undo_chunk` the block is still one step, members
  included.

```python
from rig import functions as rf

cmds.file(new=True, force=True)
cmds.undoInfo(state=True, infinity=True)
knob = Node.create("transform", name="knob")
with container("limit"):
    clamp = str(rf.clamp(knob.tx, 0, 1).get_node())
for _ in range(3):
    cmds.undo()
    print(cmds.ls(clamp), cmds.container(query=True, findContainer=clamp) if cmds.ls(clamp) else None)
# ['clamp1'] limit    -- the connects
# ['clamp1'] None     -- the membership
# [] None             -- the node
```

## 39. Animation curves

`plug << AnimCurve(values, times=None, ...)` keys the plug: one animation
curve per channel, of the type the plug takes by Maya's own rule
(`animCurveTL` for a distance, `TA` for an angle, `TT` for a time, `TU` for
every other number, a `Typed` slot included). Values are in the UI's units,
as `plug << 90` is (degrees, the scene's linear unit, frames for a time
curve); times are frames of the scene's time unit, `0, 1, 2 ...` when none
are given. Tangents are linear, with a step out tangent on a bool or an enum
(as Maya keys them; an int is linear). The statement returns its left-hand
side and is one undo step, `rig.animcurve`.

`AnimCurve(...)` called with a sequence makes **keys**, a value that writes
nothing until `<<` (`isinstance(AnimCurve([0]), AnimCurve)` is `False`);
called with a name it refers to a curve node, as `Material("red")` does.

```python
from rig import AnimCurve, AnimCurveTL, AnimCurveTU, Enum, Float, skip
from rig.bridges import commands as rc

cmds.file(new=True, force=True)
cmds.undoInfo(state=True, infinity=True)
cube = rc.polyCube(name="pCube1", constructionHistory=False)[0]

test = Node("pCube1") << Float("foo") << AnimCurve([1, 2, 3, 4])   # frames 0 .. 3
print(repr(test), cmds.nodeType("pCube1_foo"))           # Plug("pCube1.foo") animCurveTU
cube.rx << AnimCurve([0, 90], times=[0, 24])             # an animCurveTA, in degrees
print(cmds.getAttr("pCube1.rx", time=12))                # 45.0
t = cube.t << AnimCurve(np.arange(6.0).reshape(2, 3))    # (N, 3): one column per channel
print(repr(t), len(AnimCurve.of(t)))                     # Plug("pCube1.translate") 3
cube.s << AnimCurve([1, 2, 1])          # (N,): the same keys on sx, sy, sz
cube.t << [AnimCurve([5, 6]), skip, 0]  # per channel: keys tx, keeps ty, sets tz
print(cmds.getAttr("pCube1.tz"), AnimCurve.of(cube.tz))  # 0.0 List([])
cube      << Enum("mode", en="off:on")
cube.mode << AnimCurve(["off", "on", "off"])             # field names; an enum steps
print(cmds.keyTangent("pCube1_mode", query=True, outTangentType=True))   # ['step', 'step', 'step']
ctrls = List([Node.create("transform", name=n) for n in ("c1", "c2")])
ctrls.ry << AnimCurve([0, 45, 0])                        # one curve per plug
print(cmds.undoInfo(query=True, undoName=True))          # rig.animcurve
ctrls.rz << [AnimCurve([0, 10]), AnimCurve([0, 20])]     # pairs: a curve each, one step
print(cmds.getAttr("c2.rz", time=1))                     # 20.0
```

**The options.** Tangent names are `keyTangent`'s (`linear`, `step`,
`stepnext`, `flat`, `spline`, `clamped`, `plateau`, `auto`, `fixed`,
`autoease`, `automix` ...) and infinities `setInfinity`'s (`constant`,
`linear`, `cycle`, `cycleRelative`, `oscillate`), both read with the enum
tolerance (`"cycle_relative"`). `tangents=` sets both sides,
`in_tangents=` / `out_tangents=` one. A slope (value units per frame:
degrees per frame on an angle curve) makes its side `fixed`, and a key
whose two sides differ has its tangents unlocked; a NaN is "no slope for
this key". Weights need `weighted=True` and fix their side too.
`infinity=` sets both ends, `pre_infinity=` / `post_infinity=` one. Every
per-key option is one value, `(N,)` or `(N, C)`.

```python
cube.sx << AnimCurve([0, 1, 0], times=[0, 5, 10], in_slopes=[np.nan, 0.5, np.nan],
                     out_slopes=[np.nan, -0.25, np.nan], infinity="cycle")
print(cmds.keyTangent("pCube1_scaleX", query=True, inTangentType=True))       # ['linear', 'fixed', 'linear']
print(cmds.keyTangent("pCube1_scaleX", query=True, index=(1, 1), lock=True))  # [False]
print(cmds.getAttr("pCube1.sx", time=25))                                     # 1.0  -- cycled: frame 5
ctrls[0].sz << AnimCurve([0, 1], weighted=True, out_weights=[3, np.nan])
print(round(cmds.keyTangent("c1_scaleZ", query=True, outWeight=True)[0], 6))   # 3.0
```

**A re-run updates.** When a plug's input is the output of a curve of the
type it takes, that drives nothing else, whose own input is free and that
is not from a referenced file, `<<` rewrites that curve's keys in place: the
same node and UUID, its name, colour and container kept. Keys it holds
already write nothing and add no undo step. A curve shared with other plugs
is left alone, and this plug gets a new one, which the next run finds.

```python
uuid = cmds.ls("pCube1_translateX", uuid=True)
cube.tx << AnimCurve([7, 8], times=[0, 10])
print(cmds.ls("pCube1_translateX", uuid=True) == uuid)   # True
cmds.flushUndo()
cube.tx << AnimCurve([7, 8], times=[0, 10])              # unchanged: nothing written
print(cmds.undoInfo(query=True, undoQueueEmpty=True))    # True
```

**What `<<` returns.** Always its left-hand side, so `test` above is the
plug and `<< lock` chains; the curves are reached by asking,
`AnimCurve.of(test)`. A result never depends on the scene: no pairBlend is
ever returned (none is made).

| Statement | Returns |
|---|---|
| `Node("pCube1") << Float("foo") << AnimCurve([1, 2])` | `Plug("pCube1.foo")`, the plug the spec made |
| `cube.tx << AnimCurve(...)` | `cube.tx` |
| `cube.t << AnimCurve(...)`, `cube.t << [AnimCurve(xs), skip, 0]` | `cube.t`, the compound plug (not its children) |
| `List(ctrls).ry << AnimCurve(...)`, `<< [AnimCurve(a), AnimCurve(b)]` | the `List` |

**A plug that is driven.** `<<` replaces its input, as `plug << plug` does:
the input on that channel is disconnected and the curve connected (logged at
INFO); a constraint or a pairBlend keeps driving its other channels, and
nothing is deleted. Maya's `setKeyframe` instead inserts a pairBlend on
translate and rotate, and keys nothing on any other connected attribute.

| The plug's input | Maya's `setKeyframe` | rig's `plug << AnimCurve(...)` |
|---|---|---|
| a constraint, a wire, an expression, a unitConversion on `t` / `r` | a pairBlend driving all six channels, a `blendParent1` attribute at 0 on the node | the curve replaces that channel's input; no pairBlend, no `blendParent1` |
| any of them on `s`, `v` or a user attribute | nothing keyed: "attribute already connected" | the curve replaces the input |
| a pairBlend Maya made | adds to its curve | the curve replaces the pairBlend's output on that channel; the pairBlend's curve is kept, unused there |
| its own curve | adds the key | the curve's keys are replaced in place |
| a locked plug | nothing keyed, no warning | `InjectionError`, even with the keys it holds: unlock before running again; `curve.set_keys(...)` and `AnimCurveTL.define(...)` on its curve raise the same |
| a child of a compound connected whole (`c.t` into `cube.t`) | keys the child next to the whole input (two drivers: the viewport reads the curve, `getAttr` the compound) | the compound's input is split per child, then the curve replaces the child's; over Maya's curve there, keys it holds already keep it and the split is still made (one driver per channel) |

```python
from rig import InjectionError
from rig.spec import lock, unlock

drv = Node.create("transform", name="drv")
ctl = Node.create("transform", name="ctl")
cmds.parentConstraint("drv", "ctl")
ctl.tx << AnimCurve([0, 10], times=[0, 10])
print(AnimCurve.of(ctl.tx), cmds.ls(type="pairBlend"))                 # List([AnimCurveTL("ctl_translateX")]) []
print(cmds.listConnections("ctl.ty", source=True, destination=False))  # ['ctl_parentConstraint1']
cube.tx << lock
try:
    cube.tx << AnimCurve([7, 8], times=[0, 10])
except InjectionError as err:
    print(str(err).split("Unlock first: ")[1].split(" (")[0])   # Plug('pCube1.translateX').unlock()
cube.tx << unlock
```

**The curve classes.** `AnimCurve("x")` refers to any curve, and is the
class of a driven key's `animCurveU*` curve; `AnimCurveTL` / `TA` / `TU` /
`TT` refer to exactly that type (`Node("pCube1_translateX")` is an
`AnimCurveTL`). `Cls.create(keys, ...)` always makes a new unconnected
curve, `Cls.define("x", keys, ...)` finds or makes it and replaces its keys
when they differ (`update=False` leaves it); a curve's Maya attributes go
in as keywords, set after the keys. `AnimCurve.of(x)` lists the curves
directly driving a plug, a compound's children, a node or a `List`.
`get_keys()` reads a curve back as keys (UI units), so `other.tx <<
curve.get_keys()` copies it. Keys are a value: their data are attributes
(`keys.values`, `keys.times`, `keys.out_tangents`), read-only arrays (a
write into one raises; `keys.values.copy()` is yours to edit). `set_keys` and a `define` that updates follow
the plug's rules: a curve that keys a locked plug refuses, and the
default out tangent is a step when every plug the curve keys is a bool or
an enum. One plug in two rows of a `List` (`List([a, a]).tx << ...`) is
keyed once, by the last row.

```python
print(repr(AnimCurve("pCube1_translateX")), repr(Node("pCube1_rotateX")))   # AnimCurveTL("pCube1_translateX") AnimCurveTA("pCube1_rotateX")
blink = AnimCurveTU.define("blink", [0, 1, 0], times=[0, 2, 4], tangents="step")
ctrls[1].v << blink.output                               # share one curve: a plain connect
print(AnimCurveTU.define("blink", [0, 1, 0], times=[0, 2, 4], tangents="step") == blink)   # True
spin = AnimCurveTL.create([0, 5], name="spin", postInfinity=1)   # unconnected; postInfinity linear
keys = AnimCurve("pCube1_translateX").get_keys()
print(keys)                                              # AnimCurve([7.0, 8.0], times=[0.0, 10.0], in_tangents=[...], out_tangents=[...])
ctrls[1].tx << keys                                      # copies the animation
curve = AnimCurve.of(ctrls[1].tx)[0]
curve.set_keys([0, 3], times=[0, 10])
print(curve.get_key_count(), curve.evaluate([0, 5, 10]))  # 2 [0.  1.5 3. ]
```

**Refused, with nothing written:**

| Spelling | Error |
|---|---|
| `node << AnimCurve(...)` | `TypeError`: a curve keys a plug, `node.<attr> << AnimCurve(...)` |
| `node.arr << AnimCurve(...)` on a multi | `TypeError`: key `node.arr[i]` or `node.arr[:]`; an appended curve would be a new one on every run |
| a matrix, string, message or mesh plug, a compound of compounds | `TypeError`: a curve keys a numeric attribute |
| an output plug | `InjectionError` |
| a locked plug or child | `InjectionError`, naming the unlock |
| `(N, C)` keys with C not 1 and not the channel count | `ValueError` |
| times not increasing, a NaN, weights without `weighted=True`, a slope with a tangent that is not `fixed` | `ValueError` when the keys are made |
| `AnimCurve(5)`, `AnimCurve()` | `TypeError` naming `AnimCurve([5])` and `AnimCurve('x')` |
| `AnimCurveTL([1, 2])` | `TypeError`: `AnimCurve([...])` makes keys, `AnimCurveTL.create([...])` a curve |
| `AnimCurve.create(...)`, `AnimCurve.define(...)` | `TypeError`: `animCurve` is abstract |
| `List(c).ry << [AnimCurve(a), 5]` | `TypeError`: one `<<` per kind |
| `plug >> AnimCurve(...)` | `TypeError`: keys go on the right of `<<` |
| without rig's undo plug-in | `RuntimeError`, before any curve is made |

```python
for spelling in (lambda: cube << AnimCurve([1]), lambda: AnimCurve(5), lambda: AnimCurveTL([1, 2]),
                 lambda: cube.wm[0] << AnimCurve([1]), lambda: AnimCurve([1, 2], times=[1, 1])):
    try:
        spelling()
    except (TypeError, ValueError) as err:
        print(type(err).__name__, str(err)[:48])
# TypeError Cannot inject AnimCurve keys into the node 'pCub
# TypeError AnimCurve(5) is no keys and names no curve: Anim
# TypeError AnimCurveTL([...]) refers to a curve by name: An
# TypeError pCube1.worldMatrix[0] << AnimCurve(...): an anim
# ValueError AnimCurve times must be strictly increasing (May
```

**A clip keys a whole hierarchy.** `Transform.create_hierarchy(clip)` (the
object) and `Transform.load_hierarchy(clip)` (the object, or a file that holds
one) build a `cgmath` `ClipData` and key it, with no keyword: the type decides.
Only what changes gets keys: a column of a node's scale, rotate, translate,
rotate axis or joint orient with any difference across the frames gets one
curve, with a key on every frame the clip holds, and a flat one is a plain value, with no
curve. A row's key lands on the row's frame number (`start_frame + k` for a
clip with a row a frame) whatever the scene's rate; a clip
at another fps logs one warning naming both, keys or none, and the scene's time
unit and playback range are not touched. The keys take the clip's tangents and
infinities, linear unless the clip says otherwise, so Maya plays between two
keys what `clip.sample()` reads there, in one
`List(plugs) << [AnimCurve(...), ...]` inside the build's one undo step. A clip
holds every frame and has no current one: a channel with no key takes its value
on the first frame. A node's visibility and the numeric user attributes the
clip animates are keyed too where they change, stepped where they hold a whole
number. `node.serialize_clip()` records one from the timeline, fast: only what
is driven is read, once a frame, and `type=` / `exclude=` pick the nodes;
`step=` sets the distance between two samples (0.5: two a frame, each a row of
the clip on its own frame), and a node
moved by its `offsetParentMatrix` has the offset in its scale, rotate and
translate ([`nodetypes` section 6](nodetypes/CHEATSHEET.md#6-transform)). A
channel one animation curve drives keeps that curve's keys beside its rows
(`clip.curves`, cgmath 4.2.0 on), and a clip that holds a curve, Maya's or an
fbx file's, keys it back as it is: its keys, its tangents by name, its
infinities. The pose of
one frame, `clip.frames[i]` or `clip.at(n)` by frame number, is a plain
`HierarchyData`: it builds the nodes as on that frame,
without keys ([`nodetypes` section 6](nodetypes/CHEATSHEET.md#6-transform)).

```python
from cgmath.hierarchy import ClipData
from maya import cmds
from rig import AnimCurve
from rig.nodetypes import Joint, Transform

cmds.file(new=True, force=True)
cmds.undoInfo(state=True, infinity=True)
root = Joint.create(name="root")
Joint.create(name="tip", parent=root).t.set(0, 5, 0)
clip                 = ClipData(root.serialize_hierarchy(), frames=3, start_frame=1001, fps=24.0)
clip["tip"].rotate_z = [0, 45, 90]  # every frame of one channel
cmds.delete("root")

made = Transform.create_hierarchy(clip)  # built and keyed: the type decides
print(AnimCurve.of(made))                                           # List([AnimCurveTA("tip_rotateZ")])
print(cmds.keyframe("tip_rotateZ", query=True, timeChange=True))    # [1001.0, 1002.0, 1003.0]
print(cmds.getAttr("tip.rz", time=1002))                            # 45.0
print(cmds.getAttr("tip.ty", time=1002), AnimCurve.of(made[1].ty))  # 5.0 List([])
print(cmds.undoInfo(query=True, undoName=True))                     # rig.Transform.create_hierarchy
cmds.undo()
print(cmds.ls(type="animCurve"), cmds.ls(type="joint"))             # [] []
```

<!-- notest -->
```python
clip = Node("char:root").serialize_clip(type="joint", exclude="*helper__*")  # the playback range, a ClipData
clip = root.serialize_clip(1, 150, channels="all")                           # every channel, whatever drives it
clip = root.serialize_clip(channels=["rotate", "flash"])                     # those channels only
clip = root.serialize_clip(step=0.5)                                         # two samples a frame
clip = root.serialize_clip(verify_evaluation=True)                           # checked against DG's values on a few frames
clip = root.serialize_clip(evaluation="parallel")                            # read under parallel evaluation
clip = root.serialize_clip(euler_filter=True)                                # each rotate row nearest the one before
pose = root.serialize_hierarchy(type="joint", exclude="*helper__*")          # the same filter, one pose
```

---

## 40. `rig.run`: a file as if in a fresh Python

`rig.run(path, inputs=None, *, argv=(), shared=())` runs the Python file at
`path` as `__main__`, the way `python arm.py` would, without leaving the
session; a list of paths runs several files, one after the other, in one
namespace (**Several files**, below). Every module the file imports from
**your own code** (a plain `.py` outside an install) is executed again from
the file on disk, on every run: edit a helper module, run again, and the edit
is there, with no `importlib.reload`. The session's own copies are never
touched.

```python
import os, sys, tempfile
import rig

folder = tempfile.mkdtemp()

def write(name, text):
    path = os.path.join(folder, name)
    with open(path, "w") as fh:
        fh.write(text)
    return path

write("armlib.py", "SUFFIX = '_ctl'\n")
arm = write("arm.py",
    "import rig, armlib\n"
    "from maya import cmds\n"
    "ctrls = [rig.Node(cmds.createNode('transform', name=side + part + armlib.SUFFIX))\n"
    "         for part in ('_shoulder', '_elbow')]\n"
    "def names(count):\n"
    "    return [str(c) for c in ctrls[:count]]\n")

cmds.file(new=True, force=True)
result = rig.run(arm, {"side": "L"})             # inputs: names the file starts with
print([str(c) for c in result["ctrls"]])         # ['L_shoulder_ctl', 'L_elbow_ctl']
print(result.call("names", 1))                   # ['L_shoulder_ctl']
print(isinstance(result["ctrls"][0], rig.Node))  # True   rig is the session's rig
print("armlib" in sys.modules)                   # False  the run's modules stay with the run

write("armlib.py", "SUFFIX = '_CTL'\n")          # edit the helper: no reload
second = rig.run(arm, {"side": "R"})
print([str(c) for c in second["ctrls"]])         # ['R_shoulder_CTL', 'R_elbow_CTL']
```

| What | How |
|---|---|
| the file | runs as `__main__`, as `python arm.py` would: `__name__ == "__main__"`, `__file__` and `sys.argv[0]` are the path, `sys.path[0]` its folder, and `sys.modules["__main__"]` is the file while it runs (dataclasses, `typing.get_type_hints` and `pickle` of its classes work). rig executes the code itself, as `runpy.run_path` does, and never transforms it: it runs as it would typed line by line in the Script Editor |
| a list of files | `rig.run(["lib.py", "arm.py"])`: the files run one after the other in **one** namespace, as one long file would (**Several files**, below). Every file's folder goes first on `sys.path`, once each, in order. `rig.run("arm.py")` is `rig.run(["arm.py"])`; a path is a str or a `pathlib.Path`; an empty list raises `ValueError` |
| `inputs` | a mapping (a `dict`, or the `Run` of an earlier round) copied into the file's starting globals. Your dict is never rebound (a list in it is the same list). A module object is skipped (the file imports what it uses); a dunder name (`__author__`) raises `ValueError` |
| `argv=["--fast"]` | `sys.argv[1:]` |
| `shared=("studiolib",)` | top-level packages to share with the session instead of executing them again, with every plain package their code imports for the first time during the run |
| what it returns | a `Run`: the file's globals, as a read-only mapping (`result["ctrls"]`, `dict(result)`). It is the dict the file ran in, so a global its functions set later (`result.call("main", ...)`, a callback) shows. `result.call` calls one of its functions with the run's modules and its `__main__` shown (`pickle` of a class the file defined works there); `result.path` (the first file), `result.paths` (every file, in order), `result.modules` |
| undo | the whole run is **one** step, named `rig.run arm.py` (`rig.run lib.py, arm.py` for a list): one Ctrl+Z after a typo halfway through a build goes back to the start. A `rig.run` inside a run joins the outer step |
| given back after a run | `sys.argv`, `sys.path`, `sys.stdin` / `stdout` / `stderr`, `sys.excepthook` / `displayhook`, and rig's options (`set_options` in the file) |
| not given back | environment variables, the working folder, logging and warning settings, the scene, Maya callbacks, Qt windows, state held in a shared package |

**Shared, never executed again**: the standard library, an install
(site-packages, the interpreter, Maya, Program Files), a package with a
compiled member (it cannot load twice in one process), `rig` and every
package rig itself uses (cgmath), and the `shared=` names. An edit there
needs a restart; the run says so on `stderr` (`rig.run: changed on disk, but
shared with this session ...`). A plain package that a `shared=` package's code
imports for the first time during a run is the session's too, so `pickle` and
`inspect.getmodule` still find its classes after the run.

```python
fails = write("typo.py",
    "from maya import cmds\n"
    "root = cmds.createNode('transform', name='root')\n"
    "print(rooot)\n")
try:
    rig.run(fails)
except NameError as err:
    print(err.rig_run["root"])                   # root   what the file made before the error

quits = write("quits.py", "import sys\nsys.exit(3)\n")
try:
    rig.run(quits)                               # the host keeps running
except rig.RunExitError as err:                  # a RuntimeError
    print(err.code)                              # 3

args = write("args.py", "import sys\nARGS = sys.argv[1:]\n")
print(rig.run(args, argv=["--fast"])["ARGS"])  # ['--fast']
print(rig.run(args, second)["side"])           # R      a Run passes its names on, not its modules
```

An error in the file propagates as it is, with `err.rig_run` (the run so
far); `sys.exit(0)` ends the file normally, and `sys.exit(n)` with a failure
code raises `rig.RunExitError` (a `RuntimeError`) carrying `.code`, so
`mayapy` does not exit. `rig.run` returns a `rig.Run`, a read-only mapping of
the file's names.
`exit()` and `quit()` end the file as `sys.exit()` does, and the session gets
its `sys.stdin` back open.

**Several files.** A list of paths runs the files one after the other in
**one** namespace, as if they were one long file: a later file uses what an
earlier one defined, with no import, and `result.call` reaches every function
they define. Here `script2.py` never imports `script1.py`:

```python
script1 = write("script1.py", "def foo():\n    return True\n")
script2 = write("script2.py", "def bar():\n    return foo()\n")
test    = rig.run([script1, script2])
print(test.call("bar"))                           # True
print([os.path.basename(p) for p in test.paths])  # ['script1.py', 'script2.py']
```

* **Every path is checked before any file runs**: a missing one raises
  `FileNotFoundError`, and no file has run.
* **Each file** sees its own `__file__` and `sys.argv[0]` while it runs, but
  `sys.path[0]` is the first file's folder in every file: a file finds its
  own folder with `os.path.dirname(__file__)`. `argv` is every file's
  `sys.argv[1:]`; `inputs` are copied in once, before the first file.
* **The same name in two files**: the later one wins, silently, as with MEL
  `source` or one long file.
* **A module two files import** runs once: `isinstance` holds across the
  files.
* **Don't import a listed file** from a later one (`import lib` in
  `arm.py`): it runs a second time, as a module, and its classes are not the
  ones the run already made (`isinstance` is `False`). Use its names
  directly.
* **An error** in a file stops the run there: the files after it never run,
  and `err.rig_run` holds what the run made up to the error. `sys.exit(0)`
  in a file ends the run there, normally; a failure code raises
  `rig.RunExitError`, which names the file: `rig.run: b.py called sys.exit(3)`.
* **`__file__` is shared too.** It is each file's own path while that file
  runs, but a function from the first file that reads `__file__` when it is
  called later sees the path of the last file that ran.

**Paths: `~` and environment variables.** Each path is expanded before the
run, again and again until nothing changes, so a variable may hold `~` or
other variables; then `..` is walked. It comes out with forward slashes.

| You write | It means |
|---|---|
| `~/rigs/arm.py`, `~\rigs\arm.py` | your user folder: `USERPROFILE` on Windows, never the Documents folder Maya sets `HOME` to |
| `$HOME`, `${HOME}`, `%HOME%` | the same as `~` |
| `$USER` | `USER`, or your login name when it is not set (mayapy) |
| `$NAME`, `${NAME}`, `%NAME%` (Windows) | the variable; left as written when it is not set |
| `~/../$NAME` | combined: `..` is walked after the expansion |

```python
hello                     = write("hello.py", "greeting = 'hi'\n")
os.environ["RIG_SCRIPTS"] = os.path.dirname(hello)
print(rig.run("$RIG_SCRIPTS/hello.py")["greeting"])       # hi
os.environ["RIG_TOOLS"] = "${RIG_SCRIPTS}/sub/.."          # a variable holding a variable, and ..
print(rig.run("$RIG_TOOLS/hello.py")["greeting"])         # hi
try:
    rig.run("$RIG_NOT_SET/hello.py")
except FileNotFoundError as err:
    print("RIG_NOT_SET is not set" in str(err))           # True   the message names the unset variable
```

A path that is no file raises `FileNotFoundError`, naming the variables in it
that are not set; variables that refer to each other raise `ValueError`.

Limits:

* **Which modules other code sees.** A run hides the session's copy of a
  package only once the file imports it. While the run goes, code that is
  not the file's (a session callback, a thread, `pkgutil`, `mock.patch`,
  `exec`) sees the run's copy of the packages the file imported, and the
  session's copy of every other.
* **Callables, not strings, for Maya callbacks.** `cmds.button(command=build)`,
  never `command="build()"`: a string runs in Maya's `__main__`, which is not
  the file's after the run (and a session tool's string command fired during
  the run, or during `result.call`, finds the file's `__main__`).
* **Code a run made keeps that run's modules** when it runs later (a
  callback, a button): `from armlib import X` inside it gets the run's
  `armlib`, and `importlib.reload(armlib)` reloads the run's copy from disk.
  Callbacks it registered keep firing after the next run: remove them
  yourself. A thread the file started imports, after the run, what the
  session shows (rig swaps modules only on Maya's thread), and a `rig.run`
  from another thread while a run goes on raises `RuntimeError`.
* **Your classes do not cross rounds.** An object made by one run is not an
  instance of the next run's class of the same name (`isinstance` is
  `False`); rig nodes and plugs cross rounds fine, rig being shared.
* **Cost.** The first `rig.run` of a session reads the sources of rig and
  of the packages it uses (about 0.1 s); a later one costs its file. The
  import hook stays for the session, a few hundred nanoseconds per `import`
  statement; a build after a run takes the same time as before. The hook is
  one frame (`run.py`, `_import`) in an import's traceback, and a warning a
  module body gives with `stacklevel=2` is reported at that frame, not the
  importer (Python's own import machinery hides its frames; a hook in Python
  cannot).
* **Tracebacks show the file as it is now.** A traceback of an earlier
  run's code shows the lines on disk now, as in Python after an edit.

---

## 41. `rig.exec`: a string of code as if in a fresh Python

`rig.exec(source, inputs=None, *, argv=(), shared=())` runs a string of code
the way `python -c` would, with everything `rig.run` does for a file
(section 40): every module the code imports from **your own code** is
executed again from the file on disk, on every call, and the session's own
copies are never touched. It returns a `Run`, as `rig.run` does.

```python
import os, sys, tempfile
import rig

folder = tempfile.mkdtemp()
sys.path.insert(0, folder)                       # where your package lives

def write(text):
    with open(os.path.join(folder, "armkit.py"), "w") as fh:
        fh.write(text)

write("def build(side):\n    return side + '_arm_ctl'\n")
result = rig.exec("import armkit; name = armkit.build('L')")
print(result["name"])           # L_arm_ctl
print("armkit" in sys.modules)  # False  the run's modules stay with the run

# edit the module, run the same string again: no reload
write("def build(side):\n    return side + '_arm_CTL'\n")
again = rig.exec("import armkit; name = armkit.build('L')")
print(again["name"])                             # L_arm_CTL

def both_sides():
    return rig.exec("""
        import armkit
        names = [armkit.build(side) for side in SIDES]
    """, {"SIDES": ("L", "R")})                  # indented: dedented first

print(both_sides()["names"])                     # ['L_arm_CTL', 'R_arm_CTL']
```

| What | How |
|---|---|
| the code | runs as `__main__`, as `python -c` would: `__name__ == "__main__"`, no `__file__`, `sys.argv == ["-c", *argv]`, and `sys.modules["__main__"]` is the code's while it runs |
| `sys.path` | the session's, as it is: nothing goes first (`python -c` puts the working folder there, `python -P` doesn't) |
| indented code | dedented first (`textwrap.dedent`), as Python 3.14's `-c` does: a triple-quoted block indented inside a function runs as written, and a multi-line string in it loses that indent too |
| `inputs`, `argv=`, `shared=` | as `rig.run`'s: `inputs` is copied in once, a module is skipped, and a dunder name (`globals()` as it is) raises `ValueError` |
| what it returns | a `Run`: `result["name"]`, `result.call(...)`; `result.source` is the code that ran (dedented), `result.path` is `None` and `result.paths` is `()` |
| undo | one step, `rig.exec` and the code's first line, 40 characters at most: `rig.exec import armkit; name = armkit.build('L')` |
| errors | propagate with `err.rig_run`; a traceback names the code `<rig.exec 1a2b3c4d>` (its digest) and shows its line, as long as a `Run` of that code lives (the error's `rig_run`, a callback the code made); `sys.exit(3)` raises `rig.RunExitError`: `rig.exec: the code called sys.exit(3)` |
| `from rig import *` | leaves `exec` out (it is not in `__all__`), so a bare `exec` stays Python's: write `rig.exec` |

What is shared and never executed again, what comes back after a run, and
the limits are section 40's.

---

## 42. A cgmath Scene in Maya

A cgmath `Scene` (`cgmath.render`) is what an fbx holds: the nodes at rest,
the takes over them, and each mesh with what deforms it, joined by uuid
(`scene.renderables()`). `rig.load_scene(path)` reads one by its extension
(`.fbx`, `.obj`, `.glb`, or a cgmath `.npz` / `.json` / `.pkl`) and builds
it; `rig.create_scene(scene)` builds one in memory. Each part is rig's own
create, in the order a rig binds: the nodes, then mesh by mesh its shape
under its node, its blendShape (in-betweens, weights) and its skin (bound at
rest), then the active take keyed. One undo step; a `List` of what was made.
The parts are joined by what the call made, so the nodes keep Maya's own
uuids and one scene builds any number of times. `uuids=True` gives every node
and shape its data's uuid (`Node(uuid)` finds it); a second build of the same
scene is then refused before anything is made: `scene.renew_uuids()` first.

<!-- notest -->
```python
import rig
from cgmath.render import Scene

made  = rig.load_scene("hero.fbx", textures=False)  # Scene.load_fbx's flags pass through

scene = Scene.load_fbx("hero.fbx")                  # the same, step by step
rig.create_scene(scene)
rig.create_scene(scene, parent="copy_grp")  # a second copy: no flag, Maya's own uuids
rig.create_scene(scene, uuids=True)         # the nodes hold the data's uuids: Node(uuid) finds them
scene.renew_uuids()                         # a second copy holding its uuids takes fresh ones first
rig.create_scene(scene, uuids=True)
```

By hand, the steps are the classes' creates; each part finds the others by
uuid, so the nodes and the meshes are made with `uuids=True` (an explicit
target wins: `BlendShape.create(mesh, item)`):

<!-- notest -->
```python
from rig.nodetypes import BlendShape, Mesh, SkinCluster, Transform

nodes = Transform.create_hierarchy(scene.hierarchy, uuids=True)   # the bind pose, the data's uuids
for item in scene.renderables():
    Mesh.create(item, uuids=True)                                 # under the node its parent_uuid names
    if len(item.morphs):
        BlendShape.create(item)                                   # on the mesh holding item.mesh.uuid
    if item.skin is not None:
        SkinCluster.create(item)                                  # each influence the joint of its node's uuid
nodes[0].key_hierarchy(scene.clip.active, uuids=True)             # the take, by uuid: the first root and what is below it
```

`with rig.uuids():` does it for a block: every create from data in it that is
not given `uuids=` takes its data's uuids (`uuids=None`, every create's
default, is what the block says; outside one, `rig.set_options(uuids=)`,
False unless set), and a create given no target finds it by uuid, plain data
as well as a `Renderable`: a node or a shape goes under the node holding its
data's `parent_uuid` (`parent=`, `transform=` and `hierarchy=` win),
`SkinCluster.create(skin)` binds the shape holding `skin.mesh_uuid`,
`BlendShape.create(morphs)` deforms the shape holding the morphs'
`mesh_uuid`, `key_hierarchy(clip)` keys by uuid. An explicit `uuids=` wins,
`rig.uuids(False)` turns it off inside a block, the setting comes back as the
block ends (on an exception too), and a `rig.run` gives it back as every
option. The checks stay: a second build of the same data inside a block is
refused before anything is made (`scene.renew_uuids()` first).

<!-- notest -->
```python
import rig
from cgmath.render import Scene
from rig.nodetypes import BlendShape, Mesh, SkinCluster, Transform

scene = Scene.load_fbx("hero.fbx")
with rig.uuids():
    Transform.create_hierarchy(scene.hierarchy)  # every node holds its data's uuid
    Mesh.create(scene.meshes[0], scene.uvs[0])   # the shape under the node its parent_uuid names
    SkinCluster.create(scene.skins[0])           # on that shape (its mesh_uuid), the joints by name
    BlendShape.create(scene.morphs)              # one mesh's targets, on the shape of their mesh_uuid
    rig.create_scene(scene2)                     # or a whole scene: create_scene(scene2, uuids=True)
```

Left out, each with one warning naming the count: cameras and lights (rig
has no class for them) and materials (a later release; the shapes join
`initialShadingGroup`). A mesh with targets of two blendShape deformers is
refused (`BlendShape.create(mesh, item, deformer=...)` builds each), and so
is a skin in a scene of takes alone (no bind pose to bind at).

## 43. `rig.fuse()`: math in one node

Prototype. Inside `with rig.fuse():`, rig's math builds no node: an operator
or a math function given plugs (scalars, vectors, eulers, quaternions,
matrices), numbers or fused values returns a `rig.Fused` value, an
expression. It becomes a plug
when rig needs one: when it is connected (`plug << value`, a List or a Node
`<<`), given to a function that does not fuse, put in a List, or read
(`str()`, `.get()`). rig then compiles it into a `rigExpression` node, from
rig's plug-in `rig.mll`: one node computes a whole chain of math, and the
Attribute Editor's Notes show what it computes, in Markdown.

```python
import rig
from maya import cmds
from rig import Node, condition, functions as F, vector as V

cmds.file(new=True, force=True)
a   = Node.create("transform", name="a")
b   = Node.create("transform", name="b")
out = Node.create("transform", name="out")
far = Node.create("transform", name="far")
a.t << [1.5, -2, 3.25]
b.t << [0.5, 4, -1]

with rig.fuse("demo"):
    u = (a.tx * 2 + b.ty) * F.rev(a.sx * 0.5)   # a Fused value: no node yet
    print(repr(u))           # Fused(scalar: (((a.translateX * 2) + b.translateY) * rev((a.scaleX * 0.5))))
    out.tx << u                                          # one node now: demo
    out.ty << condition(u > 3, a.ty, u)                  # uses u: joins demo
    far.t  << V.normalize(a.t - b.t) * F.clamp(u, 0, 5)  # joins it too

print(cmds.ls(type="rigExpression"))                   # ['demo']
print(cmds.getAttr("out.ty"), cmds.getAttr("far.ty"))  # -2.0 -2.830031906222678
print(cmds.getAttr("demo.notes").splitlines()[-1])
# - `vectorOut[0] = (normalize((a.translate - b.translate)) * clamp(scalarOut[0], 0, 5))`
```

Where a value goes: a block is one node. Every value materialized in the
block goes into the block's first node that can take it:

* a node cannot take a value that would close a ring through nodes outside
  it, by connections that can change: a cycle, or a loop the evaluation
  manager evaluates serially. A value reading what the node drives (a
  `motionPath`'s position, when the node drives its `uValue`) goes to the
  block's next node, or starts one. What can change: what is connected, what
  that affects, and a transform's keyable channels (an animator keys a
  control later). A setting nothing drives (a rider's `uDefault`, a dynamic
  attribute nobody connects or keys) closes no ring, even on a node the block
  drives;
* where a value goes counts too. A value connected into what the node
  reads goes to the next node. A value connected into a node that leads back
  to what it reads (each of `rail_spine`'s controls gets a `u` from the
  distances between the controls) loops whichever node computes it: it is
  computed in a small node of its own, so the loop the evaluation manager
  evaluates serially holds only that node, not the block's;
* a node holds up to 10,000 instructions: a bigger block gets one more node;
* a value another node already outputs is read from that output, unless the
  value goes where that leads back to the node. Maya takes every input of a
  node to affect all its outputs, so that would close a ring through an
  input the value does not even use: `x` computed in a node that also
  reads `d.tx` (for another value), then `d.tx << x` or `d.tx << x * 3`.
  The value computes that part again from its plugs, in a node of its own.

So the block decides how many nodes: `examples/rail_spine.py` inside one
`with rig.fuse():` builds 6 `rigExpression` nodes for its 20 riders (its
controls' `u` in small ones of their own), 125 nodes in all (rig's own
network: 1,723; what is left is mostly the riders, the debug cubes and the
curve sampling), and `examples/limb_twist.py` one `rigExpression` and no other
math node (76 nodes in its network, 9 fused). One node computing many
riders runs on one thread: a block around
each rider instead gives a node or two per rider, which play back in
parallel. With `set_options(fuse=True)` and no block, a value joins the node
made just before it when it uses what that node computes, else it gets a new
node; and the rule above holds there too: a value going where that leads
back to the node gets a node of its own.

What fuses: the operators (`+ - * / // % **`, unary `-`, `< <= > >= == !=`,
`& | ^ ~`), `.x` / `.y` / `.z` of a vector, a `[a, b, c]` vector, and
`functions` (`abs floor ceil trunc int round sign sqrt exp log pow rev clamp
min max sum avg equal choice searchsorted all any argmin argmax`, the
comparisons and `logical_*`), `condition`, `lerp`, all of `trigonometry` but
an angle plug given straight to a trig function, `vector` (`dot cross length
normalize dist lerp slerp elerp angle angle_degrees triple_product`), `slerp`
/ `elerp` / `angle` / `angle_degrees` of vectors, every `tween` curve and
`interpolate` (`sequence interp smoothstep smootherstep inverse_lerp`).
rig's own multi-node functions fuse inside: `sequence` runs its own body on
the fused values, its `searchsorted`, its `choice`s and its `method` (yours
too) all in the node. A `List` fuses row by row, as rig broadcasts it: an
operator on Lists (`lefts.t + rights.t`) or a function given one
(`V.normalize(points)`, `F.clamp(lst.tx, 0, 1)`, `rig.blend(a.wm, b.wm,
mids.weight)`) is every row in the block's node, and so are rows in a plain
list (`rig.blend(a.wm, b.wm, [0.25, 0.5, 0.75])`); a row that does not fuse
leaves every row to rig's nodes.

Matrices, quaternions and eulers fuse too: their operators (a matrix's `*` /
`+` / `-` / `**` and a vector times a matrix, a quaternion's `*` / `+` / `-` /
`**`), all of `matrix` (`decompose` with its `outputRotate`, `outputScale`,
`outputShear`, `outputQuat` and their channels, `compose`, `inverse`,
`transpose`, `multiply`, `add`, `lerp`, `blend`, `slerp`, `pow`,
`normalize`, `aim`, `fourbyfour`, `translation`, `rotation`, `scale_of`,
`axis`, `row`, `column`, `determinant`, `transform_point`,
`transform_vector`, `dist`, `to_euler`, `to_quaternion`), all of
`quaternion` and `euler`, and the verbs (`rig.inverse`, `rig.slerp`,
`rig.to_euler`, ...). So does rig's type shorthand: `node << matrix`
decomposes into the node's `s` / `r` / `t` / `shear` in its rotate order,
`node.t << matrix`, `node.r << quaternion`, `curve.cv[:] << matrices`, ...
A rotation goes into a `rotate` (and a scalar of degrees into an `rx`)
through an angle output, with no `unitConversion`. A math node made by hand
in the block (`rn.composeMatrix()`, `rn.decomposeMatrix()`) is computed in
the block's node too: its inputs are held, and its outputs read as what
Maya's node computes from them. Anything else (curve sampling,
`motionPath`, any other node or function) builds rig's nodes as without the
block, from the fused values' plugs. A block never fails because of what it
holds.

```python
from rig import List

lefts  = List(Node.create("transform", name=f"left{i}") for i in range(3))
rights = List(Node.create("transform", name=f"right{i}") for i in range(3))
mids   = List(Node.create("transform", name=f"mid{i}") for i in range(3))
lefts.tx  << [0, 1, 2]
rights.tx << [4, 5, 6]
with rig.fuse("mid"):
    mids.t << (lefts.t + rights.t) * 0.5          # 3 rows, one node
print(cmds.ls("mid*", type="rigExpression"), [cmds.getAttr(f"mid{i}.tx") for i in range(3)])   # ['mid'] [2.0, 3.0, 4.0]
```

```python
from rig import interpolate, tween

eased = Node.create("transform", name="eased")
with rig.fuse("ease"):
    w = tween.in_out_sine(F.clamp(a.tx / 4, 0, 1))    # the curve's own math, fused
    eased.t << interpolate.sequence(w, [0, 0.5, 1], [a.t, b.t, a.t * 2])

print(cmds.ls("ease*", type="rigExpression"), cmds.ls(type="container"))  # ['ease'] []
print([round(v, 4) for v in cmds.getAttr("eased.t")[0]])                  # [0.8827, 1.7039, 0.6264]
```

```python
from rig import matrix, quaternion

a.r << [30, 45, 0]
rider = Node.create("transform", name="rider")
with rig.fuse("rider"):
    m = a.worldMatrix[0] * b.worldInverseMatrix[0]    # a fused matrix
    print(repr(m))                                     # Fused(matrix: (a.worldMatrix * b.worldInverseMatrix))
    half = quaternion.pow(matrix.to_quaternion(m), 0.5)   # half the rotation
    rider << matrix.compose(rotate=half, translate=matrix.translation(m))

print(cmds.ls("rider*", type="rigExpression"), cmds.ls(type="decomposeMatrix"), cmds.ls(type="unitConversion"))  # ['rider1'] [] []
print([round(v, 4) for v in cmds.getAttr("rider.r")[0]])                                                         # [13.7581, 22.4675, -3.2468] (rig's network's)
```

```python
with rig.fuse():
    try:
        if a.tx > 0:                                  # no truth value, as a plug
            pass
    except TypeError as err:
        print(type(err).__name__)                     # TypeError
    print(a.tx in [b.tx, a.tx])                       # True (two plugs: the same plug?)
```

The fused node follows numpy, in doubles: `%` is floor modulo (`-1.25 % 3`
is `1.75`), `round` is half to even, `sign(0)` is `0`, a division by zero is
`inf` or `nan`, a test is true when it is not `0`. Three guards keep a `nan`
out of the scene (rig.mll 1.3):

* `asin` and `acos` clamp their input to [-1, 1], as Maya's nodes do, and as
  a plain number folds: the dot product of two unit vectors rounds to
  `1.0000000000000002`, whose `acos` would be `nan`;
* `normalize` of a zero vector is the zero vector;
* no output is `nan` or `inf`: one that would be is `0` (a quaternion or a
  matrix, the identity). Only what a Maya node is given: inside the node
  `1 / 0` is `inf`, so `clamp(1 / x, 0, 10)` is `10` at `x = 0`, where
  `1 / x` connected as it is gives `0`. Between fused nodes nothing is
  altered either: one reads another's value off its raw twin (`scalarRaw[]`,
  `vectorRaw[]` ... beside `scalarOut[]`, `vectorOut[]` ...), so that
  `clamp` is `10` whichever block or node holds the division. A fused
  output used as a plain plug after its block is what Maya reads: `0`.

rig's network keeps Maya's node rules, so the two can differ
there, and in rig's float32 stages (under 1e-6): Maya's divide, modulo, log
and normalize nodes hold the value they last gave when their input is one
they refuse, and its power node gives `nan`. Matrices, quaternions and
eulers follow Maya's nodes, in doubles: `decompose` gives `decomposeMatrix`'s
euler (Maya's own decomposition: a half turn about y is `(0, 180, 0)`), its
quaternion's sign and its negative scale (on z), `slerp` goes the shortest
way, `blend` is `blendMatrix`'s, `aim` is `aimMatrix`'s. They differ from
rig's network only where it has a float stage (`fourbyfour`'s rows, `lerp`'s
`1 - weight`), and where Maya's answer is its algorithm's accident: the
inverse of a singular matrix (rig.mll's is the identity) and the
decomposition of a matrix with two rows along each other (rounding decides,
in both).

A fused value is built when it is used, not when it is written, so:

* what rig checks when it builds (a locked container, a deleted input)
  raises where the value is used: an input deleted in between raises
  rig's `"... already deleted!"`, before anything is built;
* a fused call is not memoized: the same call twice gives two equal
  values, which build to one output (in a later block too, below);
* rig's node counts and node types are not those of its network (one
  `rigExpression` node instead), and a value has no node name until it is
  built;
* a fused rig function makes no container and publishes no plug (no
  `sequence1` with its `x` / `xp` / `yp` / `output`);
* `decompose(m)` is its `outputTranslate`, whose siblings (`.outputRotate`,
  `.outputQuatW`, ...) are read off it, as off a `decomposeMatrix`'s, and so
  are those of a List of them;
* a math node made by hand is no node until it is used as one: its name, a
  method, an input set once an output was read, or anything outside the
  block makes it (where it was made, its inputs connected), and the values
  that read it then read the node;
* `choice` reads its selector as Maya's node does (rounded half away from
  zero); out of range it gives the first or the last token, where Maya's node
  keeps the value it had;
* a scalar `smoothstep` whose left edge is above its right one is rig's
  formula, a falling ramp, as for numbers and vectors; rig's network uses
  Maya's `smoothStep` node there (Maya 2024 and later), which steps from 0 to
  1 at the left edge;
* `"text" % value` formats the text, as Python does with anything that
  indexes, where rig raises for a plug (a Plug is a str, so its `%` runs
  first). For the modulo of the plug of that name, write
  `Plug("node.attr") % value`.

* The block is one undo step. `rig.fuse("arm")` names its node `arm`:
  `arm1`, `arm2` ... when a node has the name (above, the block's node
  is `rider1`: the transform is `rider`), and for the block's next
  nodes. A block with no name makes `rigExpression1`, `rigExpression2`
  ... Name a block unlike the nodes built in it: Maya numbers both in one
  series (a block `rider` in a loop that makes the joints `rider1`,
  `rider2` ... takes some of their numbers).
* `with rig.fuse("arm") as io:` gives the block, which stands in for its
  node once it made one: `str(io)` is the node's name, so
  `cmds.select(io)` selects it; `io.notes`, `io.vectorOut[0]`,
  `io.rename(...)` are the node's; `io.node` is the node, `io.nodes` a List
  of every node the block made (`arm`, `arm1` ...), and `rig.unfuse(io)`
  unfuses them all. It holds no node before the block's first connection,
  nor after a block that left no `rigExpression`: nothing in it was worth
  fusing (the one-op rule made rig's own node, below), nothing was
  connected, or the plug-in is missing. Then `bool(io)` is False, and
  `str(io)` is a sentence saying why, which names no node:
  after `with rig.fuse("arm") as io: out.rx << a.tx * 2`, `cmds.select(io)`
  raises `TypeError: Object rig.fuse('arm') left no rigExpression: ...
  rig built its own node: mul1 (a lerp) is invalid`, and
  `cmds.objExists(io)` is False.
* As the block ends, a node of it whose network rig makes in one node
  becomes that node (the one-op rule): `dst.tx << a.tx + b.tx` alone in a
  block leaves a `sum`, `node << matrix` one `decomposeMatrix`,
  `dst.rx << a.tx * 2` a `lerp` and the `unitConversion` Maya inserts into
  the rotate. The conversion nodes Maya inserts on a connection
  (`unitConversion`, `timeToUnitConversion`, `unitToTimeConversion`) do not
  count: rig's node and its conversions play back as fast as a one-op
  `rigExpression`, or faster. A node rig's network makes in more stays
  fused: two values of one op each, a vector clamp. The rule runs as a
  block ends, under `set_options(fuse=True)` too; what the option alone
  fuses is in no block, and stays fused.
* After the block, its nodes' outputs are reused wherever rig sees where a
  value goes:
  * The block's value, connected later (`out3.t << total`), reads the
    output that computes it.
  * So does the same expression written in a later block, in the same top
    container. As with rig's memo, an equal value written in another top
    container gets its own node.
  * Not when where the value goes leads back into the node, which reads
    all its inputs for every output (`helper.t << total`, when the node
    reads `helper.t`). The value is then computed again, in a node of its
    own.
  * Not when rig cannot see where it goes: `str(total)`, or the same
    expression written with fuse off, which is rig's network as always.
  * A node the one-op rule made computes that value alone: anything reads
    it.
* `rig.set_options(fuse=True)` fuses everywhere, as one endless block (and
  `fuse = true` in `_defaults.toml`).
* Inside a block, `rig.set_options(fuse=False)` turns fusing off for the
  rest of it (a block opened after it fuses), and `fuse=True` back on.
* A file given to `rig.run`, or code given to `rig.exec`, fuses as what runs
  it does: `with rig.fuse(): rig.run("arm.py")` fuses the file's math into
  the block's node. A `rig.set_options(fuse=False)` in the file holds for
  the rest of the run only, as every option a run sets (a run gives them
  back).
* Every public function of rig's math libraries fuses, or says why it does
  not (`rig._internal.fuse.NOT_FUSED`: `inf()`, a number). `rig.random`'s
  generators draw a value per seed and trigger (the scene's time by default)
  with rig.mll's integer hash: the same frame always gives the same value.
  rig's network steps an LCG through a DG cycle at each evaluation instead,
  so its numbers are others, and `rig.unfuse` rebuilds that network. The
  seed is one of the node's float inputs, set and not connected: editable
  on the node after the build. `frame()` is the node's own time input (no
  animCurve), `pi()` the number pi (rig's network's native `pi` node gives
  180 on Maya 2024 and later: an angle read in degrees), and `cumsum`,
  `diff` and `vector.rotate` fuse, so does a `choice` whose selector is a
  List: one choice per row, the tokens shared.
* A List the values of a block are appended to holds them as plugs of the
  block's node; a list function given it (`max`, `min`, `sum`, `avg`,
  `cumsum` ...) reads them back as the values they are, in the node.
* `rn.angleBetween()` made by hand is a stand-in, as `rn.composeMatrix()`
  is: its `axis`, `angle` and `euler` are Maya's own turn of `vector1` onto
  `vector2` (`MQuaternion(a, b)`), for parallel and opposite vectors too.
* `constant([plug, ...])` fuses; `constant(numbers)` stays rig's node, a
  value to edit after the build.
* rig's plug-in, `rig.mll` (1.3), is loaded when fusing starts: already loaded,
  else from `RIG_PLUGIN` (its path), else by name from `MAYA_PLUG_IN_PATH`, else
  its build for this Maya next to rig's source, `rig/plugins/<version>/rig.mll`
  (`plugins/build.bat` writes it there; `build.sh` writes `rig.bundle` on
  macOS); one that is not there or does not load is skipped.
  Without it, the block builds rig's nodes, with one warning per session. rig
  asks Maya each time a block opens: a plug-in unloaded by hand is loaded
  again, and one loaded by hand after that warning is used.
* A saved scene needs only the plug-in: the program is an int array and the
  constants a double array on the node. But the Maya that opens it has to
  find `rig.mll` by itself, by the scene's `requires "rig"` line: put
  `rig/plugins/<version>` on `MAYA_PLUG_IN_PATH` (a module file's
  `MAYA_PLUG_IN_PATH+:=rig\plugins\2025` line) for everyone who opens such
  scenes. In a session that never fused, without that folder on the path,
  the node opens as an `unknown` node and everything it drives reads `0`,
  a scale too (the node and its connections are kept: the scene opens right
  where the plug-in is found). `rig.unfuse()` before a hand-over removes the
  need: in the scene that owns the node, not through a reference (Maya
  deletes no referenced node, so `rig.unfuse()` refuses one).
* `set_options(maya_version=...)` targeting another Maya turns fusing off
  (one warning): the scene must open where the plug-in may not exist.

`rig.unfuse()` turns fused nodes back into rig's own network. What each
connected output computes is built with rig's functions and operators, as
without `rig.fuse()`, and drives what the output drove; the node is
deleted. It reads the node alone (its program, its numbers and its inputs),
so a scene saved and opened again unfuses too.

```python
src = Node.create("transform", name="src")
src.t << [1, 2, 3]
dst = Node.create("transform", name="dst")
with rig.fuse("calc"):
    dst.t << rig.vector.normalize(src.t) * 2 + rig.matrix.translation(src.worldMatrix[0])
print(cmds.ls("calc*", type="rigExpression"))     # ['calc']
made = rig.unfuse("calc")
print(sorted(cmds.nodeType(str(n)) for n in made))      # ['multiplyDivide', 'normalize', 'plusMinusAverage', 'translationFromMatrix']
print([round(v, 4) for v in cmds.getAttr("dst.t")[0]])  # [1.5345, 3.069, 4.6036] (as fused)
```

* `rig.unfuse("calc", ...)` unfuses the nodes given; no argument,
  every one in the scene. It returns a List of the nodes it made, and is one
  undo step. A node in a container has its network made in it; a locked
  destination is connected and stays locked.
* An operation comes back as the rig call that makes it (`a + b`,
  `rig.matrix.aim`, `rig.quaternion.slerp` ...), a decomposition's parts
  off one `decomposeMatrix`, a `choice` of three tokens or more as one
  `choice` node. A rig function
  the block traced (`smoothstep`, `sequence` ...) comes back as the
  operations it is made of.
* The values are rig's network's: where Maya's nodes and numpy differ
  (above), they follow Maya's nodes. Inside a `rig.fuse()` block it raises
  RuntimeError (the block would fuse the network again).

---

## Where to go next

| Read | For |
|---|---|
| [`GUIDE.md`](GUIDE.md) | the operator table, the conventions, the map, the verified behaviour |
| [`spec/CHEATSHEET.md`](spec/CHEATSHEET.md) | every attribute spec, kwarg and modifier |
| [`bridges/CHEATSHEET.md`](bridges/CHEATSHEET.md) | `maya.cmds` returning nodes, and the node factories |
| [`nodetypes/CHEATSHEET.md`](nodetypes/CHEATSHEET.md) | the node classes and their typed methods |
| [`examples/README.md`](examples/README.md) | four complete builds |
