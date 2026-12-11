# `rig.bridges` — cheatsheet

One runnable block per behaviour of `rig.bridges.commands` (`rc`) and
`rig.bridges.nodes` (`rn`), plus `Node.wrap`. The blocks run top to bottom as
one script and share a namespace; the imports in **Setup** are reused
everywhere below. Any section that needs a clean scene resets it first.

Concepts and the file map live in [`README.md`](README.md).

## Contents

| # | Section | Covers |
|---|---|---|
| — | [Setup](#setup) | mayapy / Maya init, the three imports |
| 1 | [Import surface](#1-import-surface) | lazy wrappers, caching, `dir()`, unknown names |
| 2 | [Commands return `Node` and `List`](#2-commands-return-node-and-list) | `createNode`, `polyCube`, `ls`, `listRelatives` (full paths), empty results, broadcasting |
| 3 | [Values pass through](#3-values-pass-through) | `getAttr`, `objExists`, `nodeType`, `xform`, `listAttr`, the two wrap traps |
| 4 | [Arguments go in as strings](#4-arguments-go-in-as-strings) | `Node` / list-of-`Node` / `Plug` arguments, in args and kwargs |
| 5 | [The `_NO_COERCE` list](#5-the-_no_coerce-list) | nine commands whose arguments reach Maya untouched |
| 6 | [Only created nodes join the active container](#6-only-created-nodes-join-the-active-container) | queries and edits never capture, `container=False`, what refuses |
| 7 | [`Node.wrap` for manual use](#7-nodewrap-for-manual-use) | converting raw `maya.cmds` results |
| 8 | [Factories: the create kwargs](#8-factories-the-create-kwargs) | `name` / `n`, `parent` / `p`, `skipSelect` / `ss`; `shared=` refused, `s=` is the scale |
| 9 | [Attribute kwargs go through `<<`](#9-attribute-kwargs-go-through-) | scalars, compounds, multis, plugs, enum field names, matrices, specs come after |
| 10 | [Keyword collisions](#10-keyword-collisions) | `and_`, `or_`, `not_` |
| 11 | [Keyword-only signature](#11-keyword-only-signature) | `rn.blinn("x")` vs `rn.blinn(name="x")`; the bare shader vs `Blinn.create` |
| 12 | [Factories and the container scope](#12-factories-and-the-container-scope) | `container=False`, nested-scope name prefix |
| 13 | [Plugin node types and `_refresh_node_types`](#13-plugin-node-types-and-_refresh_node_types) | the cached type set, `rc.createNode` and `unknown` nodes |

---

## Setup

```python
from maya import standalone
try:
    standalone.initialize()          # running from mayapy; inside Maya this raises and is skipped
except Exception:
    pass
from maya import cmds
cmds.file(new=True, force=True)

from rig import Node, List, container
from rig.bridges import commands as rc
from rig.bridges import nodes as rn
```

---

## 1. Import surface

`rig.bridges/__init__.py` is empty; import the two submodules by name. Every
`rc.<name>` is built on first access and cached, and keeps the real
`maya.cmds` function reachable as `__wrapped__`.

```python
print("ls" in dir(rc),        "createNode" in dir(rc))        # True True
print("transform" in dir(rn), "plusMinusAverage" in dir(rn))  # True True
print(rc.ls is rc.ls,         rc.ls.__wrapped__ is cmds.ls)   # True True -- built once, cached
print(rc.ls.__qualname__,     rn.transform.__qualname__)      # rig.bridges.commands.ls rig.bridges.nodes.transform
```

A name that is not a `maya.cmds` callable, or not a registered node type, is
an `AttributeError` that says which:

```python
for probe in (lambda: rc.noSuchCommand, lambda: rn.noSuchNodeType):
    try:
        probe()
    except AttributeError as err:
        print(err)
# 'rig.bridges.commands' has no command 'noSuchCommand' (no such attribute in maya.cmds)
# 'rig.bridges.nodes' has no node type 'noSuchNodeType' (no such Maya nodetype registered). If you just loaded a plugin, call ``rig.bridges.nodes._refresh_node_types()``.
```

---

## 2. Commands return `Node` and `List`

A string result is a `Node` in its typed class (`Transform`, `Mesh`, ...), a
list result is a `List`; `str(node)` is the real Maya name.

```python
cmds.file(new=True, force=True)
cube = rc.createNode("transform", name="cube")
print(repr(cube), str(cube))    # Transform("cube") cube
print(rc.polyCube(name="box"))  # List([Transform("box"), DGNode("polyCube1")])
cmds.select("cube", "box")
sel = rc.ls(sl=True)
print(sel, type(sel).__name__)          # List([Transform("cube"), Transform("box")]) List
print(rc.listRelatives("box", s=True))  # List([Mesh("boxShape")])
```

Empty stays empty, and `None` stays `None` — whatever the command itself does:

```python
print(rc.ls("nothing_*"), rc.listRelatives("cube", p=True))   # List([]) None
```

A `List` broadcasts, so a query result takes `<<` directly:

```python
sel.ty << 2
print(sel.ty, cmds.getAttr("box.ty"))            # List([Plug("cube.translateY"), Plug("box.translateY")]) 2.0
```

`rc.listRelatives` asks Maya for full paths, whatever `fullPath=` or `path=`
say. Maya's own answer is each node's name, which nodes under different
parents share, and no node is cast from a shared name:

```python
for side in ("left", "right"):                # a "part" under each: two nodes, one name
    rc.parent(rc.polyCube(name="part")[0], rc.createNode("transform", name=side))
print(cmds.listRelatives("left", c=True))  # ['part']
print(rc.listRelatives("left", c=True))    # List([Transform("left|part")])
```

---

## 3. Values pass through

Booleans, numbers and strings that are not node names come back unchanged. A
list of values is still a `List`; a list of non-node strings is a plain
`list`.

```python
cube.tx << 5
print(rc.getAttr("cube.tx"), rc.objExists("cube"), rc.nodeType("cube"))  # 5.0 True transform
print(rc.getAttr("cube.t"))                                              # List([(5.0, 2.0, 0.0)])
print(rc.xform("cube", q=True, ws=True, t=True))                         # List([5.0, 2.0, 0.0])
print(rc.listAttr("cube", k=True)[:2])                                   # ['visibility', 'translateX'] -- not node names: a plain list
print(rc.delete("box"))                                                  # None
```

Trap one: a string *value* that happens to name a node is wrapped as that
node.

```python
cmds.addAttr("cube", ln="label", dt="string")
cmds.setAttr("cube.label", "persp", type="string")
print(repr(rc.getAttr("cube.label")))  # Transform("persp") -- the value names a node, so it is one
cmds.setAttr("cube.label", "hello", type="string")
print(repr(rc.getAttr("cube.label")))  # 'hello'
```

Trap two: plug strings collapse to their node (`Node("a.tx")` strips the
attribute), so `plugs=True` is lost. Ask the DSL, or raw `cmds`, for plugs.

```python
other = rc.createNode("transform", name="other")
other.tx << cube.tx
print(rc.listConnections("other.tx", p=True))    # List([Transform("cube")]) -- the attribute is gone
print(cmds.listConnections("other.tx", p=True))  # ['cube.translateX']
print(other.tx.get_inputs())                     # List([Plug("cube.translateX")])
```

---

## 4. Arguments go in as strings

A `Node` becomes its name, a list or tuple holding any `Node` becomes a list
of names, in positional and keyword arguments alike. A `Plug` is already a
`str`.

```python
cmds.file(new=True, force=True)
root = rc.createNode("transform", name="root")
a    = rc.createNode("transform", name="a")
b    = rc.createNode("transform", name="b", parent=root)      # a Node in a kwarg
print(rc.parent(a, root))                                      # List([Transform("a")])
print(sorted(str(x) for x in rc.listRelatives(root, c=True)))  # ['a', 'b']
print(rc.parent([a, b], world=True))                           # List([Transform("a"), Transform("b")]) -- a list of Nodes
print(rc.getAttr(a.tx))                                        # 0.0 -- a Plug argument
```

---

## 5. The `_NO_COERCE` list

Nine commands carry callback strings, expressions or code to evaluate, so
their arguments reach Maya exactly as written. Pass names to those.

```python
from rig.bridges.commands import _NO_COERCE

print(sorted(_NO_COERCE))
# ['error', 'evalDeferred', 'expression', 'redo', 'scriptJob', 'scriptNode', 'undo', 'undoInfo', 'warning']
expr = rc.expression(s="a.ty = a.tx * 2;", o=str(a))         # str(node), not node
print(repr(expr))                                             # DGNode("expression1") -- results still wrap
a.tx << 3
print(cmds.getAttr("a.ty"))                                   # 6.0
```

In Maya 2025 `maya.cmds` stringifies a `Node` on its own, so `o=a` would also
have worked; the bridge does not rely on that anywhere else.

---

## 6. Only created nodes join the active container

Inside `with container(...)`, the nodes a wrapper *creates* are added to the
container — tracked through Maya's node-added message, not read off the
result. A query never captures what it finds; an edit never captures what it
touches.

```python
cmds.file(new=True, force=True)
ctrl = rc.createNode("transform", name="ctrl")           # made OUTSIDE any scope
mesh = rc.polyCube(name="mesh")[0]
with container("build") as ctn:
    driven = rc.createNode("transform", name="driven")  # created here: joins
    found  = rc.ls("ctrl")                              # a query: ctrl stays out
    shape  = rc.listRelatives(mesh, s=True)             # so does meshShape
    value  = rc.getAttr("ctrl.t")                       # a value: nothing to add
print(repr(ctn), cmds.container("build", q=True, nodeList=True))   # Container("build") ['driven']
```

Commands that return nodes they merely touched capture none of them, and a
command that creates more than it returns enrols all of it:

```python
cmds.file(new=True, force=True)
kid = rc.createNode("transform", name="kid")
with container("build"):
    root = rn.transform(name="root")
    rc.parent(kid, root)                                 # returns the child; the child stays out
    box = rc.polyCube(name="box")                       # returns transform + polyCube; the shape joins too
print(cmds.container("build", q=True, nodeList=True))    # ['root', 'polyCube1', 'box', 'boxShape']
```

`container=False` keeps the created nodes out. It is popped before the call
reaches Maya, on any command; on a query it is accepted and changes nothing:

```python
cmds.file(new=True, force=True)
ctrl = rc.createNode("transform", name="ctrl")
with container("build"):
    driven = rc.createNode("transform", name="driven")
    found  = rc.ls("ctrl", container=False)              # same as without the flag
    loose  = rc.createNode("transform", name="loose", container=False)
print(cmds.container("build", q=True, nodeList=True))    # ['driven']
```

Maya's default nodes refuse membership with a warning per node and stay out
— which you only see when one is *created* in a scope, since a query no
longer offers them:

```python
with container("scope"):
    cams = rc.ls(type="camera")                          # quiet: a query adds nothing
print(cams, cmds.container("scope", q=True, nodeList=True))
# List([DAGNode("frontShape"), DAGNode("perspShape"), DAGNode("sideShape"), DAGNode("topShape")]) None
```

---

## 7. `Node.wrap` for manual use

When you call `maya.cmds` yourself, `Node.wrap` converts the result the same
way the wrappers do — and never touches the container scope.

```python
cmds.file(new=True, force=True)
cmds.createNode("transform", name="foo")
print(repr(Node.wrap("foo")), Node.wrap(["foo", "persp"]))       # Transform("foo") List([Transform("foo"), Transform("persp")])
print(Node.wrap(None), Node.wrap(5.0), Node.wrap("not_a_node"))  # None 5.0 not_a_node
print(repr(Node.wrap("foo.tx")))                                 # Transform("foo") -- attribute stripped, as in section 3
with container("build"):
    wrapped = Node.wrap(cmds.createNode("transform", name="wrapped"))
    created = Node.create("transform", name="created")
print(cmds.container("build", q=True, nodeList=True))            # ['created'] -- wrap never joins a scope
```

---

## 8. Factories: the create kwargs

`rn.<nodeType>(...)` is `cmds.createNode` followed by attribute injection.
Three kwargs, with their Maya short forms, go to `createNode`; `container`
is the scope opt-out; everything else is an attribute (section 9).

```python
cmds.file(new=True, force=True)
root  = rn.transform(name="root")
child = rn.transform(n="child", p=root)                  # short forms, a Node as parent
print(repr(root), repr(child), cmds.listRelatives("child", parent=True))  # Transform("root") Transform("child") ['root']
print(str(rn.transform(name="root")))                                     # root1 -- a clash at the same DAG level: Maya uniquifies, str(node) is the real name
print(str(rn.transform(name="child")))                                    # |child -- no clash with |root|child, so no rename: str(node) is the shortest unique path
print(rn.transform.__doc__.splitlines()[0])                               # Create a Maya ``transform`` node and apply attribute kwargs.
```

Factories skip selection by default (the rig option `skip_selection`);
`rc.createNode` selects, as Maya does.

```python
print(cmds.ls(sl=True))                                  # []
picked = rn.transform(name="picked", skipSelect=False)   # or ss=False
print(cmds.ls(sl=True))  # ['picked']
rc.createNode("transform", name="viaCmds")
print(cmds.ls(sl=True))  # ['viaCmds']
```

A factory always makes a new node, so Maya's `shared=` flag is refused
before anything is made; `Transform.define("x")` is the verb that finds or
makes a node. `s=` is then the attribute, the scale. `rc.createNode` is
`maya.cmds` and passes `shared=` on.

```python
try:
    rn.transform(name="once", shared=True)
except TypeError as err:
    print(err)                                           # rn.transform(shared=...): create always makes a new node; Transform.define('once') finds or makes it
print(rn.transform(name="big", s=2).sx >> None, cmds.ls("once"))   # 2.0 []
```

---

## 9. Attribute kwargs go through `<<`

Every remaining kwarg is `getattr(node, key) << value`, in order, so the
whole injection grammar is available at creation time.

```python
cmds.file(new=True, force=True)
pma = rn.plusMinusAverage(operation=2, input1D=[10, 3, 1])   # a scalar, then a multi fan-out
print(pma.output1D >> None)                                   # 6.0
src = rn.transform(name="src", translate=[1, 2, 3], ry=45)   # a compound, and a short name
print(cmds.getAttr("src.t"), cmds.getAttr("src.ry"))          # [(1.0, 2.0, 3.0)] 45.0
dst = rn.transform(name="dst", tx=src.tx)                     # a Plug value connects
print(cmds.listConnections("dst.tx", p=True))                 # ['src.translateX']

sub = rn.plusMinusAverage(operation="subtract", input1D=[10, 3])              # an enum takes a field name
print(sub.output1D >> None, cmds.getAttr(f"{sub}.operation", asString=True))  # 7.0 Subtract
try:
    rn.transform(name="bad", rotateOrder="abc")
except TypeError:
    print(cmds.ls("bad"))                                     # [] -- no such field: refused before the node is made
```

A matrix value takes the matrix shorthand: a literal is decomposed and set, a
matrix plug gets a `decomposeMatrix` wired in.

```python
import numpy as np

m        = np.eye(4)
m[3, :3] = [9, 0, 0]
lit      = rn.transform(name="lit", matrix=m.tolist())
print(cmds.getAttr("lit.t"), cmds.listConnections("lit.t"))  # [(9.0, 0.0, 0.0)] None
live = rn.transform(name="live", matrix=src.wm)
print(cmds.listConnections("live.t"))                         # ['decomposeMatrix1']
```

A kwarg names an attribute that must already exist. Specs are added after
creation, with `<<` on the node:

```python
from rig.spec import Float

try:
    rn.network(name="params", weight=Float("weight"))
except AttributeError as err:
    print(err)                                                # Attribute not found: params.weight
params = rn.network(name="params2")
params << Float("weight") << 0.5
print(params.weight >> None)                                  # 0.5
```

The failed call has already created `params` by the time the kwarg fails.

---

## 10. Keyword collisions

Node types named after Python keywords take a trailing underscore. Maya's
`and` / `or` / `not` logic nodes exist from Maya 2024.

```python
gate = rn.and_(name="gate")
print(cmds.nodeType(str(gate)), cmds.nodeType(str(rn.or_(name="either"))), cmds.nodeType(str(rn.not_(name="flip"))))  # and or not
print("and_" in dir(rn), "and" in dir(rn), rn.and_.__name__)                                                          # True False and
```

---

## 11. Keyword-only signature

A factory takes no positional arguments; the node type is the attribute name
you reached it by.

```python
try:
    rn.blinn("shiny")
except TypeError as err:
    print(err)                                    # rig.bridges.nodes.blinn() takes 0 positional arguments but 1 was given
shiny = rn.blinn(name="shiny", color=[1, 0, 0])
print(repr(shiny), cmds.getAttr("shiny.color"))             # Blinn("shiny") [(1.0, 0.0, 0.0)]
print(cmds.listConnections("shiny", type="shadingEngine"))  # None -- the bare shader: Blinn.create(name=...) builds the network
```

---

## 12. Factories and the container scope

A factory joins the active scope like any created node; `container=False`
keeps it out. Nested scopes flatten by default and prefix `name=` with the
scope name — `with container` behaviour, visible here because `name` goes
through it.

```python
cmds.file(new=True, force=True)
with container("net"):
    inside  = rn.transform(name="inside")
    outside = rn.transform(name="outside", container=False)
    with container("sub"):
        nested = rn.transform(name="nested")
print(cmds.container("net", q=True, nodeList=True), repr(nested))   # ['inside', 'sub_nested'] Transform("sub_nested")
```

---

## 13. Plugin node types and `_refresh_node_types`

The type set behind `rn` is `cmds.ls(nodeTypes=True)`, read once at the first
`rn.<name>` lookup and cached. A plugin loaded after that is invisible until
you refresh. Types Maya registers up front are in the set even while their
plugin is unloaded and the factory loads the plugin on demand — in Maya 2025
that covers the `matrixNodes` types but not the `quatNodes` ones.

```python
try:
    rn.floatMath
    print("registered")                            # lookdevKit was already loaded at the first lookup
except AttributeError:
    print("AttributeError")                        # the fresh mayapy case
cmds.loadPlugin("lookdevKit", quiet=True)
try:
    rn.floatMath
    print("registered")
except AttributeError:
    print("AttributeError")                        # still -- the cached set is stale
rn._refresh_node_types()                           # re-query Maya, drop the factory cache
fm = rn.floatMath(operation=2, floatA=3, floatB=4)
print(repr(fm), fm.outFloat >> None)               # DGNode("floatMath1") 12.0
```

`rc.createNode` goes straight to `maya.cmds` and loads nothing. Given a type
Maya does not know, Maya makes an `unknown` node and warns; the factory path
(`rn.<type>`, `Node.create`) loads `matrixNodes` / `quatNodes` for you.

```python
u = rc.createNode("noSuchNodeType")               # Warning: Unrecognized node type 'noSuchNodeType'; preserving node information during this session.
print(repr(u), cmds.nodeType(str(u)))             # DGNode("unknown1") unknown
q = Node.create("quatSlerp")
print(repr(q), cmds.pluginInfo("quatNodes", q=True, loaded=True))   # DGNode("quatSlerp1") True
```

A command a plugin adds to `maya.cmds` needs no refresh: `rc.<name>` looks it
up on first call.

---

## Where to go next

| Read | For |
|---|---|
| [`README.md`](README.md) | concepts, the result and argument tables, the four ways to make a node |
| [`../README.md`](../README.md) | the language these results plug into |
| [`../CHEATSHEET.md`](../CHEATSHEET.md) | every operator and top-level name of the DSL, runnable |
