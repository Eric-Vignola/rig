from __future__ import annotations

from typing import Any
from maya import cmds
from maya.api import OpenMaya
from rig._internal.journal import cmds_edit as _cmds_edit
from rig.nodetypes._base import _cast, _handle_valid, _lookup, _type_label, get_custom_type, _name_of
from rig.nodetypes.dg_node import _PLAIN_CREATES, _ensure_valid, DGNode


def _parent_valid(mobject) -> bool:
    """Check if an MObject is a world object."""
    if mobject.isNull() or mobject.apiType() in (
        OpenMaya.MFn.kWorld,
        OpenMaya.MFn.kInvalid,
        OpenMaya.MFn.kUnknown,
    ):
        return False
    return True


def _parent_path(parent: Any) -> str:
    """The long name of the DAG node a ``parent=`` names: a DAG node object's
    own path, else the reference ``DAGNode(parent)`` (the lookup rule: a
    missing name raises NodeNotFoundError, a name several nodes have
    AmbiguousNodeError, a DG node NodeTypeError; all ValueErrors), read before
    anything is made. Used by every create that takes ``parent=``
    (``DAGNode._create``, ``container.createNode``, so ``rn.<type>``)."""
    if isinstance(parent, DAGNode):
        return parent._long_name()
    return DAGNode(parent)._long_name()


class DAGNode(DGNode):
    """
    Base class for DAG nodes.
    """

    NATIVE_NODE_TYPE = "dagNode"
    FN_SET           = OpenMaya.MFnDagNode

    # ``cmds.createNode``'s flags: DGNode's and the parent
    _CREATE_FLAGS = DGNode._CREATE_FLAGS | {"parent", "p"}

    def __init__(self, node: str | OpenMaya.MObject | OpenMaya.MDagPath) -> None:
        """Initialize an instance from a node name or a MObject.

        A node of this class (or a subclass) shares its internals; any other node
        object is taken by its name. The state is written to ``__dict__``, in this
        order, so no ``__setattr__`` runs; the handle from the MObject just
        resolved (see `DGNode.__init__`).
        """
        d = self.__dict__
        if isinstance(node, type(self)):
            d["_mobject"]   = node._mobject
            d["_mdagpath"]  = node._mdagpath
            d["_fn_set"]    = node._fn_set
            d["_objhandle"] = node._objhandle
        else:
            if isinstance(node, OpenMaya.MObject):
                d["_mobject"]  = node
                d["_mdagpath"] = OpenMaya.MDagPath.getAPathTo(node)
            elif isinstance(node, OpenMaya.MDagPath):
                d["_mdagpath"] = node
                d["_mobject"]  = node.node()
            else:
                sel = OpenMaya.MSelectionList()
                try:
                    sel.add(_name_of(node))
                except Exception:
                    # the lookup rule of Node(x) (see DGNode.__init__)
                    sel.add(_lookup(_name_of(node), _type_label(type(self))))
                d["_mdagpath"] = sel.getDagPath(0)
                d["_mobject"]  = d["_mdagpath"].node()
            d["_fn_set"]    = type(self)._raw_FN_SET(d["_mdagpath"])
            d["_objhandle"] = OpenMaya.MObjectHandle(d["_mobject"])
        type(self)._raw_is_type(self._name(), exact_type=False, failfast=True)
        d["_attr_dict"] = {}  # cache queried attributes

    # --- creation

    @classmethod
    def _create(cls, *, parent: str | DAGNode | None = None, **kwargs) -> str:
        """[Internal] Creates a node of this type.
        This class can only use Maya APIs and must return a node name string.

        `create` hands it only its ``_CREATE_FLAGS`` (``name`` / ``n``,
        ``parent`` / ``p``, ``skipSelect`` / ``ss``), by keyword. A ``parent``
        gets the node from ``cmds.createNode(parent=...)``: in the parent's
        space at identity (as ``Node.create``'s ``createNode`` has always put
        it), named among the parent's children, so a world node of the same
        name does not rename it.
        """
        # resolve the parent to its long name before creating anything, by
        # the reference rule define reads parent= with (DAGNode(x)): a missing
        # or ambiguous parent, or a DG node, raises with nothing made
        if parent:
            kwargs["parent"] = _parent_path(parent)

        node = cmds.createNode(cls.NATIVE_NODE_TYPE, **kwargs)
        sel  = OpenMaya.MSelectionList()
        sel.add(_name_of(node))
        return sel.getDagPath(0).partialPathName()

    # --- queries (methods: see DGNode)

    def get_mdagpath(self) -> OpenMaya.MDagPath:
        """Returns the MDagPath (a stale one re-resolved first)."""
        _ensure_valid(self)
        d = self.__dict__
        if "_taken_mdagpath" in d:
            self._retake_path()
        if not d["_mdagpath"].isValid():
            self._repath()
        return self._mdagpath

    # the node's own naming (DGNode's `get_name` / `get_long_name`, ``str(node)``
    # and the other dunders read it): through the held fn set's path, a stale
    # path re-resolved (`_repath`), the path the node was taken through taken
    # again once valid (`_retake_path`)

    def _name(self) -> str:
        """The shortest unique path."""
        d = self.__dict__
        if "_taken_mdagpath" in d:
            self._retake_path()
        _ensure_valid(self)
        name = d["_last_name"] = d["_fn_set"].partialPathName() or self._repath().partialPathName()
        return name

    def _long_name(self) -> str:
        """The full path."""
        d = self.__dict__
        if "_taken_mdagpath" in d:
            self._retake_path()
        _ensure_valid(self)
        return d["_fn_set"].fullPathName() or self._repath().fullPathName()

    def _repath(self) -> OpenMaya.MFnDagNode:
        """Re-resolves the DAG path of a live node whose path went stale (the
        instance it ran through was removed or its parent deleted) and returns
        the new fn set. The path and fn set are rebound, never edited in place,
        since other node objects may share them. The path the node was taken
        through is kept, and taken again once it is valid again (the removal
        undone)."""
        d = self.__dict__
        d.setdefault("_taken_mdagpath", d["_mdagpath"])
        d["_mdagpath"] = OpenMaya.MDagPath.getAPathTo(d["_mobject"])
        fn             = d["_fn_set"] = type(self)._raw_FN_SET(d["_mdagpath"])
        return fn

    def _retake_path(self) -> None:
        """Rebinds the path the node was taken through, if it is valid again,
        once `_repath` replaced it."""
        d     = self.__dict__
        taken = d["_taken_mdagpath"]
        # the handle first: an MDagPath of a freed node must not be read
        if _handle_valid(d) and taken.isValid():
            del d["_taken_mdagpath"]
            d["_mdagpath"] = taken
            d["_fn_set"]   = type(self)._raw_FN_SET(taken)

    def is_shape(self) -> bool:
        """Returns whether this node is a shape node."""
        return "shape" in cmds.nodeType(self._long_name(), inherited=True)

    @classmethod
    def is_type(
        cls, node_name, exact_type: bool = True, failfast: bool = False
    ) -> bool:
        """Checks if a node is a valid node of this type.

        Args:
            node_name: A node name to check.
            exact_type: If True, check if node is exactly this type.
                Otherwise allow inherited types as well.
            failfast: If True, raise error if this node is invalid.
        """
        # check for exact custom type
        ctype = get_custom_type(node_name)
        if cls.CUSTOM_NODE_TYPE and ctype and ctype == cls.CUSTOM_NODE_TYPE:
            return True

        # check for exact native type
        if (
            not cls.CUSTOM_NODE_TYPE
            and not ctype
            and cmds.nodeType(node_name) == cls.NATIVE_NODE_TYPE
        ):
            return True

        # check for inherited type only if this class is not custom
        if (
            not exact_type
            and not cls.CUSTOM_NODE_TYPE
            and cmds.objectType(node_name, isAType=cls.NATIVE_NODE_TYPE)
        ):
            return True

        if failfast:
            raise ValueError(
                f"{node_name} is not a {cls.CUSTOM_NODE_TYPE or cls.NATIVE_NODE_TYPE}"
            )
        return False

    def get_bounding_box(self, *, world_space: bool = False) -> OpenMaya.MBoundingBox:
        """Returns the bounding box of this dag node.

        By default the box Maya keeps for the node (``MFnDagNode.boundingBox``),
        in its parent's space: a transform's with its own channels applied (for
        a transform, what ``xform -q -bb -os`` gives; a joint's spans its
        radius, where xform gives its position), a shape's in its transform's
        object space. Maya builds a transform's box from channels alone: it
        leaves out the offset parent matrices, the node's own and those below
        it (a group whose children sit at their offsets has its box where
        their channels are).

        With ``world_space=True`` the world box of the visible geometry at or
        below the node (``cmds.exactWorldBoundingBox(ignoreInvisible=True)``):
        every matrix counted, the offsets too, intermediate shapes left out as
        from the default box. It bounds each shape's own box carried into the
        world, not its points: a rotated shape that is no box (a sphere) gets
        a looser box than its points'. A node with none (a joint, an empty
        group) gives its default box in world space (through its parent
        matrix).

        Args:
            world_space: By keyword only. If True, in world space.
        """
        if world_space:
            box = cmds.exactWorldBoundingBox(_name_of(self), ignoreInvisible=True)
            # no geometry: min above max (1e+20, -1e+20)
            if box[0] <= box[3]:
                return OpenMaya.MBoundingBox(OpenMaya.MPoint(box[:3]), OpenMaya.MPoint(box[3:]))
        bbx = type(self)._raw_get_fn_set(self).boundingBox
        if world_space:
            bbx.transformUsing(type(self).get_mdagpath(self).exclusiveMatrix())
        return bbx

    # --- hierarchy methods

    def get_children(self, **kwargs) -> list[DGNode]:
        """Returns the nodes under this one, shapes and transforms alike, as
        cmds.listRelatives() lists them (``shapes=True``: the shapes only).

        Args:
            kwargs: kwargs supported by cmds.listRelatives()

        Returns:
            A list of child objects.
        """
        # force long name
        kwargs["fullPath"] = True
        return [_cast(x) for x in cmds.listRelatives(_name_of(self), **kwargs) or []]

    def get_parent(self, index: int = 0) -> DGNode | None:
        """Returns the parent object at a given index.

        Args:
            index: The parent index. 0 being the immidiate parent.

        Returns:
            The parent object or None if parented to world.
        """
        index  = max(index, 0)
        fn_set = type(self)._raw_get_fn_set(self)
        for _ in range(index + 1):
            mobject = fn_set.parent(0)
            if not _parent_valid(mobject):
                break
            fn_set = OpenMaya.MFnDagNode(mobject)
        return _cast(mobject) if _parent_valid(mobject) else None

    def iter_parents(self, node_type: str | list[str] | None = None) -> DGNode:
        """Iterates over parent nodes matching the given type.

        Args:
            node_type: One or more node type to match.
                If None, all parents will be returned.

        Yields:
            The parent object.
        """
        node_types = [node_type] if isinstance(node_type, str) else node_type

        fn_set = type(self)._raw_get_fn_set(self)
        while fn_set:
            mobject = fn_set.parent(0)
            if not _parent_valid(mobject):
                fn_set = None
                break

            fn_set = OpenMaya.MFnDagNode(mobject)
            name   = fn_set.getPath().partialPathName()
            if not node_types or cmds.nodeType(name) in node_types:
                yield _cast(mobject)

    def get_parents(self, node_type: str | list[str] | None = None) -> list[DGNode]:
        """Returns a list of parents matching the given type.

        Args:
            node_type: One or more node type to match.
                If None, all parents will be returned.

        Returns:
            The parent object list.
        """
        return list(self.iter_parents(node_type=node_type))

    def set_parent(self, parent: DAGNode | str | None = None, **kwargs) -> None:
        """Sets the parent of the current object. A locked node is refused
        (InjectionError, nothing changed).

        Args:
            parent: The new parent object.
                If None, parent to world.
            kwargs: kwargs supported by cmds.parent().
        """
        parent = parent or None
        cur    = self.get_parent()
        if _name_of(cur) != _name_of(parent):
            # a locked node is never reparented (refused before Maya's error)
            self._refuse_if_locked("reparent")
            if type(self).is_shape(self):
                if not parent:
                    raise RuntimeError("Cannot parent shapes to world.")
                for ln, sn in zip(("relative", "shape"), ("r", "s")):
                    if sn in kwargs:
                        kwargs.pop(sn)
                    kwargs[ln] = True

            if parent:
                _cmds_edit.parent(_name_of(self), parent, **kwargs)
            else:
                if "w" in kwargs:
                    kwargs.pop("w")
                kwargs["world"] = True
                _cmds_edit.parent(_name_of(self), **kwargs)

    # --- deformers

    def get_deformers(
        self,
        node_type:  str | list[str] | None = None,
        skip_tweak: bool                   = True,
        first_only: bool                   = False,
    ) -> list[DGNode] | None:
        """Returns the deformers of this shape (of a transform: of its first
        non-intermediate shape), nearest the shape first: the geometry
        filters its history reaches through their output geometry, walking
        up through intermediate shapes and stopping at the other DAG nodes.
        That is the set ``findRelatedDeformer`` gives (a blendShape's
        intermediate target brings its own deformers, as there), read
        through the API: a pure query that leaves no undo step, where
        ``findRelatedDeformer`` (``findDeformers``) is recorded and lists
        them in no set order.

        Args:
            node_type: One or more deformer types to query.
                if None, return all deformers.
            skip_tweak: Skip tweak nodes?
            first_only: If True, return the first node found.
        """
        node_types = [node_type] if isinstance(node_type, str) else node_type
        deformers  = []
        shape      = type(self)._raw_get_mobject(self)
        if shape.hasFn(OpenMaya.MFn.kTransform):
            fn = type(self)._raw_get_fn_set(self)
            shape = next(
                (c for c in (fn.child(i) for i in range(fn.childCount()))
                 if c.hasFn(OpenMaya.MFn.kShape) and not OpenMaya.MFnDagNode(c).isIntermediateObject),
                None,
            )
            if shape is None:
                return None if first_only else deformers
        it = OpenMaya.MItDependencyGraph(
            shape,
            OpenMaya.MFn.kInvalid,
            OpenMaya.MItDependencyGraph.kUpstream,
            OpenMaya.MItDependencyGraph.kDepthFirst,
            OpenMaya.MItDependencyGraph.kNodeLevel,
        )
        while not it.isDone():
            node = it.currentNode()
            if (
                node != shape
                and node.hasFn(OpenMaya.MFn.kDagNode)
                and not OpenMaya.MFnDagNode(node).isIntermediateObject
            ):
                it.prune()
            elif (
                node.hasFn(OpenMaya.MFn.kGeometryFilt)
                # reached through its output geometry, not as a driver (an envelope, say)
                and OpenMaya.MFnAttribute(it.currentPlug().attribute()).name == "outputGeometry"
            ):
                typ = OpenMaya.MFnDependencyNode(node).typeName
                if (not node_types or typ in node_types) and (not skip_tweak or typ != "tweak"):
                    if first_only:
                        return _cast(node)
                    deformers.append(_cast(node))
            it.next()
        return None if first_only else deformers


# DAGNode's ``_create`` makes just the node too: its class's create takes no
# positional argument
_PLAIN_CREATES.add(DAGNode._create.__func__)


# the public names (user decision 2026-10-17: import leaks hidden)
__all__ = [
    "DAGNode",
]
