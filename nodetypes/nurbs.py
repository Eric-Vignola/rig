"""
Nurbs node class for NurbsCurve and NurbsSurface
"""

from __future__ import annotations

import os
from numbers import Integral
from typing import Any

import numpy as np
from maya import cmds
from maya.api import OpenMaya
from numpy.typing import ArrayLike
from rig.nodetypes._base import _name_of
from rig._internal.journal import cmds_edit as _cmds_edit, statement as _statement
from rig._internal.undo import _undo_chunk
from rig.nodetypes import _files
from rig.nodetypes.dg_node import _positional_name
from rig.nodetypes.dag_node import DAGNode
from rig.nodetypes.geometry import Geometry, _data_ids, _data_placement, _shape_create_name, deformed_refusal
from rig.nodetypes.geometry import _discard, _put_under, _shape_name, _shape_path, _shape_target, _target_space
from rig.plugins import _run_undoable


_CURVE_LOAD_DOC ="""Loads a curve from a cgmath file (a NurbsCurveData): one name, two forms.

    ``NurbsCurve.load(curve, *, name=None, container=None, transform=None,
    world_space=False, hierarchy=None, uuids=None, **attrs)``, from the class,
    CREATES a new curve, always (as `create` does; with ``transform=``, a new
    shape under that transform)::

        ctl = NurbsCurve.load("ctl.npz", name="ctl")
        NurbsCurve.load("ctl.npz", transform="hand_jnt", world_space=True)

    ``NurbsCurve('ctlShape').load(curve, *, world_space=False, hierarchy=None)``,
    from a curve, UPDATES that curve's CVs in place, the inverse of
    ``NurbsCurve('ctlShape').save(...)``::

        NurbsCurve("ctlShape").load("ctl.npz")

    Args:
        curve: The file (a str or os.PathLike, ``~`` expanded; a cgmath
            ``.npz`` / ``.json`` / ``.pkl``), or the NurbsCurveData itself.
        name, container, attrs: (creating) as `create` takes them. None:
            Maya's ``curve<N>`` (a NurbsCurveData holds no name); with
            ``transform=``, ``<transform>Shape``, in the transform's
            namespace.
        transform: (creating) By keyword only, as `create` takes it: the
            existing transform (or any node derived from one) the new shape
            goes under, no transform made; read before the file is.
        world_space: By keyword only, a bool (anything else is a TypeError,
            before the file is read). Updating: False (the default): the
            data's CVs become the curve's own, object space (the inverse of
            ``save()``). True: the CVs land where the data sits in the world
            (under the transform its ``parent_uuid`` names, found in
            ``hierarchy=``, else in the scene by its UUID, else at identity;
            the inverse of ``save(world_space=True)``, whose data sits at
            identity). The transform is never moved. Creating (as `create`
            takes it): False, the data's CVs become the new shape's own; True,
            they land where the data sits in the world: under ``transform=``,
            or else frozen there, the new transform at the origin.
        hierarchy: (both forms) By keyword only, as `create` takes it: the
            HierarchyData (a rig, or one frame of a clip, ``clip.frames[i]``)
            holding the transform the data sits under; a ClipData itself is
            a TypeError, before the file is read. None: the scene's node of
            that UUID, else the identity.
        uuids: (creating) By keyword only, a bool or None (anything else is
            a TypeError, before the file is read), as `create` takes it: None
            (the default), as ``with rig.uuids():`` or
            ``rig.set_options(uuids=)`` says, False unless one does; False, the
            new shape keeps the uuid Maya gives it, so a file loads any number
            of times; True, it takes the file's uuid (and goes under the node
            of its ``parent_uuid``), so a file loaded twice is a ValueError on
            the second load, before anything is made (a fresh uuid on the data
            first). An updated curve keeps its own uuid.

    Returns:
        The new NurbsCurve (creating), or this NurbsCurve (updating).

    The file is read, and what it holds checked, before anything is made or
    changed: a missing file is a FileNotFoundError, a file of another class a
    TypeError naming what it holds. Updating needs the same CV layout (the CV count, the
    degree, the form and the knots) and a curve without history, else a
    ValueError naming ``NurbsCurve.load(...)`` for a new curve; a deformed
    curve (a cluster, a wire ... upstream) names the curve under its
    deformers instead, ``NurbsCurve('ctlShapeOrig').load(path)``, whose
    update the deformed curve follows.

    A rational curve's weights travel with its CVs: data that holds
    ``weights`` makes a rational curve, and an update sets them with the CVs
    (data that holds none puts every weight back to 1); undo restores both.

    Each call is ONE undo step named ``rig.NurbsCurve.load`` and leaves the
    selection as it was.
    """

_SURFACE_LOAD_DOC = """Loads a surface from a cgmath file (a NurbsSurfaceData): one name, two forms.

    ``NurbsSurface.load(surface, *, name=None, container=None, transform=None,
    world_space=False, hierarchy=None, uuids=None, **attrs)``, from the class,
    CREATES a new surface, always (as `create` does; with ``transform=``, a new
    shape under that transform)::

        patch = NurbsSurface.load("patch.npz", name="patch")
        NurbsSurface.load("patch.npz", transform="patch_ctl")

    ``NurbsSurface('patchShape').load(surface, *, world_space=False,
    hierarchy=None)``, from a surface, UPDATES that surface's CVs in place, the
    inverse of ``NurbsSurface('patchShape').save(...)``::

        NurbsSurface("patchShape").load("patch.npz")

    Args:
        surface: The file (a str or os.PathLike, ``~`` expanded; a cgmath
            ``.npz`` / ``.json`` / ``.pkl``), or the NurbsSurfaceData itself.
        name, container, attrs: (creating) as `create` takes them. None:
            ``surface<N>`` (a NurbsSurfaceData holds no name); with
            ``transform=``, ``<transform>Shape``, in the transform's
            namespace.
        transform: (creating) By keyword only, as `create` takes it: the
            existing transform (or any node derived from one) the new shape
            goes under, no transform made; read before the file is.
        world_space: By keyword only, a bool (see `NurbsCurve.load`).
            Updating: False (the default): the data's CVs become the
            surface's own, object space (the inverse of ``save()``). True: the
            CVs land where the data sits in the world (see `NurbsCurve.load`).
            The transform is never moved. Creating, as for `NurbsCurve.load`:
            under ``transform=``, or else frozen there, the new transform at
            the origin.
        hierarchy: (both forms) By keyword only, as for `NurbsCurve.load`.
        uuids: (creating) By keyword only, as for `NurbsCurve.load`: as
            ``with rig.uuids():`` or ``rig.set_options(uuids=)`` says (None,
            the default; False unless one does), the new shape keeps Maya's
            own uuid (False), or takes the file's (True).

    Returns:
        The new NurbsSurface (creating), or this NurbsSurface (updating).

    The file is read, and what it holds checked, before anything is made or
    changed (the errors of `NurbsCurve.load`). A new surface gets the data's
    knots (``knots_u`` / ``knots_v``; None in a direction gives evenly spaced
    ones, ``0..spans``), and an updated one keeps its own: data that holds
    knots must hold its, and data that holds none in a direction (Maya's
    default ones) says even knots there, so the surface's must be, or of
    degree 1: uneven knots
    only reparametrize that direction, where in one of degree 2 or more the
    CVs would make another shape. Updating needs the same CV layout (the CV
    counts, the degrees and the forms in U and V, and those knots) and a
    surface without history, else a ValueError naming
    ``NurbsSurface.load(...)`` for a new surface (a deformed one names its
    ``...Orig`` shape's load). The data's ``weights`` travel as
    `NurbsCurve.load`'s do: a new surface is rational when it holds some, and
    an update sets them with the CVs (none: every weight back to 1).

    Each call is ONE undo step named ``rig.NurbsSurface.load`` and leaves the
    selection as it was.
    """


class NurbsCurve(Geometry):
    """
    nurbsCurve node class
    """

    NATIVE_NODE_TYPE = "nurbsCurve"
    FN_SET           = OpenMaya.MFnNurbsCurve
    POINT_COMP_TYPE  = "cv"

    # built from its points (``Node.create("nurbsCurve")`` with none raises, naming them)
    _CREATE_TAKES_INPUTS = "points"

    # the keywords ``_create`` takes; ``create``'s other keywords are the
    # curve's attributes
    _CREATE_FLAGS = frozenset({"name", "degree", "kv", "transform", "world_space", "hierarchy", "uuids"})

    _DEFINE_REFUSED = (
        "a nurbsCurve is built from its points: NurbsCurve.create(points, name='x') "
        "or NurbsCurve.load(path, name='x') makes one; NurbsCurve('x') refers to one"
    )

    # --- creation

    @classmethod
    def _create(
        cls,
        points:      ArrayLike         | NurbsCurveData,
        degree:      int               | None           = None,
        kv:          ArrayLike         | None           = None,
        name:        str               | None           = None,
        transform:   OpenMaya.MDagPath | None           = None,
        world_space: bool                               = False,
        hierarchy:   Any                                = None,
        uuids:       bool                               = False,
        **kwargs,
    ) -> str:
        """[Internal] Builds the curve of `points` (control points with their
        `degree` and `kv`, or a NurbsCurveData), its CVs taken in `world_space` or
        not (placed through `hierarchy` when given), the shape given the data's
        uuid when `uuids`, and returns the transform's name; with `transform`
        (the DAG path of the transform `create` checked), the shape alone under
        it, and returns the shape's full path. `NurbsCurve.create` wraps it in
        its undo chunk; see there."""
        return _create_curve(points, degree, kv, name, transform, world_space, hierarchy, uuids)

    @classmethod
    def create(
        cls,
        points:      ArrayLike | NurbsCurveData,
        degree:      int       | None           = None,
        kv:          ArrayLike | None           = None,
        *,
        name:        str       | None           = None,
        container:   bool      | None           = None,
        transform:   str       | DAGNode | None = None,
        world_space: bool                       = False,
        hierarchy:   Any                        = None,
        uuids:       bool      | None           = None,
        **kwargs,
    ) -> "NurbsCurve":
        """Creates a curve object from its control points, or from a
        NurbsCurveData object.

        Args:
            points: The control points (CVs), as ``(N, 3)`` numbers (a list, an
                array), in the curve's object space; or as ``(N, 4)`` ones
                (MPoints, the ``MPointArray`` `get_points` returns), each CV's
                weight in its ``w``: a weight other than 1 makes the curve
                rational. Or a NurbsCurveData: the curve is built from its
                ``points``, ``degree`` and ``kv``, is periodic when the data
                is (its first ``degree`` points are then repeated at the end,
                as Maya stores a periodic curve) and rational when it holds
                ``weights`` other than 1 (a CV's weight in its ``w``, its
                position as it is); the new transform
                goes where the data sits (the world matrix of the transform its
                ``parent_uuid`` names, `serialize`'s, found in ``hierarchy=``
                or in the scene; the identity for world-space data), as
                `Mesh.create` places a MeshData. The data's ``uniform`` and
                ``registered`` settings have no Maya equivalent and are not
                used.
            degree: The degree of a curve given as points. None: 3.
            kv: The knots of a curve given as points, in Maya's layout:
                ``N + degree - 1`` values that never decrease, none repeated
                more than ``degree`` times. None: Maya's default, the knots
                ``cmds.curve(point=..., degree=...)`` gives (one apart, the
                end ones repeated ``degree`` times: ``0 0 0 1 2 3 3 3`` for six
                points of degree 3).
            name: The name of the curve to create, a keyword (a trailing
                ``Shape<digits>`` is dropped: ``"cShape2"`` names the transform
                ``c2`` and the shape ``cShape2``). None: ``curve<N>`` (a
                NurbsCurveData holds no name). With ``transform=`` it names the
                shape, as given; None: ``<transform>Shape`` in the transform's
                namespace.
            container: Inside ``with container()``, whether the transform and
                the shape are registered with the scope (None: yes), as for
                every typed create (see `DGNode.create`).
            transform: By keyword only: an existing transform (or any node
                derived from one), by name or node, that the new shape goes
                under; no transform is made (as `Mesh.create` takes it). None,
                the default: a new transform; with `uuids` and no
                ``hierarchy=``, the scene node holding a NurbsCurveData's
                ``parent_uuid`` when there is one, as `Mesh.create` finds it.
            world_space: By keyword only, a bool (anything else is a
                TypeError). False (the default): the CVs become the shape's
                own, as they are: a new transform goes where a NurbsCurveData
                sits, and ``transform=`` does not use it. True: they land
                where the data puts them in the world (where it sits; points
                are world positions as they are): taken into the space of
                ``transform=``, or without it frozen there, the placement in
                the CVs and the new transform at the origin with identity
                channels.
            hierarchy: By keyword only, as `Mesh.create` takes it: the
                HierarchyData holding the transform the data's
                ``parent_uuid`` names, where the data sits (of a clip, the
                pose of one frame: ``clip.frames[i]``, or ``clip.at(n)`` by
                frame number; a ClipData itself is a TypeError before
                anything is made). None, the default: the scene's node of
                that UUID, else the identity.
            uuids: By keyword only, a bool or None, as `Mesh.create` takes
                it: None (the default), as ``with rig.uuids():`` or
                ``rig.set_options(uuids=)`` says, False unless one does; False,
                the new shape keeps the uuid Maya gives it; True, it takes a
                NurbsCurveData's ``uuid`` (points hold none: the shape keeps
                Maya's), and a uuid a scene node already holds is a ValueError
                before anything is made (a fresh uuid on the data first).
            kwargs: attributes of the curve, checked by type before anything
                is made and set once it exists (see `DGNode.create`).

        A NurbsCurveData carries its own degree and knots: ``degree`` or ``kv``
        given with one is a TypeError.

        The whole call is ONE undo step named ``rig.NurbsCurve.create``, as
        `Mesh.create` is: one ``cmds.undo()`` removes the transform and the
        shape (and, in a scope, the registration), and ``cmds.redo()`` brings
        back the same node (its UUID, and any NurbsCurve object held on it,
        stay valid). The curve rides a recorded ``createNode`` transform: the
        shape is made under it through the API, so the points are stored as
        given, in Maya's internal unit (what `get_points` reads), whatever the
        scene's linear unit is (``cmds.curve`` reads its points in that unit).
        It never changes the selection and leaves no construction history.
        With ``transform=`` only the shape is made, and returned, under the
        target, its form and knots kept, by `Mesh.create`'s rules (the same
        ride, step and checks; an instanced or a singular target with
        ``world_space=True`` a ValueError).

        Input that is no curve (points that are not ``(N, 3)`` finite numbers,
        fewer than ``degree + 1`` of them, a degree under 1, knots of the wrong
        count or order, a weight that is not finite and above zero) raises
        TypeError or ValueError before anything is made; an error after the
        transform is made deletes what the call made (the transform, or the
        shape under the target) before it propagates.
        """
        named = _positional_name(
            cls, (points,), needs="points, ", built_from="points or NurbsCurveData", noun="curve", loads=True
        )
        if named is not None:
            raise named
        world_space = _files.space_flag("NurbsCurve.create()", world_space, _files.CREATING_SPACE)
        uuids       = _files.uuid_flag("NurbsCurve.create()", uuids)
        _files.one_pose("NurbsCurve.create()", hierarchy)
        if uuids and transform is None and hierarchy is None:
            # with the data's uuids, the shape goes under the node of its parent_uuid
            transform = _files.node_of_uuid(getattr(points, "parent_uuid", None))
        if transform is not None:
            transform = _shape_target("NurbsCurve.create()", transform, world_space)
        with _undo_chunk("rig.NurbsCurve.create"):
            return super().create(
                points, degree=degree, kv=kv, name=name, container=container, transform=transform,
                world_space=world_space, hierarchy=hierarchy, uuids=uuids, **kwargs
            )

    # --- curve geometry data methods

    def get_cv_count(self) -> int:
        """Returns the number of CVs."""
        return type(self)._raw_get_fn_set(self).numCVs

    def get_weight_point_count(self) -> int:
        """Returns the number of points a deformer weights: the distinct CVs. A
        periodic curve's repeated CVs count once, as in ``cv[*]`` and a
        skinCluster's weight list, so this is not ``len(get_points())`` there (a
        circle has 11 CVs and 8 weight points)."""
        cv_count = type(self)._raw_get_fn_set(self).numCVs
        if type(self)._raw_get_fn_set(self).form == OpenMaya.MFnNurbsCurve.kPeriodic:
            cv_count -= type(self)._raw_get_fn_set(self).degree
        return cv_count

    def get_points(self, *, world_space: bool = False) -> OpenMaya.MPointArray:
        """Get the cv points of the nurbsCurve.

        Args:
            world_space: By keyword only. False (the default): object space;
                True: world space.

        Returns:
            A MPointArray of the cvs: each one's position, and in its ``w``
            its weight (1 on a curve that is not rational). A weighted CV's
            world position is its own through the curve's world matrix, as
            ``cmds.pointPosition(world=True)`` reads it (Maya's
            ``cvPositions(kWorld)`` adds the translation times ``w - 1``).
        """
        return _cv_positions(self, world_space)

    # --- serialization

    def serialize(
        self, *, world_space: bool = False, uvs: bool = True, normals: bool = True, colors: bool = True
    ) -> NurbsCurveData:
        """Serialize this nurbsCurve to NurbsCurveData, the inverse of `create`.

        The data is periodic when the curve is (Maya's ``kPeriodic`` form; a
        ``kClosed`` curve, whose ends only meet, is open), and holds the
        curve's own points: a periodic curve's last ``degree`` CVs repeat its
        first ones, and NurbsCurveData wraps them back itself. Knots other than
        Maya's default ones go in its ``knots``, as they are (to rounding):
        the same curve over the same parameter range; Maya's default ones
        leave it None. A rational curve's weights (each CV's ``w``) go in its
        ``weights``, one per point, beside the points as they are (not times
        their weight); a curve whose weights are all 1 leaves it None.

        As a MeshData does, the data is a cgmath shape: it holds the shape's
        ``uuid`` and, in object space, the ``parent_uuid`` of the transform the
        points are relative to (`create` places its new transform where that
        one is); in world space none, and it sits at identity. It holds no
        name and no matrix.

        Args:
            world_space: By keyword only. False (the default): object-space
                points, under the transform's UUID; True: world-space points.
            uvs, normals, colors: Unused; kept for signature parity with
                `Mesh.serialize` (a curve has none of the three).

        Returns:
            NurbsCurveData object.

        Raises:
            ValueError: a weight that is not finite and above zero (the API
                makes such curves, and cgmath evaluates none), naming its CV.
        """
        # the pin first: a cgmath before it has no NurbsCurveData to import
        _files.require_pinned_cgmath(f"{type(self).__name__}.serialize")
        from cgmath.geometry import NurbsCurveData

        fn       = type(self)._raw_get_fn_set(self)
        degree   = fn.degree
        periodic = fn.form == OpenMaya.MFnNurbsCurve.kPeriodic
        held     = np.array(self.get_points(world_space=world_space))
        if periodic:
            held = held[: len(held) - degree]
        points  = held[:, :3]

        custom  = _placement(self, world_space)
        knots   = np.array(fn.knots())
        uniform = _default_knots(len(points), degree, periodic)
        if not np.array_equal(knots, uniform):
            custom["knots"] = knots
        weights = _held_weights(self, held[:, 3])
        if weights is not None:
            custom["weights"] = weights
        return NurbsCurveData(points=points, degree=degree, periodic=periodic, **custom)

    # --- files

    def save(self, path: str | os.PathLike, *, world_space: bool = False) -> str:
        """Saves this curve to a cgmath file: its NurbsCurveData (`serialize`), the
        inverse of `load`.

        Args:
            path: A str or os.PathLike (``~`` expanded). The extension sets the
                format: ``.npz`` (recommended), ``.json`` or ``.pkl`` (never
                load a ``.pkl`` you did not write).
            world_space: By keyword only. False (the default): object-space
                CVs, with the UUID of the transform they sit under (a load in
                another scene, which has no such transform, sits at identity:
                save in world space to carry where the curve is); True:
                world-space CVs. The update in place,
                ``NurbsCurve('x').load(path)``, takes the same one.

        Returns:
            `path`, as written (``~`` expanded).

        A read of the scene: no undo step, the selection unchanged. The path is
        checked before anything is serialized (an extension cgmath does not
        save: ValueError; a missing folder: FileNotFoundError).
        """
        path = _files.check_save_path(path, "NurbsCurve.save")
        self.serialize(world_space=world_space).save(path)
        return path

    @_statement
    def _load_new(
        cls, curve, *, name=None, container=None, transform=None, world_space=False, hierarchy=None, uuids=None,
        **kwargs
    ):
        # the pin first: a cgmath before it has no NurbsCurveData to import
        _files.require_pinned_cgmath("NurbsCurve.load")
        from cgmath.geometry import NurbsCurveData

        world_space = _files.space_flag("NurbsCurve.load", world_space, _files.CREATING_SPACE)
        uuids       = _files.uuid_flag("NurbsCurve.load", uuids)
        _files.one_pose("NurbsCurve.load", hierarchy)
        if transform is not None:
            transform = _shape_target("NurbsCurve.load", transform, world_space)  # before the file is read
        data = _files.read(curve, (NurbsCurveData,), "NurbsCurve.load", "the curve")
        with _undo_chunk("rig.NurbsCurve.load"):
            return cls.create(
                data, name=name, container=container, transform=transform, world_space=world_space,
                hierarchy=hierarchy, uuids=uuids, **kwargs
            )

    @_statement
    def _load_into(self, curve, *, world_space=False, hierarchy=None, **kwargs):
        method = f"NurbsCurve({_name_of(self)!r}).load"
        # the pin first: a cgmath before it has no NurbsCurveData to import
        _files.require_pinned_cgmath(method)
        from cgmath.geometry import NurbsCurveData

        _updates_only(method, kwargs, "NurbsCurve.load(path, ...) makes a new curve")
        _files.one_pose(method, hierarchy)
        world_space = _files.space_flag(method, world_space)
        data        = _files.read(curve, (NurbsCurveData,), method, "the curve")
        points, weights = _curve_update(self, method, curve, data, world_space, hierarchy)
        with _undo_chunk("rig.NurbsCurve.load"):
            _SetCVsCommand(self, points, world_space, weights)
        return self

    load = _files.creates_or_updates(_load_new, _load_into, _CURVE_LOAD_DOC)
    del _load_new, _load_into


class NurbsSurface(Geometry):
    """
    nurbsSurface node class
    """

    NATIVE_NODE_TYPE = "nurbsSurface"
    FN_SET           = OpenMaya.MFnNurbsSurface
    POINT_COMP_TYPE  = "cv"

    # built from its data (``Node.create("nurbsSurface")`` with none raises, naming it)
    _CREATE_TAKES_INPUTS = "data"

    # the keywords ``_create`` takes; ``create``'s other keywords are the
    # surface's attributes
    _CREATE_FLAGS = frozenset({"name", "transform", "world_space", "hierarchy", "uuids"})

    _DEFINE_REFUSED = (
        "a nurbsSurface is built from its data: NurbsSurface.create(data, name='x') or "
        "NurbsSurface.load(path, name='x') makes one (rc.nurbsPlane(name='x') a primitive); "
        "NurbsSurface('x') refers to one"
    )

    # --- creation

    @classmethod
    def _create(
        cls,
        data:        NurbsSurfaceData,
        name:        str               | None = None,
        transform:   OpenMaya.MDagPath | None = None,
        world_space: bool                     = False,
        hierarchy:   Any                      = None,
        uuids:       bool                     = False,
        **kwargs,
    ) -> str:
        """[Internal] Builds the surface of `data` (a NurbsSurfaceData), its CVs
        taken in `world_space` or not (placed through `hierarchy` when given),
        the shape given the data's uuid when `uuids`, and returns the
        transform's name; with `transform` (the DAG path of the transform
        `create` checked), the shape alone under it, and returns the shape's
        full path. `NurbsSurface.create` wraps it in its undo chunk; see there."""
        return _create_surface(data, name, transform, world_space, hierarchy, uuids)

    @classmethod
    def create(
        cls,
        data:        NurbsSurfaceData,
        *,
        name:        str              | None           = None,
        container:   bool             | None           = None,
        transform:   str              | DAGNode | None = None,
        world_space: bool                              = False,
        hierarchy:   Any                               = None,
        uuids:       bool             | None           = None,
        **kwargs,
    ) -> "NurbsSurface":
        """Creates a surface object from a NurbsSurfaceData.

        Args:
            data: A NurbsSurfaceData: the surface is built from its control
                points (``cv``: a periodic direction's first ``degree`` rows or
                columns repeated at its end, as Maya stores it), its degrees,
                its forms (periodic or open) and its knots (``kv_u`` /
                ``kv_v``: its ``knots_u`` / ``knots_v``, else evenly spaced
                ones, the parameter range ``0..spans`` in each direction); it
                is rational when the data holds ``weights`` other than 1 (a
                CV's weight in its ``w``, its position as it is). The
                new transform goes where the data sits, as for
                `NurbsCurve.create`. Its ``uniform`` and ``registered``
                settings have no Maya equivalent and are not used.
            name: The name of the surface to create, a keyword (a trailing
                ``Shape<digits>`` is dropped: ``"sShape2"`` names the transform
                ``s2`` and the shape ``sShape2``). None: ``surface<N>`` (a
                NurbsSurfaceData holds no name). With ``transform=`` it names
                the shape, as given; None: ``<transform>Shape`` in the
                transform's namespace.
            container: Inside ``with container()``, whether the transform and
                the shape are registered with the scope (None: yes), as for
                every typed create (see `DGNode.create`).
            transform: By keyword only: an existing transform (or any node
                derived from one), by name or node, that the new shape goes
                under; no transform is made (as `Mesh.create` takes it). None,
                the default: a new transform; with `uuids` and no
                ``hierarchy=``, the scene node holding the data's
                ``parent_uuid`` when there is one, as `Mesh.create` finds it.
            world_space: By keyword only, a bool, as for
                `NurbsCurve.create`: False (the default), the CVs become the
                shape's own; True, they land where the data puts them in the
                world, taken into the space of ``transform=``, or without it
                frozen there, the new transform at the origin.
            hierarchy: By keyword only, as for `NurbsCurve.create`: the
                HierarchyData (a rig, or one frame of a clip,
                ``clip.frames[i]``) holding the transform the data sits
                under; a ClipData itself is a TypeError. None: the scene's
                node of that UUID, else the identity.
            uuids: By keyword only, a bool or None, as `Mesh.create` takes
                it: None (the default), as ``with rig.uuids():`` or
                ``rig.set_options(uuids=)`` says, False unless one does; False,
                the new shape keeps the uuid Maya gives it; True, it takes the
                data's ``uuid``, and a uuid a scene node already holds is a
                ValueError before anything is made (a fresh uuid on the data
                first).
            kwargs: attributes of the surface, checked by type before anything
                is made and set once it exists (see `DGNode.create`).

        The whole call is ONE undo step named ``rig.NurbsSurface.create``, as
        `NurbsCurve.create` is: the surface rides a recorded ``createNode``
        transform (the shape made under it through the API, the CVs stored as
        given, in Maya's internal unit), joins ``initialShadingGroup``, never
        changes the selection and leaves no construction history. With
        ``transform=`` only the shape is made, and returned, under the target,
        its knots kept, by `Mesh.create`'s rules. Under a mirrored target (a
        negative scale), or frozen from a mirrored matrix, ``world_space=True``
        puts the CVs where they were, but the surface's normals face the other
        way (inside out against the source), as
        ``NurbsSurface('x').load(path, world_space=True)`` does into a mirrored
        transform. Data that is no surface (not a NurbsSurfaceData, points that
        are not ``(Nu, Nv, 3)`` finite numbers, too few for a degree, a degree
        under 1, weights that are not one finite number above zero per point)
        raises TypeError or ValueError before anything is made; an error after
        the transform is made deletes what the call made (the transform, or
        the shape under the target) before it propagates.
        """
        named = _positional_name(
            cls, (data,), needs="data, ", built_from="NurbsSurfaceData", noun="surface", loads=True
        )
        if named is not None:
            raise named
        world_space = _files.space_flag("NurbsSurface.create()", world_space, _files.CREATING_SPACE)
        uuids       = _files.uuid_flag("NurbsSurface.create()", uuids)
        _files.one_pose("NurbsSurface.create()", hierarchy)
        if uuids and transform is None and hierarchy is None:
            # with the data's uuids, the shape goes under the node of its parent_uuid
            transform = _files.node_of_uuid(getattr(data, "parent_uuid", None))
        if transform is not None:
            transform = _shape_target("NurbsSurface.create()", transform, world_space)
        with _undo_chunk("rig.NurbsSurface.create"):
            return super().create(
                data, name=name, container=container, transform=transform, world_space=world_space,
                hierarchy=hierarchy, uuids=uuids, **kwargs
            )

    def get_cv_count(self) -> int:
        """Returns the number of cvs."""
        return type(self)._raw_get_fn_set(self).numCVsInU * type(self)._raw_get_fn_set(self).numCVsInV

    def get_weight_point_count(self) -> int:
        """Returns the number of points a deformer weights: the distinct CVs. A
        periodic surface's repeated CVs count once, as in ``cv[*]`` and a
        skinCluster's weight list, so this is not ``len(get_points())`` there (a
        torus has 77 CVs and 32 weight points)."""
        cv_count_u = type(self)._raw_get_fn_set(self).numCVsInU
        if type(self)._raw_get_fn_set(self).formInU == OpenMaya.MFnNurbsSurface.kPeriodic:
            cv_count_u -= type(self)._raw_get_fn_set(self).degreeInU
        cv_count_v = type(self)._raw_get_fn_set(self).numCVsInV
        if type(self)._raw_get_fn_set(self).formInV == OpenMaya.MFnNurbsSurface.kPeriodic:
            cv_count_v -= type(self)._raw_get_fn_set(self).degreeInV
        return cv_count_u * cv_count_v

    def get_points(self, *, world_space: bool = False) -> OpenMaya.MPointArray:
        """Get the cv points of the nurbsSurface.

        Args:
            world_space: By keyword only. False (the default): object space;
                True: world space.

        Returns:
            A MPointArray of the cvs, V varying fastest: each one's position,
            and in its ``w`` its weight (1 on a surface that is not rational).
            A weighted CV's world position is its own through the surface's
            world matrix, as `NurbsCurve.get_points` returns a curve's.
        """
        return _cv_positions(self, world_space)

    # --- serialization

    def serialize(
        self, *, world_space: bool = False, uvs: bool = True, normals: bool = True, colors: bool = True
    ) -> NurbsSurfaceData:
        """Serialize this nurbsSurface to NurbsSurfaceData, the inverse of `create`.

        A direction is periodic when the surface is in it (Maya's ``kPeriodic``
        form); a ``kClosed`` direction, whose ends only meet, is open and keeps
        every CV. Knots other than Maya's default ones go in its ``knots_u`` /
        ``knots_v``, as they are: the same surface over the same parameter
        ranges; Maya's default ones leave a direction None. A rational
        surface's weights go in its ``weights``, ``(Nu, Nv)`` as the points
        are, and a surface whose weights are all 1 leaves it None, as
        `NurbsCurve.serialize` writes a curve's (a weight that is not finite
        and above zero is its ValueError, naming the CV). The ``uuid`` and
        the ``parent_uuid`` are written as `NurbsCurve.serialize` writes them:
        no name, no matrix.

        Args:
            world_space: By keyword only. False (the default): object-space
                points, under the transform's UUID; True: world-space points.
            uvs, normals, colors: Unused; kept for signature parity with
                `Mesh.serialize` and `NurbsCurve.serialize`. NurbsSurfaceData
                stores none of the three.

        Returns:
            A NurbsSurfaceData object.
        """
        # the pin first: a cgmath before it has no NurbsSurfaceData to import
        _files.require_pinned_cgmath(f"{type(self).__name__}.serialize")
        from cgmath.geometry import NurbsSurfaceData

        held = np.array(self.get_points(world_space=world_space))

        fn         = type(self)._raw_get_fn_set(self)
        num_cvs_u  = fn.numCVsInU
        num_cvs_v  = fn.numCVsInV
        degree_u   = fn.degreeInU
        degree_v   = fn.degreeInV
        periodic_u = fn.formInU == OpenMaya.MFnNurbsSurface.kPeriodic
        periodic_v = fn.formInV == OpenMaya.MFnNurbsSurface.kPeriodic

        # each direction's knots as the curve's (Maya's layout, kept when not its default ones)
        custom = _placement(self, world_space)
        for axis, knots, count, degree, periodic in (
            ("u", fn.knotsInU(), num_cvs_u, degree_u, periodic_u),
            ("v", fn.knotsInV(), num_cvs_v, degree_v, periodic_v),
        ):
            knots = np.array(knots)
            count = count - degree if periodic else count
            if not np.array_equal(knots, _default_knots(count, degree, periodic)):
                custom[f"knots_{axis}"] = knots

        # Maya's cvPositions() returns a flat MPointArray of length
        # numCVsInU * numCVsInV ordered with V varying fastest -- i.e.
        # flat[u * numCVsInV + v] == CV at grid position (u, v). A C-order
        # reshape into (numCVsInU, numCVsInV, 3) gives the expected
        # `grid[u, v]` layout. The MPointArray's fourth column is each CV's
        # weight (1 on a surface that is not rational), in the same layout.
        grid    = held[:, :3].reshape(num_cvs_u, num_cvs_v, 3)
        weights = held[:, 3].reshape(num_cvs_u, num_cvs_v)

        # For periodic directions Maya exposes wrapped CVs (the first
        # `degree` rows/cols repeated at the end). NurbsSurfaceData expects
        # only the unique CVs and re-applies the wrap internally via its
        # geometry index, so trim them here for periodic axes.
        if periodic_u:
            grid    = grid[: num_cvs_u - degree_u, :, :]
            weights = weights[: num_cvs_u - degree_u, :]
        if periodic_v:
            grid    = grid[:, : num_cvs_v - degree_v, :]
            weights = weights[:, : num_cvs_v - degree_v]
        weights = _held_weights(self, weights)
        if weights is not None:
            custom["weights"] = weights

        return NurbsSurfaceData(
            points     = grid,
            degree_u   = degree_u,
            degree_v   = degree_v,
            periodic_u = periodic_u,
            periodic_v = periodic_v,
            **custom,
        )

    # --- files

    def save(self, path: str | os.PathLike, *, world_space: bool = False) -> str:
        """Saves this surface to a cgmath file: its NurbsSurfaceData
        (`serialize`), the inverse of `load`.

        Args:
            path: A str or os.PathLike (``~`` expanded). The extension sets the
                format: ``.npz`` (recommended), ``.json`` or ``.pkl`` (never
                load a ``.pkl`` you did not write).
            world_space: By keyword only. False (the default): object-space
                CVs, with the UUID of the transform they sit under and the
                surface's knots (a load in another scene, which has no such
                transform, sits at identity: save in world space to carry
                where the surface is); True: world-space CVs. The update in
                place, ``NurbsSurface('x').load(path)``, takes the same one.

        Returns:
            `path`, as written (``~`` expanded).

        A read of the scene: no undo step, the selection unchanged. The path is
        checked before anything is serialized (an extension cgmath does not
        save: ValueError; a missing folder: FileNotFoundError).
        """
        path = _files.check_save_path(path, "NurbsSurface.save")
        self.serialize(world_space=world_space).save(path)
        return path

    @_statement
    def _load_new(
        cls, surface, *, name=None, container=None, transform=None, world_space=False, hierarchy=None, uuids=None,
        **kwargs
    ):
        # the pin first: a cgmath before it has no NurbsSurfaceData to import
        _files.require_pinned_cgmath("NurbsSurface.load")
        from cgmath.geometry import NurbsSurfaceData

        world_space = _files.space_flag("NurbsSurface.load", world_space, _files.CREATING_SPACE)
        uuids       = _files.uuid_flag("NurbsSurface.load", uuids)
        _files.one_pose("NurbsSurface.load", hierarchy)
        if transform is not None:
            transform = _shape_target("NurbsSurface.load", transform, world_space)  # before the file is read
        data = _files.read(surface, (NurbsSurfaceData,), "NurbsSurface.load", "the surface")
        with _undo_chunk("rig.NurbsSurface.load"):
            return cls.create(
                data, name=name, container=container, transform=transform, world_space=world_space,
                hierarchy=hierarchy, uuids=uuids, **kwargs
            )

    @_statement
    def _load_into(self, surface, *, world_space=False, hierarchy=None, **kwargs):
        method = f"NurbsSurface({_name_of(self)!r}).load"
        # the pin first: a cgmath before it has no NurbsSurfaceData to import
        _files.require_pinned_cgmath(method)
        from cgmath.geometry import NurbsSurfaceData

        _updates_only(method, kwargs, "NurbsSurface.load(path, ...) makes a new surface")
        _files.one_pose(method, hierarchy)
        world_space = _files.space_flag(method, world_space)
        data        = _files.read(surface, (NurbsSurfaceData,), method, "the surface")
        points, weights = _surface_update(self, method, surface, data, world_space, hierarchy)
        with _undo_chunk("rig.NurbsSurface.load"):
            _SetCVsCommand(self, points, world_space, weights)
        return self

    load = _files.creates_or_updates(_load_new, _load_into, _SURFACE_LOAD_DOC)
    del _load_new, _load_into


def _updates_only(method: str, kwargs: dict, door: str) -> None:
    """A node's ``load`` updates it: a keyword of the class's creating ``load``
    (``name=``, ``container=``, an attribute) is a TypeError naming `door`."""
    if kwargs:
        raise TypeError(
            f"{method} updates it in place: it takes the file and world_space= "
            f"(got {', '.join(f'{k}=' for k in kwargs)}); {_name_of(door)}"
        )


def _no_history(node, method: str, door: str) -> None:
    """Raises ValueError when the shape `node` has history (its ``create`` input
    connected), which would compute over the CVs an update sets."""
    fn = type(node)._raw_get_fn_set(node)
    if fn.findPlug("create", False).isDestination:
        kind = OpenMaya.MFn.kNurbsCurve if isinstance(node, NurbsCurve) else OpenMaya.MFn.kNurbsSurface
        raise ValueError(
            deformed_refusal(
                method, _name_of(node), fn.object(), kind, type(node).__name__,
                "its create input is connected", "CVs", door,
            )
        )


def _label(src) -> str:
    """How a load's error names its input: the path, or the data object's class."""
    return repr(os.fspath(src)) if _files.is_path(src) else f"the {type(src).__name__}"


def _cv_positions(shape, world_space: bool) -> OpenMaya.MPointArray:
    """`get_points`' read of a curve or a surface: each CV's position, its weight
    in its ``w`` (1 on a shape that is not rational). In world space Maya's
    ``cvPositions(kWorld)`` moves a weighted CV by the translation times its
    weight: a shape that holds a weight other than 1 is read in object space
    and taken through its world matrix here; any other is Maya's read, as it
    is."""
    fn = type(shape)._raw_get_fn_set(shape)
    if not world_space:
        return fn.cvPositions(OpenMaya.MSpace.kObject)
    points = fn.cvPositions(OpenMaya.MSpace.kWorld)
    if not len(points) or np.all(np.array(points)[:, 3] == 1.0):
        return points
    own        = np.array(fn.cvPositions(OpenMaya.MSpace.kObject))
    matrix     = np.array(type(shape).get_mdagpath(shape).inclusiveMatrix()).reshape(4, 4)
    own[:, :3] = own[:, :3] @ matrix[:3, :3] + matrix[3, :3]
    return OpenMaya.MPointArray(own.tolist())


def _held_weights(shape, weights: np.ndarray) -> np.ndarray | None:
    """The ``weights`` `serialize` writes for `shape`: its CVs' weights (`weights`:
    ``(N,)`` of a curve, ``(Nu, Nv)`` of a surface, a periodic direction's
    repeats trimmed), or None when every one is 1, the field's default (a
    shape that is not rational). A weight cgmath evaluates no shape with (zero,
    negative, nan or inf: the API makes such shapes) is a ValueError naming its
    CV."""
    if np.all(weights == 1.0):
        return None
    bad = np.argwhere(~(np.isfinite(weights) & (weights > 0.0)))
    if len(bad):
        index = tuple(int(i) for i in bad[0])
        kind  = "curve" if weights.ndim == 1 else "surface"
        raise ValueError(
            f"{type(shape).__name__}({_name_of(shape)!r}).serialize(): cv{''.join(f'[{i}]' for i in index)} "
            f"holds the weight {float(weights[index])!r}, and a rational {kind}'s weights are finite and "
            f"above zero"
        )
    return np.ascontiguousarray(weights, dtype=np.float64)


def _data_weights(what: str, data, dims: int) -> np.ndarray | None:
    """The ``weights`` of `data` (a NurbsCurveData: `dims` 1; a NurbsSurfaceData:
    2), checked before anything is made or changed: one finite number above
    zero per control point, as a float array of the points' shape. None when
    the data holds none, or when every one is 1 (the shape is not rational).
    `what` names them in the TypeError or the ValueError."""
    weights = getattr(data, "weights", None)
    if weights is None:
        return None
    try:
        weights = np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{what} must be numbers, got {type(weights).__name__}") from None
    shape = np.shape(data.points)[:dims]
    if weights.shape != shape:
        raise ValueError(
            f"{what} must hold one value per control point, shape {shape}, got shape {weights.shape}"
        )
    if not (np.isfinite(weights).all() and (weights > 0.0).all()):
        raise ValueError(f"{what} must be finite and above zero")
    return None if np.all(weights == 1.0) else weights


def _weighted_cvs(cvs: np.ndarray, weights: np.ndarray | None) -> OpenMaya.MPointArray:
    """The CVs as ``MFnNurbsCurve.create`` / ``MFnNurbsSurface.create`` take them:
    the ``(N, 3)`` positions, each with its weight in its ``w`` when `weights`
    are given (a rational shape: Maya holds a CV's position as it is, not times
    its weight)."""
    if weights is not None:
        cvs = np.column_stack([cvs, weights])
    return OpenMaya.MPointArray(cvs.tolist())


def _cv_points(cvs: np.ndarray, method: str, placed: np.ndarray | None = None) -> OpenMaya.MPointArray:
    """The CVs `cvs` checked (3D, finite) as an MPointArray; with `placed`, where
    the data puts them in the world (`_data_placement`'s ``(4, 4)``, row vectors
    as Maya's), taken through it."""
    cvs = np.asarray(cvs, dtype=np.float64).reshape(-1, np.asarray(cvs).shape[-1])
    if cvs.shape[1] != 3:
        raise ValueError(f"{method}: the CVs are {cvs.shape[1]}D, not 3D")
    if placed is not None:
        matrix = np.asarray(placed, dtype=np.float64).reshape(4, 4)
        cvs    = cvs @ matrix[:3, :3] + matrix[3, :3]
    if not np.isfinite(cvs).all():
        raise ValueError(f"{method}: the CVs must be finite (got nan or inf)")
    return OpenMaya.MPointArray(cvs.tolist())


def _curve_update(
    curve: NurbsCurve, method: str, src, data, world_space: bool, hierarchy: Any = None
) -> tuple[OpenMaya.MPointArray, np.ndarray | None]:
    """`NurbsCurve('x').load`'s CVs, checked before anything changes: the data's
    CV layout (count, degree, form, knots) is the curve's. With `world_space`,
    the CVs where the data sits in the world (`_data_placement`, through
    `hierarchy` when given; `_cv_points`). With them, the data's weights, one
    per CV (a periodic curve's repeated as its CVs are); None when it holds
    none, or all 1 (`_data_weights`)."""
    door = f"NurbsCurve.load({_label(src)}) makes a new curve"
    _no_history(curve, method, door)
    weights  = _data_weights(f"{method}: the weights", data, 1)
    fn       = type(curve)._raw_get_fn_set(curve)
    cvs      = np.asarray(data.cv, dtype=np.float64)
    knots    = np.asarray(data.kv, dtype=np.float64)
    now      = np.array(fn.knots())
    periodic = bool(getattr(data, "periodic", False))
    same = (
        len(cvs) == fn.numCVs
        and int(data.degree) == fn.degree
        and periodic == (fn.form == OpenMaya.MFnNurbsCurve.kPeriodic)
        and knots.shape == now.shape
        and np.allclose(knots, now, rtol=0.0, atol=1e-9)
    )
    if not same:
        raise ValueError(
            f"{method}: {_label(src)} holds another CV layout than {_name_of(curve)!r} ({len(cvs)} CVs "
            f"of degree {int(data.degree)}, {'periodic' if periodic else 'open'}, against its "
            f"{fn.numCVs} of degree {fn.degree}, {'periodic' if fn.form == OpenMaya.MFnNurbsCurve.kPeriodic else 'open'}"
            f", or other knots); a load updates the CVs of the same layout: {_name_of(door)}"
        )
    if weights is not None:
        weights = weights[np.asarray(data.geometry)]
    return _cv_points(cvs, method, _data_placement(method, data, hierarchy) if world_space else None), weights


def _surface_update(
    surface: NurbsSurface, method: str, src, data, world_space: bool, hierarchy: Any = None
) -> tuple[OpenMaya.MPointArray, np.ndarray | None]:
    """`NurbsSurface('x').load`'s CVs, checked before anything changes: the data's
    CV layout (counts, degrees and forms in U and V, and the knots it holds or
    leaves even, `_same_knots`) is the surface's; the surface keeps its knots.
    With `world_space`, the CVs where the data sits in the world
    (`_data_placement`, through `hierarchy` when given; `_cv_points`). With
    them, the data's weights, one per CV in the CVs' order; None when it holds
    none, or all 1 (`_data_weights`)."""
    door = f"NurbsSurface.load({_label(src)}) makes a new surface"
    _no_history(surface, method, door)
    weights = _data_weights(f"{method}: the weights", data, 2)
    fn      = type(surface)._raw_get_fn_set(surface)
    cvs     = np.asarray(data.cv, dtype=np.float64)
    kp      = OpenMaya.MFnNurbsSurface.kPeriodic
    same = (
        cvs.ndim == 3
        and cvs.shape[:2] == (fn.numCVsInU, fn.numCVsInV)
        and (int(data.degree_u), int(data.degree_v)) == (fn.degreeInU, fn.degreeInV)
        and (bool(data.periodic_u), bool(data.periodic_v)) == (fn.formInU == kp, fn.formInV == kp)
        and _same_knots(getattr(data, "knots_u", None), fn.knotsInU(), fn.numCVsInU, fn.degreeInU, fn.formInU == kp)
        and _same_knots(getattr(data, "knots_v", None), fn.knotsInV(), fn.numCVsInV, fn.degreeInV, fn.formInV == kp)
    )
    if not same:
        raise ValueError(
            f"{method}: {_label(src)} holds another CV layout than {_name_of(surface)!r} "
            f"({' x '.join(str(n) for n in cvs.shape[:2])} CVs of degrees {int(data.degree_u)} x "
            f"{int(data.degree_v)} against its {fn.numCVsInU} x {fn.numCVsInV} of degrees "
            f"{fn.degreeInU} x {fn.degreeInV}, or other forms or knots); a load updates the CVs of "
            f"the same layout: {_name_of(door)}"
        )
    if weights is not None:
        weights = weights[np.ix_(data.geometry_u, data.geometry_v)].reshape(-1)
    return _cv_points(cvs, method, _data_placement(method, data, hierarchy) if world_space else None), weights


def _same_knots(knots, now, count: int, degree: int, periodic: bool) -> bool:
    """True when a patch's knots in one direction (`knots`, Maya's layout) are the
    surface's there (`now`, of its `count` CVs of `degree`, `periodic` or not) to
    1e-9. Data that holds none there (Maya's default ones) says even knots, and
    the surface keeps its own when they make the same shape
    of the CVs: even ones (to their range), or any of degree 1, which only
    reparametrize a polyline; uneven ones of degree 2 or more make another."""
    now = np.asarray(now, dtype=np.float64)
    if knots is None:
        return degree == 1 or _even_knots(now, count - degree if periodic else count, degree, periodic)
    knots = np.asarray(knots, dtype=np.float64)
    return knots.shape == now.shape and bool(np.allclose(knots, now, rtol=0.0, atol=1e-9))


class _SetCVsCommand:
    """`NurbsCurve('x').load` / `NurbsSurface('x').load`: every CV of the shape, in
    one space (one undo step: rig's plug-in command). Undo puts back the old
    CVs.

    Two doors. Data without weights onto a shape whose weights are all 1:
    ``setCVPositions`` in the load's space. Data with `weights` (one per CV, in
    the CVs' order), or a shape that holds a weight other than 1: the CVs in
    object space, each with its weight in its ``w`` (1 without `weights`), the
    world ones taken through the shape's inverse world matrix here
    (``setCVPositions(kWorld)`` moves a weighted CV by the translation times its
    weight); undo puts back the old CVs and their weights the same way."""

    UNDO_EDIT = "NurbsCurve.load / NurbsSurface.load"

    def __init__(
        self, node, points: OpenMaya.MPointArray, world_space: bool, weights: np.ndarray | None = None
    ) -> None:
        self._path    = OpenMaya.MDagPath(type(node).get_mdagpath(node))
        self._fn_cls  = type(node)._raw_FN_SET
        self._points  = points
        self._weights = weights
        self._world   = world_space
        self._space   = OpenMaya.MSpace.kWorld if world_space else OpenMaya.MSpace.kObject
        self._old     = None
        self._new     = None  # the second door's CVs: (N, 4), object space
        _run_undoable(self)

    def _update(self, fn) -> None:
        if self._fn_cls is OpenMaya.MFnNurbsCurve:
            fn.updateCurve()
        else:
            fn.updateSurface()

    def _put(self, points: OpenMaya.MPointArray) -> None:
        fn = self._fn_cls(self._path)
        fn.setCVPositions(points, self._space)
        self._update(fn)

    def _put_weighted(self, held: np.ndarray) -> None:
        """Sets every CV from `held` (``(N, 4)``: object-space positions, each
        CV's weight in its ``w``). ``setCVPositions`` takes the weights of a
        shape that is or was rational and drops them on one that never was:
        those go in through the shape's ``weights`` plugs, which make it one."""
        fn = self._fn_cls(self._path)
        fn.setCVPositions(OpenMaya.MPointArray(held.tolist()), OpenMaya.MSpace.kObject)
        self._update(fn)
        taken  = np.array(self._fn_cls(self._path).cvPositions(OpenMaya.MSpace.kObject))[:, 3]
        missed = np.flatnonzero(taken != held[:, 3])
        if len(missed):
            plug = OpenMaya.MFnDependencyNode(self._path.node()).findPlug("weights", False)
            for index in missed.tolist():
                plug.elementByLogicalIndex(index).setDouble(float(held[index, 3]))

    def doIt(self) -> None:  # noqa: N802
        own = np.array(self._fn_cls(self._path).cvPositions(OpenMaya.MSpace.kObject))
        if self._weights is None and np.all(own[:, 3] == 1.0):
            self._old = self._fn_cls(self._path).cvPositions(self._space)
            self._put(self._points)
            return
        new = np.array(self._points)
        if self._world:
            inverse    = np.array(self._path.inclusiveMatrixInverse()).reshape(4, 4)
            new[:, :3] = new[:, :3] @ inverse[:3, :3] + inverse[3, :3]
        new[:, 3] = 1.0 if self._weights is None else self._weights
        self._old = own
        self._new = new
        self._put_weighted(new)

    def undoIt(self) -> None:  # noqa: N802
        if self._new is None:
            self._put(self._old)
        else:
            self._put_weighted(self._old)

    def redoIt(self) -> None:  # noqa: N802
        if self._new is None:
            self._put(self._points)
        else:
            self._put_weighted(self._new)


def _surface_inputs(data) -> tuple:
    """`NurbsSurface.create`'s input, checked, as ``MFnNurbsSurface.create`` takes
    it: ``(cvs (Nu * Nv, 3), knots U, knots V, degree U, degree V, form U, form
    V, weights)``, the weights one per CV in the CVs' order, None for a surface
    that is not rational (`_data_weights`). It makes nothing; input that is no
    surface raises TypeError or ValueError."""
    # a NurbsSurfaceData, duck-typed so cgmath is never imported here; read on the
    # class, so a node or a plug (whose attributes are Maya's) is never asked
    if not (hasattr(type(data), "kv_u") and hasattr(type(data), "cv")):
        raise TypeError(
            f"NurbsSurface.create() takes a NurbsSurfaceData, got {type(data).__name__} "
            f"(NurbsSurface.load(path) reads one from a file)"
        )
    degrees = []
    for axis in ("u", "v"):
        degree = getattr(data, f"degree_{axis}")
        if isinstance(degree, bool) or not isinstance(degree, Integral):
            raise TypeError(f"NurbsSurface.create() degree_{axis} must be an int, got {degree!r}")
        if degree < 1:
            raise ValueError(f"NurbsSurface.create() degree_{axis} must be 1 or more, got {degree}")
        degrees.append(int(degree))
    points = np.asarray(data.points, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"NurbsSurface.create() points must be (Nu, Nv, 3), got {points.shape}")
    for axis, count, degree, periodic in zip("UV", points.shape[:2], degrees, (data.periodic_u, data.periodic_v)):
        # a periodic direction repeats its first `degree` rows: `degree` of them make it
        least = degree if periodic else degree + 1
        if count < least:
            raise ValueError(
                f"a{' periodic' if periodic else ''} surface of degree {degree} in {axis} takes {least} "
                f"rows of points or more there, got {count}"
            )
    if not np.isfinite(points).all():
        raise ValueError("NurbsSurface.create() points must be finite (got nan or inf)")
    weights = _data_weights("NurbsSurface.create() weights", data, 2)
    cvs     = np.asarray(data.cv, dtype=np.float64)
    if weights is not None:
        # as the CVs: a periodic direction's first rows or columns repeated at its end
        weights = weights[np.ix_(data.geometry_u, data.geometry_v)].reshape(-1)
    kp, ko = OpenMaya.MFnNurbsSurface.kPeriodic, OpenMaya.MFnNurbsSurface.kOpen
    return (
        cvs.reshape(-1, 3),
        np.asarray(data.kv_u, dtype=np.float64),
        np.asarray(data.kv_v, dtype=np.float64),
        degrees[0],
        degrees[1],
        kp if data.periodic_u else ko,
        kp if data.periodic_v else ko,
        weights,
    )


def _create_surface(
    data,
    name:        str               | None,
    target:      OpenMaya.MDagPath | None = None,
    world_space: bool                     = False,
    hierarchy:   Any                      = None,
    uuids:       bool                     = False,
) -> str:
    """`NurbsSurface._create`'s body: the ride, as `_create_curve`'s. Returns the
    transform's name, or with `target` the shape's full path.

    In this order (`NurbsSurface.create` holds the one undo chunk around it):

    1. check the input (`_surface_inputs`); with `world_space`, take the CVs
       where the data sits in the world (`_data_placement`, through `hierarchy`
       when given; `_target_space`), in the target's space when there is one:
       nothing is made yet;
    2. ``cmds.createNode("transform", name="surface#", skipSelect=True)``, the
       recorded node the surface rides with;
    3. ``MFnNurbsSurface.create(..., parent=<transform>)``: the shape, under it
       (rational, each CV's weight in its ``w``, when the data holds weights);
    4. ``cmds.sets`` into ``initialShadingGroup``, then ``cmds.rename`` of the
       transform (Maya renames the shape after it) and ``cmds.xform`` of where
       the data sits (skipped for the identity, which the new transform
       already has, and with `world_space`: it is in the CVs); with `target`
       (``transform=``) instead, the shape moved under it, the transform
       deleted and the shape named (`_put_under`);
    5. with `uuids`, the shape takes the data's uuid (`_files.adopt_uuid`),
       checked free last before step 2 (the data's own refusals come first).

    Any error after step 2 deletes what it made (`_discard`) before it
    propagates.
    """
    cvs, knots_u, knots_v, degree_u, degree_v, form_u, form_v, weights = _surface_inputs(data)
    if world_space:
        space = _target_space("NurbsSurface.create()", _data_placement("NurbsSurface.create()", data, hierarchy), target)
        cvs   = cvs @ space[:3, :3] + space[3, :3]
    if target is not None:
        name, matrix = _shape_name(target, name), None
    else:
        name   = _shape_create_name(name)
        matrix = None if world_space else _new_transform_matrix("NurbsSurface.create()", data, hierarchy)
    if uuids:
        _files.free_uuids("NurbsSurface.create()", [("the NurbsSurfaceData", getattr(data, "uuid", None))], _files.FRESH_UUID)

    xform = cmds.createNode("transform", name="surface#", skipSelect=True)
    sel   = OpenMaya.MSelectionList()
    sel.add(_name_of(xform))
    parent = sel.getDependNode(0)
    handle = OpenMaya.MObjectHandle(parent)
    moved  = None
    try:
        try:
            shape = NurbsSurface.FN_SET().create(
                _weighted_cvs(cvs, weights),
                OpenMaya.MDoubleArray(knots_u.tolist()),
                OpenMaya.MDoubleArray(knots_v.tolist()),
                degree_u,
                degree_v,
                form_u,
                form_v,
                weights is not None,  # rational: each CV's weight in its w
                parent,
            )
        except RuntimeError as error:
            raise RuntimeError(
                f"NurbsSurface.create(): Maya refused the surface ({cvs.shape[0]} CVs, degrees "
                f"{degree_u} x {degree_v}): {error}"
            ) from None
        _cmds_edit.sets(xform, forceElement="initialShadingGroup")
        if target is not None:
            moved = OpenMaya.MObjectHandle(shape)
            path  = _put_under(shape, parent, target, name)
            if uuids:
                _files.adopt_uuid(path, data.uuid)
            return path
        if name:
            # the shape follows the transform (surfaceShape<N> -> <name>Shape)
            xform = _cmds_edit.rename(xform, name)
        if matrix is not None:
            _cmds_edit.xform(xform, matrix=matrix)
        if uuids:
            _files.adopt_uuid(_shape_path(shape), data.uuid)
    except BaseException:
        _discard(handle, moved)
        raise
    return xform


def _default_knots(count: int, degree: int, periodic: bool) -> np.ndarray:
    """Maya's default knots, in its layout, for a curve of `count` points of
    `degree`: one apart, the end ones of an open curve repeated `degree` times
    (``cmds.curve``'s knots: ``0 0 0 1 2 3 3 3`` for six points of degree 3),
    or, on a periodic curve (`count` points before the wrap), running past
    both ends (``cmds.circle``'s: ``-2 -1 0 ... 9 10`` for eight points)."""
    if periodic:
        return np.arange(1.0 - degree, count + degree)
    return np.clip(np.arange(count + degree - 1) - (degree - 1.0), 0.0, count - degree)


def _even_knots(knots: np.ndarray, count: int, degree: int, periodic: bool) -> bool:
    """True when `knots` (Maya's layout, of a direction of `count` points before
    the wrap) are evenly spaced, to their range: the knots a NurbsSurfaceData
    gives back, the same shape."""
    uniform = _default_knots(count, degree, periodic)
    return knots.shape == uniform.shape and _same_spacing(knots, uniform, degree)


def _same_spacing(knots: np.ndarray, other: np.ndarray, degree: int) -> bool:
    """True when two knot vectors (Maya's layout) of one curve give it the same
    shape: equal once each is scaled to its own parameter range, from its
    ``degree``-th knot to its ``degree``-th from the end."""

    def unit(k):
        return (k - k[degree - 1]) / (k[-degree] - k[degree - 1])

    return bool(np.allclose(unit(knots), unit(other), rtol=0.0, atol=1e-9))


def _placement(shape, world_space: bool) -> dict:
    """The ``uuid`` and ``parent_uuid`` of `shape`'s data, as `Mesh.serialize`
    writes a MeshData's (`_data_ids`): keywords for it. A NurbsCurveData or a
    NurbsSurfaceData holds no name and no matrix: the transform its
    ``parent_uuid`` names places it."""
    return _data_ids(shape, world_space)


def _new_transform_matrix(method: str, data, hierarchy) -> list | None:
    """The 16 values ``cmds.xform`` puts on the new transform of `data` (a
    NurbsCurveData or NurbsSurfaceData; None for points): where the data sits
    (`_data_placement`, through `hierarchy` when given), as `Mesh.create`
    places a MeshData. None for points, or for the identity, which a new
    transform has already."""
    if data is None:
        return None
    matrix = _data_placement(method, data, hierarchy).ravel()
    return None if np.array_equal(matrix, np.eye(4).ravel()) else matrix.tolist()


def _curve_inputs(
    points: ArrayLike | NurbsCurveData, degree: int | None, kv: ArrayLike | None
) -> tuple[np.ndarray, np.ndarray, int, bool, np.ndarray | None]:
    """`NurbsCurve.create`'s input, checked, as ``MFnNurbsCurve.create`` takes
    it: ``(cvs (N, 3), knots (N + degree - 1,), degree, periodic, weights)``,
    the weights one per CV, None for a curve that is not rational. It makes
    nothing; input that is no curve raises TypeError or ValueError.

    A NurbsCurveData gives its ``cv`` (its points, a periodic curve's first
    ``degree`` repeated at the end), ``degree``, ``kv`` and ``weights``
    (`_data_weights`, repeated as the points are). Points take `degree` (None:
    3) and `kv` (None: Maya's default knots); ``(N, 4)`` ones hold each CV's
    weight in their ``w``."""
    # a NurbsCurveData, duck-typed so cgmath is never imported here; read on the
    # class, so a node or a plug (whose attributes are Maya's) is never asked
    if hasattr(type(points), "kv") and hasattr(type(points), "cv"):
        given = [key for key, value in (("degree", degree), ("kv", kv)) if value is not None]
        if given:
            raise TypeError(
                f"NurbsCurve.create() got {' and '.join(given)} with a "
                f"{type(points).__name__}, which carries its own degree and knots "
                f"(degree= and kv= describe points)"
            )
        data     = points
        weights  = _data_weights("NurbsCurve.create() weights", data, 1)
        periodic = bool(getattr(points, "periodic", False))
        degree   = points.degree
        kv       = points.kv
        points   = points.cv
        if weights is not None:
            weights = weights[np.asarray(data.geometry)]
    else:
        data     = None
        weights  = None
        periodic = False
        if degree is None:
            degree = 3

    if isinstance(degree, bool) or not isinstance(degree, Integral):
        raise TypeError(f"NurbsCurve.create() degree must be an int, got {degree!r}")
    degree = int(degree)
    if degree < 1:  # MFnNurbsCurve.create crashes Maya on degree 0
        raise ValueError(f"NurbsCurve.create() degree must be 1 or more, got {degree}")

    try:
        cvs = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        cvs = None
    if cvs is None or cvs.ndim == 0:
        raise TypeError(
            f"NurbsCurve.create() takes (N, 3) points or a NurbsCurveData, got "
            f"{type(points).__name__}"
        )
    if cvs.ndim == 2 and cvs.shape[1] == 4:
        # homogeneous points (MPoints, an MPointArray): w is the CV's weight, 1 on a curve
        # that is not rational
        if not np.all(cvs[:, 3] == 1.0):
            if data is not None:
                raise ValueError(
                    "NurbsCurve.create() takes a NurbsCurveData of (N, 3) points: this one's are (N, 4) "
                    "with a w other than 1 (a rational curve's weights go in its weights field)"
                )
            weights = cvs[:, 3]
            if not (np.isfinite(weights).all() and (weights > 0.0).all()):
                raise ValueError(
                    "NurbsCurve.create() (N, 4) points hold each CV's weight in w, which must be "
                    "finite and above zero"
                )
        cvs = cvs[:, :3]
    if cvs.ndim != 2 or cvs.shape[1] != 3:
        raise ValueError(f"NurbsCurve.create() points must be (N, 3), got {cvs.shape}")
    count = cvs.shape[0]
    if count < degree + 1:
        raise ValueError(
            f"a curve of degree {degree} takes {degree + 1} points or more, got {count}"
        )
    if not np.isfinite(cvs).all():
        raise ValueError("NurbsCurve.create() points must be finite (got nan or inf)")

    size = count + degree - 1
    if kv is None:
        return cvs, _default_knots(count, degree, False), degree, periodic, weights

    try:
        knots = np.asarray(kv, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(
            f"NurbsCurve.create() kv must be numbers, got {type(kv).__name__}"
        ) from None
    if knots.ndim != 1 or knots.shape[0] != size:
        # scipy and The NURBS Book write one more knot at each end
        padded = " (leave out the first and the last)" if knots.shape == (size + 2,) else ""
        raise ValueError(
            f"{count} points of degree {degree} take {size} knots (Maya's layout: "
            f"points + degree - 1), got {knots.shape[0] if knots.ndim == 1 else knots.shape}"
            f"{padded}"
        )
    if not np.isfinite(knots).all():
        raise ValueError("NurbsCurve.create() kv must be finite (got nan or inf)")
    if np.any(np.diff(knots) < 0.0):
        raise ValueError("NurbsCurve.create() kv must never decrease")
    repeats = int(np.unique(knots, return_counts=True)[1].max())
    if repeats > degree:
        raise ValueError(
            f"a knot of a degree {degree} curve repeats {degree} times at most "
            f"(Maya's layout), got one {repeats} times"
        )
    if not knots[size - degree] > knots[degree - 1]:
        raise ValueError("NurbsCurve.create() kv must cover a parameter range longer than zero")
    return cvs, knots, degree, periodic, weights


def _create_curve(
    points:      ArrayLike         | NurbsCurveData,
    degree:      int               | None,
    kv:          ArrayLike         | None,
    name:        str               | None,
    target:      OpenMaya.MDagPath | None           = None,
    world_space: bool                               = False,
    hierarchy:   Any                                = None,
    uuids:       bool                               = False,
) -> str:
    """`NurbsCurve._create`'s body: the ride, as `Mesh.create`'s. Returns the
    transform's name, or with `target` the shape's full path.

    In this order (`NurbsCurve.create` holds the one undo chunk around it):

    1. check the input (`_curve_inputs`); with `world_space`, take the CVs
       where the data sits in the world (`_data_placement`, through `hierarchy`
       when given; `_target_space`; points are world positions as they are), in
       the target's space when there is one: nothing is made yet;
    2. ``cmds.createNode("transform", name="curve#", skipSelect=True)``, the
       recorded node the curve rides with (``cmds.curve``'s default name);
    3. ``MFnNurbsCurve.create(..., parent=<transform>)``: the shape, under it
       (rational, each CV's weight in its ``w``, when the input holds weights);
    4. ``cmds.rename`` of the transform (Maya renames the shape after it) and
       ``cmds.xform`` of where a NurbsCurveData sits (skipped for points, the
       identity or `world_space`, as `_create_surface` does); with `target`
       (``transform=``) instead, the shape moved under it, the transform
       deleted and the shape named (`_put_under`);
    5. with `uuids`, the shape takes a NurbsCurveData's uuid (`_files.adopt_uuid`;
       points hold none), checked free last before step 2 (the data's own
       refusals come first).

    Any error after step 2 deletes what it made (`_discard`) before it
    propagates.
    """
    data = points if hasattr(type(points), "kv") and hasattr(type(points), "cv") else None
    uuid = getattr(data, "uuid", None)
    cvs, knots, degree, periodic, weights = _curve_inputs(points, degree, kv)
    if world_space:
        placed = _data_placement("NurbsCurve.create()", data, hierarchy) if data is not None else None
        space  = _target_space("NurbsCurve.create()", placed, target)
        cvs    = cvs @ space[:3, :3] + space[3, :3]
    if target is not None:
        name, matrix = _shape_name(target, name), None
    else:
        name   = _shape_create_name(name)
        matrix = None if world_space else _new_transform_matrix("NurbsCurve.create()", data, hierarchy)
    if uuids:
        _files.free_uuids("NurbsCurve.create()", [("the NurbsCurveData", uuid)], _files.FRESH_UUID)
    form  = OpenMaya.MFnNurbsCurve.kPeriodic if periodic else OpenMaya.MFnNurbsCurve.kOpen

    xform = cmds.createNode("transform", name="curve#", skipSelect=True)
    sel   = OpenMaya.MSelectionList()
    sel.add(_name_of(xform))
    parent = sel.getDependNode(0)
    handle = OpenMaya.MObjectHandle(parent)
    moved  = None
    try:
        try:
            shape = NurbsCurve.FN_SET().create(
                _weighted_cvs(cvs, weights),
                OpenMaya.MDoubleArray(knots.tolist()),
                degree,
                form,
                False,  # not 2D
                weights is not None,  # rational: each CV's weight in its w
                parent,
            )
        except RuntimeError as error:
            # Maya says little ("Unexpected Internal Failure" for a periodic
            # curve whose CVs or knots do not repeat): name the curve
            raise RuntimeError(
                f"NurbsCurve.create(): Maya refused the curve ({len(cvs)} CVs, "
                f"degree {degree}, {'periodic' if periodic else 'open'}): {error}"
            ) from None
        if target is not None:
            moved = OpenMaya.MObjectHandle(shape)
            path  = _put_under(shape, parent, target, name)
            if uuids:
                _files.adopt_uuid(path, uuid)
            return path
        if name:
            # the shape follows the transform (curveShape<N> -> <name>Shape)
            xform = _cmds_edit.rename(xform, name)
        if matrix is not None:
            _cmds_edit.xform(xform, matrix=matrix)
        if uuids:
            _files.adopt_uuid(_shape_path(shape), uuid)
    except BaseException:
        _discard(handle, moved)
        raise
    return xform


# the public names (user decision 2026-10-17: import leaks hidden)
__all__ = [
    "NurbsCurve",
    "NurbsSurface",
]
