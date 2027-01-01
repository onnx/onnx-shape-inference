# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape inference context and merge policies."""

from __future__ import annotations

__all__ = [
    "OpUsageError",
    "ShapeInferenceContext",
    "ShapeInferenceError",
    "ShapeMergePolicy",
    "SYM_DATA_KEY",
]

import contextlib
import dataclasses
import json
import logging
from collections.abc import Generator, Iterable, Mapping, Sequence
from typing import Literal

import onnx_ir as ir

from onnx_shape_inference import _symbolic_shapes

logger = logging.getLogger(__name__)

SYM_DATA_KEY = "pkg.onnx_shape_inference.sym_data"

# Shape programs use short vectors; packed weights and index arrays stay as tensors.
MAX_SYMBOLIC_ELEMENTS = 1024

# Engine-generated anonymous dimension names (see
# :meth:`ShapeInferenceContext.new_symbolic_dim`).  These are placeholders for
# genuinely data-dependent dims and are the only symbols the anchor/constraint
# pass is allowed to rename.  Eligibility for renaming is tracked by identity on
# the context (``ShapeInferenceContext.is_generated_symbol``), NOT by matching
# this spelling — a model author may legitimately declare a symbol named ``_d0``
# and must never have it rewritten.  The prefix is only the seed for minting.
_ANON_DIM_PREFIX = "_d"


class _SymbolAllocator:
    """Shared minting state for a context tree (parent + function-body children).

    A single instance is shared *by reference* across a parent context and every
    child context created for model-local function or op-schema-function bodies
    (see :meth:`ShapeInferenceContext.create_child`).  Sharing this state keeps
    every minted name globally unique and — critically for soundness — ensures:

    * ``reserved`` (names already present in the model) is visible to children,
      so a child never mints a name the parent reserved (e.g. an author-declared
      ``_d0``), which would falsely conflate independent dims; and
    * ``generated`` (names the engine minted) is visible to the parent, so a
      symbol minted inside a child body is still recognised as engine-generated
      upstream by :meth:`ShapeInferenceContext.is_generated_symbol` — enabling
      correct renaming and blocking unsound ones.
    """

    def __init__(self) -> None:
        self.counter: int = 0
        # Names already present in the model; never minted.
        self.reserved: set[str] = set()
        # Names the engine minted via ``mint`` (rename-eligible).
        self.generated: set[str] = set()

    def mint(self) -> str:
        """Return a fresh ``_dN`` name not in ``reserved`` or ``generated``."""
        while True:
            name = f"{_ANON_DIM_PREFIX}{self.counter}"
            self.counter += 1
            if name not in self.reserved and name not in self.generated:
                self.generated.add(name)
                return name


def _dim_expr_string(dim: int | ir.SymbolicDim | str | None) -> str | None:
    """Return the canonical expression string for a dimension, or ``None``.

    Concrete ints and unknown/anonymous ``SymbolicDim(None)`` return ``None``
    because they carry no symbol to relate.
    """
    if isinstance(dim, str):
        return dim or None
    if isinstance(dim, ir.SymbolicDim):
        return dim.value
    return None


class ShapeInferenceError(ValueError):
    """A recorded error from shape inference.

    Can be raised directly (it is a :class:`ValueError` subclass) or stored
    for later inspection via :attr:`ShapeInferenceContext.errors`.

    Attributes:
        node_name: The name of the node (or ``None`` if unnamed).
        op_type: The operator type (e.g. ``"Add"``).
        domain: The operator domain.
        message: Human-readable description of the error.
    """

    def __init__(
        self,
        *,
        node_name: str | None,
        op_type: str,
        domain: str,
        message: str,
    ) -> None:
        self.node_name = node_name
        self.op_type = op_type
        self.domain = domain
        self.message = message
        super().__init__(str(self))

    def __str__(self) -> str:
        op_id = f"{self.domain}::{self.op_type}" if self.domain else self.op_type
        node_desc = f" (node {self.node_name!r})" if self.node_name else ""
        return f"{op_id}{node_desc}: {self.message}"


class OpUsageError(ValueError):
    """Raised when an operator node has invalid structure.

    This indicates the model is malformed: wrong number of inputs, missing
    required inputs, or missing required attributes.
    """

    def __init__(self, node: ir.Node, message: str) -> None:
        self.node = node
        self.message = message
        super().__init__(str(self))

    def __str__(self) -> str:
        op_id = (
            f"{self.node.domain}::{self.node.op_type}"
            if self.node.domain
            else self.node.op_type
        )
        node_desc = f" (node {self.node.name!r})" if self.node.name else ""
        return f"{op_id}{node_desc}: {self.message}"


def check_inputs(node: ir.Node, *names: str) -> tuple[ir.Value, ...]:
    """Validate that required positional inputs exist and are not None.

    Args:
        node: The node to validate.
        *names: Names of required inputs, in positional order.

    Returns:
        A tuple of :class:`ir.Value` for each required input.

    Raises:
        OpUsageError: If the node has fewer inputs than required or
            any required input is ``None``.
    """
    min_count = len(names)
    if len(node.inputs) < min_count:
        raise OpUsageError(
            node,
            f"Expected at least {min_count} input(s), got {len(node.inputs)}",
        )
    values: list[ir.Value] = []
    for i, name in enumerate(names):
        v = node.inputs[i]
        if v is None:
            raise OpUsageError(
                node,
                f"Required input '{name}' (#{i}) is None",
            )
        values.append(v)
    return tuple(values)


def require_attr(node: ir.Node, name: str) -> ir.Attr:
    """Get a required attribute, raising :class:`OpUsageError` if missing.

    Args:
        node: The node to read from.
        name: Attribute name.

    Returns:
        The attribute.

    Raises:
        OpUsageError: If the attribute does not exist.
    """
    attr = node.attributes.get(name)
    if attr is None:
        raise OpUsageError(node, f"Missing required attribute '{name}'")
    return attr


ShapeMergePolicy = Literal["skip", "override", "refine", "strict"]
"""Policy for merging inferred shapes/dtypes with existing values.

* ``"skip"``: Don't update if shape/dtype already exists.
* ``"override"``: Always replace with inferred shape/dtype.
* ``"refine"``: Only update if inferred is more specific
    (concrete beats symbolic, named symbolic beats None).
* ``"strict"``: Fail if inferred shape/dtype conflicts with existing.
"""


def _is_more_specific(
    inferred_dim: int | ir.SymbolicDim,
    existing_dim: int | ir.SymbolicDim,
) -> bool:
    """Check if the inferred dimension is more specific than the existing one.

    Specificity order: concrete int > named symbolic > unknown (None)
    """
    # Concrete int is most specific
    if isinstance(inferred_dim, int):
        return not isinstance(existing_dim, int)

    # Named symbolic is more specific than unknown
    if isinstance(inferred_dim, ir.SymbolicDim) and inferred_dim.value is not None:
        if isinstance(existing_dim, ir.SymbolicDim) and existing_dim.value is None:
            return True

    return False


def _dims_conflict(
    dim1: int | ir.SymbolicDim,
    dim2: int | ir.SymbolicDim,
) -> bool:
    """Check if two dimensions conflict (both concrete but different values)."""
    if isinstance(dim1, int) and isinstance(dim2, int):
        return dim1 != dim2
    return False


@dataclasses.dataclass
class _ValueSnapshot:
    type: ir.TypeProtocol | None
    shape: ir.Shape | None
    shape_copy: ir.Shape | None
    const_value: ir.TensorProtocol | None
    sym_data: str | None
    symbolic_value: list[int | ir.SymbolicDim] | None
    symbolic_value_copy: list[int | ir.SymbolicDim] | None
    propagated_constant: ir.TensorProtocol | None


class _InferenceTransaction:
    """A journal proportional to values touched by one inference attempt."""

    def __init__(self, context: ShapeInferenceContext) -> None:
        self.values: dict[ir.Value, _ValueSnapshot] = {}
        self.types: dict[int, tuple[ir.TensorType | ir.SparseTensorType, ir.DataType]] = {}
        self.error_count = len(context._errors)
        self.equality_count = len(context._symbolic_equalities)
        self.upper_bound_count = len(context._symbolic_upper_bounds)

    def remember(self, context: ShapeInferenceContext, value: ir.Value) -> None:
        type_ = value.type
        # Sequence/Optional dtype setters recurse into their element type, so
        # journal the actual mutable tensor leaf rather than only the wrapper.
        leaf = type_
        while isinstance(leaf, (ir.SequenceType, ir.OptionalType)):
            leaf = leaf.elem_type
        if isinstance(leaf, (ir.TensorType, ir.SparseTensorType)):
            self.types.setdefault(id(leaf), (leaf, leaf.dtype))
        if value in self.values:
            return
        symbolic = context._symbolic_values.get(value)
        self.values[value] = _ValueSnapshot(
            type=type_,
            shape=value.shape,
            shape_copy=value.shape.copy() if value.shape is not None else None,
            const_value=value.const_value,
            sym_data=value.metadata_props.get(SYM_DATA_KEY),
            symbolic_value=symbolic,
            symbolic_value_copy=list(symbolic) if isinstance(symbolic, list) else None,
            propagated_constant=context._propagated_constants.get(value),
        )

    def rollback(self, context: ShapeInferenceContext) -> None:
        # Value.dtype mutates TensorType in place. Restore the original objects
        # first so aliases outside the node are repaired as well.
        for type_, dtype in self.types.values():
            type_.dtype = dtype
        for value, state in self.values.items():
            value.type = state.type
            if state.shape is not None and state.shape != state.shape_copy:
                for index, dim in enumerate(state.shape_copy):
                    state.shape[index] = dim
            value.shape = state.shape
            value.const_value = state.const_value
            if state.sym_data is None:
                value.metadata_props.pop(SYM_DATA_KEY, None)
            else:
                value.metadata_props[SYM_DATA_KEY] = state.sym_data
            if state.symbolic_value is None:
                context._symbolic_values.pop(value, None)
            else:
                state.symbolic_value[:] = state.symbolic_value_copy
                context._symbolic_values[value] = state.symbolic_value
            if state.propagated_constant is None:
                context._propagated_constants.pop(value, None)
            else:
                context._propagated_constants[value] = state.propagated_constant
        del context._errors[self.error_count :]
        del context._symbolic_equalities[self.equality_count :]
        del context._symbolic_upper_bounds[self.upper_bound_count :]


class ShapeInferenceContext:
    """Context for shape and type inference operations.

    Tracks constraints, and provides utilities for shape inference functions.

    Attributes:
        opset_imports: Mapping from domain to opset version.
        policy: The shape merge policy.
    """

    def __init__(
        self,
        opset_imports: Mapping[str, int] | None = None,
        policy: ShapeMergePolicy = "refine",
        resolved_attrs: dict[str, ir.Attr] | None = None,
        *,
        allocator: _SymbolAllocator | None = None,
        symbolic_dim_bounds: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        """Initialize the shape inference context.

        Args:
            opset_imports: Mapping from ONNX domain to opset version
                (e.g. ``{"": 17}``).  When ``None``, defaults to ``{"": 1}``.
            policy: The shape merge policy to use.
            resolved_attrs: Resolved attribute values for a function body context.
                When inferring inside a function body, this maps function-level
                attribute parameter names to their actual :class:`ir.Attr` values
                (from the call site or function defaults).  Used to substitute
                RefAttr references before calling each op's inference function.
                ``None`` for top-level (non-function) graph inference.
            allocator: Shared symbolic-dim minting state.  Defaults to a fresh
                :class:`_SymbolAllocator`; child contexts for function bodies pass
                the parent's allocator (via :meth:`create_child`) so reserved and
                generated names are shared across the whole context tree.
            symbolic_dim_bounds: Inclusive non-negative bounds on named dimensions.
                These are caller preconditions, not runtime checks.
        """
        self.opset_imports: Mapping[str, int] = opset_imports or {"": 1}
        self.policy = policy
        self.resolved_attrs: dict[str, ir.Attr] | None = resolved_attrs

        # Recorded errors from shape inference
        self._errors: list[ShapeInferenceError] = []
        # Shared minting state (counter + reserved + generated names).  Shared by
        # reference with any child context, so names stay globally unique and the
        # reserved/generated sets propagate both ways across parent and children.
        self._allocator: _SymbolAllocator = allocator or _SymbolAllocator()
        self._dim_bounds: dict[str, tuple[int, int]] = {}
        for name, interval in (symbolic_dim_bounds or {}).items():
            if not _symbolic_shapes.parse_symbolic_expression(name).is_Symbol:
                raise ValueError(f"Dimension bound must name a single symbol: {name!r}")
            if (
                len(interval) != 2
                or any(type(endpoint) is not int for endpoint in interval)
                or not 0 <= interval[0] <= interval[1]
            ):
                raise ValueError(
                    f"Invalid inclusive dimension bounds for {name!r}: {interval}"
                )
            self._dim_bounds[name] = tuple(interval)
        self._allocator.reserved.update(self._dim_bounds)
        # Partial data propagation: symbolic element values keyed by ir.Value
        self._symbolic_values: dict[ir.Value, list[int | ir.SymbolicDim]] = {}
        self._propagated_constants: dict[ir.Value, ir.TensorProtocol] = {}
        # Symbolic-dimension equality constraints discovered during inference,
        # stored as canonical ``(a_str, b_str)`` string pairs.  These relate an
        # engine-inferred expression to a user-declared (anchor) expression and
        # are resolved into a renaming by the engine's anchor/constraint pass.
        self._symbolic_equalities: list[tuple[str, str]] = []
        # Upper-bound constraints ``lhs <= rhs`` for data-dependent dims (e.g.
        # ``NonZero`` count <= number of elements).  Kept for consumers that
        # want provable bounds; not used for renaming.
        self._symbolic_upper_bounds: list[tuple[str, str]] = []
        self._transactions: list[_InferenceTransaction] = []

    @contextlib.contextmanager
    def transaction(self, node: ir.Node) -> Generator[None, None, None]:
        """Roll back inference metadata if an inference attempt raises.

        Node inputs and outputs are journaled before inference, including direct
        changes to their type, shape, constant and symbolic-data annotation.
        Values subsequently changed through this context's setters are journaled
        on first use. Propagated data, constant ownership and newly recorded
        errors and constraints are restored on failure. Successful attempts keep
        their normal behavior. Nested transactions on this context are supported.

        The journal does not copy tensors or traverse previous graph history.
        Allocated/reserved symbol names are intentionally retained after failure
        so a name exposed by an aborted attempt is never reused. Transactions do
        not cover tensor contents, graph structure, unrelated metadata or changes
        made through a different (including child) context.

        Args:
            node: The node whose inference is attempted.

        Yields:
            Control to the inference implementation.
        """
        transaction = _InferenceTransaction(self)
        self._transactions.append(transaction)
        try:
            for value in (*node.inputs, *node.outputs):
                if value is not None:
                    self._remember_value(value)
            yield
        except BaseException:
            transaction.rollback(self)
            raise
        finally:
            self._transactions.pop()

    def _remember_value(self, value: ir.Value) -> None:
        for transaction in self._transactions:
            transaction.remember(self, value)

    def create_child(
        self,
        opset_imports: Mapping[str, int] | None = None,
        *,
        resolved_attrs: dict[str, ir.Attr] | None = None,
    ) -> ShapeInferenceContext:
        """Create a child context for function-body inference.

        The child shares this context's :class:`_SymbolAllocator` (counter plus
        reserved and generated name sets) so that symbolic-dim identities stay
        globally consistent across parent and child: the child never mints a name
        the parent reserved, and any name the child mints is recognised as
        engine-generated at the parent level.

        Args:
            opset_imports: Opset versions for the child (the function body's own
                imports).  Defaults to this context's imports.
            resolved_attrs: Resolved attribute values for the function body.

        Returns:
            A new :class:`ShapeInferenceContext` sharing this one's allocator.
        """
        return ShapeInferenceContext(
            opset_imports=opset_imports if opset_imports is not None else self.opset_imports,
            policy=self.policy,
            resolved_attrs=resolved_attrs,
            allocator=self._allocator,
            symbolic_dim_bounds=self._dim_bounds,
        )

    def get_dim_bounds(self, dim: int | ir.SymbolicDim) -> tuple[int, int] | None:
        """Return proven inclusive integer bounds, or ``None`` if not bounded."""
        expr = _symbolic_shapes.dim_to_expr(dim)
        if expr is None:
            return None
        interval = _symbolic_shapes.expression_bounds(expr, self._dim_bounds)
        if interval is None or not all(endpoint.is_Integer for endpoint in interval):
            return None
        return int(interval[0]), int(interval[1])

    @property
    def opset(self) -> int:
        """The default opset version for inference."""
        return self.opset_imports.get("", 1)

    def get_opset_version(self, domain: str) -> int:
        """Get the opset version for a specific domain."""
        if domain in self.opset_imports:
            return self.opset_imports[domain]
        if domain in ("", "ai.onnx"):
            return self.opset
        return 1

    def reserve_symbol_names(self, names: Iterable[str]) -> None:
        """Reserve pre-existing model symbol names so mints never collide.

        Called by the engine before inference with every symbol name already
        present in the model (graph inputs/outputs, ``value_info``,
        initializers, and subgraphs).  A reserved name is skipped by
        :meth:`new_symbolic_dim`.  Because the reserved set lives on the shared
        allocator, reservations made on a parent context are also honoured by any
        child context created via :meth:`create_child`.
        """
        self._allocator.reserved.update(names)

    def is_generated_symbol(self, name: str) -> bool:
        """Return whether *name* was minted by ``new_symbolic_dim``.

        This is the authoritative (identity-based) test for anonymous-symbol
        eligibility used by the anchor/constraint pass — as opposed to matching
        the ``_dN`` spelling, which would misclassify an author-declared symbol
        literally named ``_d0``.  The generated set is shared across the context
        tree, so a name minted in a function-body child is recognised here too.
        """
        return name in self._allocator.generated

    @property
    def generated_dim_names(self) -> frozenset[str]:
        """The set of anonymous dim names minted in this context tree."""
        return frozenset(self._allocator.generated)

    def new_symbolic_dim(self) -> ir.SymbolicDim:
        """Create a new symbolic dimension with a unique auto-generated name.

        Use this instead of ``ir.SymbolicDim(None)`` so that each unknown
        dimension gets a distinct identity.  Subsequent inference steps can
        then establish relationships between these named dimensions.

        The generated name is guaranteed not to collide with any symbol already
        present in the model (see :meth:`reserve_symbol_names`) and is recorded
        as engine-generated so the anchor/constraint pass may rename it.

        Returns:
            A :class:`ir.SymbolicDim` with a unique name like ``_d0``, ``_d1``, …
        """
        return ir.SymbolicDim(self._allocator.mint())

    def simplify_dim(
        self,
        dim: int | ir.SymbolicDim,
        *,
        assume_divisible: bool = False,
    ) -> int | ir.SymbolicDim:
        """Canonicalize a (possibly symbolic) dimension.

        Concrete ints and anonymous/unknown dims are returned unchanged.  A
        named symbolic dim is simplified via
        :func:`_symbolic_shapes.simplify_expression`.

        Args:
            dim: The dimension to simplify.
            assume_divisible: Passed through to
                :func:`_symbolic_shapes.simplify_expression`.  Ops that
                guarantee exact division (e.g. ``Reshape`` resolving a ``-1``
                dimension) may pass ``True`` to collapse ``2*(c//2) -> c``.
                Ops with genuine rounding (``Resize``/``Tile``/pooling) must
                leave it ``False``.

        Returns:
            The simplified dimension, as an ``int`` when it reduces to a
            concrete value, otherwise a :class:`ir.SymbolicDim`.
        """
        if isinstance(dim, int):
            return dim
        if not isinstance(dim, ir.SymbolicDim) or dim.value is None:
            return dim
        simplified = _symbolic_shapes.simplify_expression(
            dim.value, assume_divisible=assume_divisible
        )
        return _symbolic_shapes.expr_to_dim(simplified)

    def add_symbolic_equality(
        self,
        a: int | ir.SymbolicDim | str,
        b: int | ir.SymbolicDim | str,
    ) -> None:
        """Record that two symbolic dimension expressions are equal.

        The pair is stored as strings and later resolved by the engine's
        anchor/constraint pass, which renames engine-anonymous ``_dN`` symbols
        to the user-visible names on the other side of the equality.  Ops may
        call this directly (e.g. MatMul contracting dimensions) to relate the
        symbols they produce.

        Concrete-int operands and trivial ``a == a`` pairs are ignored.
        """
        a_str = _dim_expr_string(a)
        b_str = _dim_expr_string(b)
        if a_str is None or b_str is None or a_str == b_str:
            return
        pair = (a_str, b_str)
        if pair not in self._symbolic_equalities and (b_str, a_str) not in (
            self._symbolic_equalities
        ):
            self._symbolic_equalities.append(pair)

    def add_upper_bound(
        self,
        lhs: int | ir.SymbolicDim | str,
        rhs: int | ir.SymbolicDim | str,
    ) -> None:
        """Record an upper-bound constraint ``lhs <= rhs`` for a symbolic dim."""
        lhs_str = _dim_expr_string(lhs)
        rhs_str = _dim_expr_string(rhs)
        if lhs_str is None or rhs_str is None or lhs_str == rhs_str:
            return
        pair = (lhs_str, rhs_str)
        if pair not in self._symbolic_upper_bounds:
            self._symbolic_upper_bounds.append(pair)

    @property
    def symbolic_equalities(self) -> Sequence[tuple[str, str]]:
        """All recorded symbolic-dimension equality constraints."""
        return self._symbolic_equalities

    @property
    def symbolic_upper_bounds(self) -> Sequence[tuple[str, str]]:
        """All recorded symbolic-dimension upper-bound constraints."""
        return self._symbolic_upper_bounds

    def name_anonymous_dims_in_shape(self, shape: ir.Shape) -> ir.Shape:
        """Return *shape* with every anonymous (``None``) dim given a unique name.

        A ``dim`` carrying neither ``dim_value`` nor ``dim_param`` is legal ONNX
        and is represented by ``onnx_ir`` as ``ir.SymbolicDim(None)``.  Such
        shapes may legitimately appear on values of an input model, but the
        engine requires every unknown dim to be uniquely named so that
        downstream inference can relate dimensions.  Use this to normalize a
        shape coming from outside the engine before handing it to
        :meth:`set_shape`.

        Each anonymous dim gets its **own** fresh name, so unrelated unknown
        dimensions are never unified.

        Args:
            shape: The shape to normalize.

        Returns:
            *shape* itself when it has no anonymous dims, else a new
            :class:`ir.Shape`.
        """
        new_dims: list[int | ir.SymbolicDim] = []
        changed = False
        for dim in shape.dims:
            if isinstance(dim, ir.SymbolicDim) and dim.value is None:
                new_dims.append(self.new_symbolic_dim())
                changed = True
            else:
                new_dims.append(dim)

        if not changed:
            return shape
        return ir.Shape(new_dims)

    def name_anonymous_dims(self, value: ir.Value) -> bool:
        """Replace anonymous (``None``) symbolic dims on *value* with unique names.

        This mutates the value's shape in-place.  It is a no-op when the value
        has no shape or all dims are already named/concrete.

        Returns:
            ``True`` if any dim was renamed.
        """
        self._remember_value(value)
        shape = value.shape
        if shape is None:
            return False

        named = self.name_anonymous_dims_in_shape(shape)
        if named is shape:
            return False

        value.shape = named
        return True

    def record_error(self, node: ir.Node, message: str) -> None:
        """Record a shape inference error for a node.

        The error is raised immediately unless the merge policy is ``"skip"``,
        in which case it is only logged and appended to :attr:`errors`.

        Args:
            node: The node that caused the error.
            message: Human-readable description of the problem.

        Raises:
            ShapeInferenceError: If the merge policy is not ``"skip"``.
        """
        error = ShapeInferenceError(
            node_name=node.name,
            op_type=node.op_type,
            domain=node.domain,
            message=message,
        )
        self._errors.append(error)
        if self.policy == "skip":
            logger.warning("Shape inference error: %s", error)
            return
        raise error

    @property
    def errors(self) -> Sequence[ShapeInferenceError]:
        """All errors recorded during shape inference."""
        return self._errors

    @staticmethod
    def _check_no_anonymous_dims(shape: ir.Shape) -> None:
        """Raise if *shape* contains any anonymous (``None``) symbolic dims.

        All unknown dimensions must be given a unique name via
        :meth:`new_symbolic_dim` so that downstream inference can establish
        relationships between dimensions.
        """
        for i, dim in enumerate(shape.dims):
            if isinstance(dim, ir.SymbolicDim) and dim.value is None:
                raise ValueError(
                    f"Shape dim {i} is an anonymous SymbolicDim(None). "
                    "Use ctx.new_symbolic_dim() to create a uniquely named dim."
                )

    def set_shape(self, value: ir.Value, shape: ir.Shape) -> bool:
        """Set the shape of a value according to the merge policy.

        Args:
            value: The value to set the shape on.
            shape: The inferred shape.

        Returns:
            True if the shape was updated, False otherwise.

        Raises:
            ValueError: If policy is STRICT and shapes conflict, or if
                the shape contains anonymous (None) symbolic dims.
        """
        self._remember_value(value)
        self._check_no_anonymous_dims(shape)

        existing = value.shape

        if existing is None:
            value.shape = shape
            return True

        if self.policy == "skip":
            return False

        if self.policy == "override":
            value.shape = shape
            return True

        if self.policy == "strict":
            # Check for conflicts
            if existing.rank() != shape.rank():
                raise ValueError(
                    f"Shape rank mismatch for {value.name}: "
                    f"existing {existing.rank()} vs inferred {shape.rank()}"
                )
            for i, (e_dim, i_dim) in enumerate(zip(existing.dims, shape.dims)):
                if _dims_conflict(e_dim, i_dim):
                    raise ValueError(
                        f"Shape conflict for {value.name} at dim {i}: "
                        f"existing {e_dim} vs inferred {i_dim}"
                    )
            # No conflicts, merge by taking more specific
            return self._refine_shape(value, existing, shape)

        # "refine" policy
        return self._refine_shape(value, existing, shape)

    def _refine_shape(self, value: ir.Value, existing: ir.Shape, inferred: ir.Shape) -> bool:
        """Refine existing shape with inferred shape, keeping more specific dims."""
        if existing.rank() != inferred.rank():
            # Can't refine if ranks differ; keep existing
            return False

        modified = False
        new_dims: list[int | ir.SymbolicDim] = []

        for e_dim, i_dim in zip(existing.dims, inferred.dims):
            # The existing dim may be a user-declared *anchor* (e.g. a graph
            # output or value_info name).  When inference produced a different
            # symbolic expression, record an equality so the anchor/constraint
            # pass can adopt the declared name everywhere.
            self._maybe_record_anchor_equality(e_dim, i_dim)
            if _is_more_specific(i_dim, e_dim):
                new_dims.append(i_dim)
                modified = True
            else:
                new_dims.append(e_dim)

        if modified:
            value.shape = ir.Shape(new_dims)

        return modified

    def _maybe_record_anchor_equality(
        self,
        existing_dim: int | ir.SymbolicDim,
        inferred_dim: int | ir.SymbolicDim,
    ) -> None:
        """Record an equality when a declared anchor dim meets a different symbol.

        Only fires when the *existing* dim carries a user-visible name (i.e. it
        is not concrete, not unknown, and not one this context itself minted)
        and the inferred dim is a different symbolic expression.  This is the
        hook that turns declared output / value_info names into rename
        constraints for the engine's anchor pass.
        """
        if not isinstance(existing_dim, ir.SymbolicDim) or existing_dim.value is None:
            return
        if not isinstance(inferred_dim, ir.SymbolicDim) or inferred_dim.value is None:
            return
        if existing_dim.value == inferred_dim.value:
            return
        # The anchor side must contain at least one user-provided symbol;
        # otherwise this is internal-vs-internal noise not worth relating.
        anchor_expr = _symbolic_shapes.dim_to_expr(existing_dim)
        if anchor_expr is None or all(
            self.is_generated_symbol(s.name) for s in anchor_expr.free_symbols
        ):
            return
        self.add_symbolic_equality(inferred_dim.value, existing_dim.value)

    def set_dtype(self, value: ir.Value, dtype: ir.DataType) -> bool:
        """Set the dtype of a value according to the merge policy.

        Args:
            value: The value to set the dtype on.
            dtype: The inferred dtype.

        Returns:
            True if the dtype was updated, False otherwise.

        Raises:
            ValueError: If policy is STRICT and dtypes conflict.
        """
        self._remember_value(value)
        existing = value.dtype

        if existing is None:
            value.dtype = dtype
            return True

        if self.policy == "skip":
            return False

        if self.policy == "override":
            value.dtype = dtype
            return True

        if self.policy == "strict":
            if existing != dtype:
                raise ValueError(
                    f"Dtype conflict for {value.name}: existing {existing} vs inferred {dtype}"
                )
            return False

        # "refine" policy - only set if not already set (existing is not None here)
        return False

    def set_type(self, value: ir.Value, type_: ir.TypeProtocol) -> bool:
        """Set the full type of a value according to the merge policy.

        Use this for non-tensor types like :class:`ir.SequenceType` and
        :class:`ir.OptionalType`, where :meth:`set_shape_and_dtype` is not
        appropriate.

        Args:
            value: The value to update.
            type_: The inferred type.

        Returns:
            True if the type was updated, False otherwise.

        Raises:
            ValueError: If policy is ``"strict"`` and types conflict.
        """
        self._remember_value(value)
        existing = value.type

        if existing is None:
            value.type = type_
            return True

        if self.policy == "skip":
            return False

        if self.policy == "override":
            value.type = type_
            return True

        if self.policy == "strict":
            if type(existing) is not type(type_):
                raise ValueError(
                    f"Type kind mismatch for {value.name}: "
                    f"existing {type(existing).__name__} vs inferred {type(type_).__name__}"
                )
            if existing != type_:
                raise ValueError(
                    f"Type conflict for {value.name}: "
                    f"existing {existing!r} vs inferred {type_!r}"
                )
            return False

        # "refine" policy — only set if not already present
        return False

    def set_shape_and_dtype(
        self,
        value: ir.Value,
        shape: ir.Shape | None = None,
        dtype: ir.DataType | None = None,
    ) -> bool:
        """Set both shape and dtype of a value.

        Convenience method to set both at once.

        Args:
            value: The value to update.
            shape: The inferred shape (or None to skip).
            dtype: The inferred dtype (or None to skip).

        Returns:
            True if either shape or dtype was updated.
        """
        modified = False
        if shape is not None:
            modified = self.set_shape(value, shape) or modified
        if dtype is not None:
            modified = self.set_dtype(value, dtype) or modified
        return modified

    # --- Partial data propagation ---

    def set_symbolic_value(
        self,
        value: ir.Value,
        data: list[int | ir.SymbolicDim],
    ) -> None:
        """Store symbolic element values for a value.

        This is used to track the known contents of 1-D integer tensors
        (e.g., shape tensors) so that downstream ops like Reshape can read
        them even when the tensor is not a constant.

        When all elements are concrete integers, the value's ``const_value``
        is also set so that the tensor is available to downstream consumers
        that read constants directly.

        Args:
            value: The value to annotate.
            data: A list of known element values (int or SymbolicDim).
        """
        self._remember_value(value)
        # Invalidate only constants synthesized by this context. Model constants
        # and constants replaced by callers retain their original ownership.
        previous = self._propagated_constants.pop(value, None)
        if previous is not None and value.const_value is previous:
            value.const_value = None
        if len(data) > MAX_SYMBOLIC_ELEMENTS:
            self._symbolic_values.pop(value, None)
            value.metadata_props.pop(SYM_DATA_KEY, None)
            return
        self._symbolic_values[value] = data
        # Call it sym_data because it is always 1d list even for scalars
        value.metadata_props[SYM_DATA_KEY] = json.dumps(
            [x if isinstance(x, int) else str(x) for x in data]
        )

        # When fully concrete, also store as a constant tensor
        if value.shape is None:
            logger.debug("Cannot set const_value for %s since shape is unknown", value.name)
            return
        if (
            len(value.shape) <= 1
            and all(isinstance(d, int) for d in data)
            and value.const_value is None
        ):
            if value.dtype is not None:
                dtype = value.dtype
            else:
                dtype = ir.DataType.INT64
            if len(value.shape) == 0 and data:
                data = data[0]
                logger.debug("Setting const_value for scalar %s to %s", value.name, data)
            else:
                logger.debug("Setting const_value for %s to %s", value.name, data)
            value.const_value = ir.tensor(data, dtype=dtype, name=value.name)
            self._propagated_constants[value] = value.const_value

    def clear_symbolic_value(self, value: ir.Value) -> None:
        """Forget propagated data without removing a caller-owned constant.

        Only a constant still owned by this context is cleared. In particular,
        a caller's replacement of an earlier propagated constant is preserved.

        Args:
            value: The value whose propagated contents should be invalidated.
        """
        self._remember_value(value)
        previous = self._propagated_constants.pop(value, None)
        if previous is not None and value.const_value is previous:
            value.const_value = None
        self._symbolic_values.pop(value, None)
        value.metadata_props.pop(SYM_DATA_KEY, None)

    def get_symbolic_value(
        self,
        value: ir.Value,
    ) -> list[int | ir.SymbolicDim] | None:
        """Retrieve symbolic element values for a value.

        Checks the context's internal map first.  If not set, falls back
        to reading a constant tensor via ``ir.convenience.get_const_tensor()``
        so that initializers and Constant outputs participate in propagation.

        Args:
            value: The value to query.

        Returns:
            A list of ``int | ir.SymbolicDim``, or ``None`` if unavailable.
        """
        sym_val = self._symbolic_values.get(value)
        if sym_val is not None:
            return sym_val

        # Fall back to constant tensor (only for 0d/1d integer types used in
        # shape computation — higher-rank tensors are data, not shape values)
        const = ir.convenience.get_const_tensor(value)
        if (
            const is not None
            and len(const.shape) <= 1
            and const.size <= MAX_SYMBOLIC_ELEMENTS
            and value.dtype
            in (
                ir.DataType.INT64,
                ir.DataType.INT32,
                ir.DataType.INT16,
                ir.DataType.INT8,
                ir.DataType.UINT64,
                ir.DataType.UINT32,
                ir.DataType.UINT16,
                ir.DataType.UINT8,
            )
        ):
            return [int(x) for x in const.numpy().flatten()]
        return None
