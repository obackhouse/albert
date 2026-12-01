"""Node filters for chemistry-specific algebra transformations."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from albert._core import Add, Expression, Tensor, canonicalize

if TYPE_CHECKING:
    from collections.abc import Mapping

    from albert._core import Node
    from albert.metadata import Metadata


def expand_antisymmetrized_eris(
    node: Node,
    *,
    transform_like: Mapping[str, str] | None = None,
) -> Node:
    """Expand an antisymmetrized ERI in terms of ordinary ERIs.

    In physicists' notation, ``v_a[i, j, k, l]`` is
    ``v[i, j, k, l] - v[i, j, l, k]``. Keeping this as a node filter makes
    the expansion available to other chemistry passes as well as
    :func:`albert.chemistry.spin.spin_integrate`.
    """
    if not isinstance(node, Tensor):
        return node
    symbol = node.symbol if transform_like is None else transform_like.get(node.symbol, node.symbol)
    if symbol != "v_a":
        return node
    if node.rank != 4:
        raise ValueError(f"antisymmetrized ERI tensor {node.symbol!r} must have rank 4")
    i, j, k, l = node.indices
    direct = Tensor("v", [i, j, k, l])
    exchange = Tensor("v", [i, j, l, k])
    return Add([direct, -exchange])


@overload
def density_fit(node: Node, *, metadata: Metadata) -> Node: ...


@overload
def density_fit(node: Expression, *, metadata: Metadata) -> Expression: ...


def density_fit(node: Node | Expression, *, metadata: Metadata) -> Node | Expression:
    """Replace ordinary four-index ERIs with density-fitted three-index factors.

    Args:
        node: An algebra node or an equation to transform.
        metadata: Index-space metadata used to canonicalize auxiliary indices.

    Returns:
        The transformed node or expression. For an expression, the LHS supplies the external index order during
        canonicalization.
    """
    rhs = node.rhs if isinstance(node, Expression) else node
    used_indices = {
        index
        for tensor in rhs.search(lambda child: isinstance(child, Tensor))
        if isinstance(tensor, Tensor)
        for index in tensor.indices
    }
    if isinstance(node, Expression):
        used_indices.update(node.lhs.indices)
    next_auxiliary = 0
    changed = False

    def replace_eri(candidate: Node) -> Node:
        nonlocal changed, next_auxiliary
        if not isinstance(candidate, Tensor) or candidate.symbol != "v":
            return candidate
        if candidate.rank != 4:
            raise ValueError(f"ordinary ERI tensor {candidate.symbol!r} must have rank 4")
        i, j, k, l = candidate.indices
        auxiliary = f"__internal_x_{next_auxiliary}__"
        while auxiliary in used_indices:
            next_auxiliary += 1
            auxiliary = f"__internal_x_{next_auxiliary}__"
        next_auxiliary += 1
        used_indices.add(auxiliary)
        changed = True
        return Tensor("v_df", [auxiliary, i, k]) * Tensor("v_df", [auxiliary, j, l])

    transformed_rhs = rhs.apply(replace_eri)
    if not changed:
        return node
    transformed = Expression(node.lhs, transformed_rhs) if isinstance(node, Expression) else transformed_rhs
    return canonicalize(transformed, metadata)
