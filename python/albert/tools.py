"""Tools."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, overload

from albert._core import (
    Add,
    CostEstimate,
    Mul,
    Scalar,
    Tensor,
    estimate_cost,
    expand,
    flatten,
    scaling_exponent,
    simplify,
    topological_sort,
)
from albert.options import ScalingLimits, ScalingMetric

if TYPE_CHECKING:
    from collections.abc import Collection
    from typing import Any

    from albert._core import Expression, Node
    from albert.metadata import Metadata
    from albert.options import CostModel


@overload
def cost_report(
    expressions: list[Expression],
    *,
    metadata: Metadata,
    cost_model: None = None,
    scaling_limits: None = None,
) -> tuple[None, None]: ...
@overload
def cost_report(
    expressions: list[Expression],
    *,
    metadata: Metadata,
    cost_model: None = None,
    scaling_limits: ScalingLimits | None = None,
) -> tuple[None, ScalingLimits | None]: ...
@overload
def cost_report(
    expressions: list[Expression],
    *,
    metadata: Metadata,
    cost_model: CostModel | None = None,
    scaling_limits: None = None,
) -> tuple[CostEstimate | None, None]: ...
@overload
def cost_report(
    expressions: list[Expression],
    *,
    metadata: Metadata,
    cost_model: CostModel,
    scaling_limits: ScalingLimits,
) -> tuple[CostEstimate, ScalingLimits]: ...


def cost_report(
    expressions: list[Expression],
    *,
    metadata: Metadata,
    cost_model: CostModel | None = None,
    scaling_limits: ScalingLimits | None = None,
) -> tuple[CostEstimate | None, ScalingLimits | None]:
    """Get a cost report for a list of expressions.

    Args:
        expressions: List of expressions to analyze.
        metadata: The tensor metadata.
        cost_model: The cost model for estimating costs. Note that :attr:`CostModel.apply_cost_factors`
            is honoured and should be suppressed if not desired. Set to ``None`` if no cost model is
            provided.
        scaling_limits: The scaling limits used for the CSE. This is used to determine which spaces
            to report scaling for. Set to ``None`` if no scaling limits are provided.

    Returns:
        The total cost estimate and the observed maximum scaling limits.
    """
    if cost_model is not None:
        costs = [estimate_cost(expr.rhs, metadata=metadata, cost_model=cost_model) for expr in expressions]
        total_cost = CostEstimate(
            **{
                name: sum(getattr(cost, name) for cost in costs)
                for name in ("multiplications", "additions", "reads", "writes", "total")
            }
        )
    else:
        total_cost = None

    if scaling_limits is not None:
        max_scaling = ScalingLimits(
            **{
                which: {
                    space: max(
                        scaling_exponent(expr.rhs, space, ScalingMetric(which), metadata) for expr in expressions
                    )
                    for space in getattr(scaling_limits, which)
                }
                for which in ("time", "memory")
            }
        )
    else:
        max_scaling = None

    return total_cost, max_scaling


def cost_report_json(
    expressions: list[Expression],
    *,
    metadata: Metadata,
    cost_model: CostModel | None = None,
    scaling_limits: ScalingLimits | None = None,
) -> dict[str, Any]:
    """Get a cost report for a list of expressions as a JSON-serializable dictionary.

    Args:
        expressions: List of expressions to analyze.
        metadata: The tensor metadata.
        cost_model: The cost model for estimating costs. Note that :attr:`CostModel.apply_cost_factors`
            is honoured and should be suppressed if not desired. Set to ``None`` if no cost model is
            provided.
        scaling_limits: The scaling limits used for the CSE. This is used to determine which spaces
            to report scaling for. Set to ``None`` if no scaling limits are provided.

    Returns:
        A dictionary containing the total cost estimate and the observed maximum scaling limits.
    """
    total_cost, max_scaling = cost_report(
        expressions, metadata=metadata, cost_model=cost_model, scaling_limits=scaling_limits
    )
    report: dict[str, Any] = {}
    if total_cost is not None:
        report["cost"] = {
            "total": total_cost.total,
            "multiplications": total_cost.multiplications,
            "additions": total_cost.additions,
            "reads": total_cost.reads,
            "writes": total_cost.writes,
        }
    if max_scaling is not None:
        report["scaling"] = {
            which: {space: exponent for space, exponent in getattr(max_scaling, which).items()}
            for which in ("time", "memory")
        }
    return report


def split_by_dependencies(
    expressions: list[Expression],
    dependency_symbols: Collection[str],
    *,
    metadata: Metadata,
    cost_model: CostModel | None = None,
) -> tuple[list[Expression], list[Expression]]:
    """Split equations into independent and dependent parts by tensor dependencies.

    Any equation whose RHS uses a tensor with a symbol in ``dependency_symbols``
    is dependent. This classification propagates through intermediate definitions:
    an equation that uses a dependent intermediate is also dependent. Equations
    whose LHS symbol is in ``dependency_symbols`` are iterative as well.

    Tensor definitions are matched by both symbol and spaces, so distinct arrays
    represented by the same symbol remain independent. When a cost model is
    supplied, independent expressions are lifted only when their estimated
    per-expression savings meet ``cost_model.minimum_lifting_benefit``. The
    iteration estimate is the maximum configured cost factor. Both returned
    lists are in dependency order.

    Args:
        expressions: Equations to split.
        dependency_symbols: Tensor symbols that identify iterative dependencies,
        whose dependencies should mark equations as dependent.
        metadata: Metadata used to resolve tensor indices to spaces.
        cost_model: Optional model used to estimate whether lifting independent
            expressions saves enough work across the configured iterations.

    Returns:
        A pair ``(independent, dependent)`` of equations, each in dependency order.
    """
    if isinstance(dependency_symbols, str):
        raise TypeError("dependency_symbols must be a collection of tensor symbols, not a string")
    symbols = set(dependency_symbols)
    if any(not isinstance(symbol, str) for symbol in symbols):
        raise TypeError("dependency_symbols must contain only strings")

    index_spaces = {index: space for space, indices in metadata.indices.items() for index in indices}

    def tensor_key(tensor: Tensor) -> tuple[str, tuple[str, ...]]:
        try:
            spaces = tuple(index_spaces[index] for index in tensor.indices)
        except KeyError as error:
            raise ValueError(f"index {error.args[0]!r} does not belong to a metadata space") from error
        return tensor.symbol, spaces

    def tensor_nodes(node: Node) -> list[Tensor]:
        if isinstance(node, Tensor):
            return [node]
        tensors: list[Tensor] = []
        for child in node.children:
            tensors.extend(tensor_nodes(child))
        return tensors

    ordered = topological_sort(expressions, metadata)

    forced_dependent: set[tuple[str, tuple[str, ...]]] = set()
    if cost_model is not None and cost_model.minimum_lifting_benefit > 0.0:
        # Cost factors encode how many times each iterative output is evaluated.
        # Strip them from the per-expression estimate because their maximum is
        # applied explicitly as the iteration count below.
        per_iteration_model = replace(cost_model, cost_factors={}, apply_cost_factors=False)
        expression_costs = {
            tensor_key(expression.lhs): estimate_cost(
                expression.rhs,
                metadata=metadata,
                cost_model=per_iteration_model,
            ).total
            for expression in ordered
        }
        expected_iterations = cost_model.expected_iterations
        total_iterative_cost = expected_iterations * sum(expression_costs.values())
        if total_iterative_cost > 0.0:
            initially_independent: set[tuple[str, tuple[str, ...]]] = set()
            for expression in ordered:
                rhs_tensors = tensor_nodes(expression.rhs)
                is_dependent = expression.lhs.symbol in symbols or any(
                    tensor.symbol in symbols or tensor_key(tensor) in initially_independent for tensor in rhs_tensors
                )
                if not is_dependent:
                    initially_independent.add(tensor_key(expression.lhs))

            for expression in reversed(ordered):
                key = tensor_key(expression.lhs)
                if key not in initially_independent:
                    continue
                benefit = (expected_iterations - 1) * expression_costs[key] / total_iterative_cost
                if benefit < cost_model.minimum_lifting_benefit:
                    forced_dependent.add(key)

    dependent_definitions: set[tuple[str, tuple[str, ...]]] = set()
    independent: list[Expression] = []
    dependent: list[Expression] = []
    for expression in ordered:
        rhs_tensors = tensor_nodes(expression.rhs)
        is_dependent = (
            tensor_key(expression.lhs) in forced_dependent
            or expression.lhs.symbol in symbols
            or any(tensor.symbol in symbols or tensor_key(tensor) in dependent_definitions for tensor in rhs_tensors)
        )
        if is_dependent:
            dependent.append(expression)
            dependent_definitions.add(tensor_key(expression.lhs))
        else:
            independent.append(expression)
    return independent, dependent


def get_intermediate_output_keys(
    producers: list[Expression],
    consumers: list[Expression],
    *,
    metadata: Metadata,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Get producer tensor keys that are used by downstream expressions.

    Tensor definitions are matched by both symbol and spaces, so distinct arrays
    represented by the same symbol remain independent. The returned keys follow
    the producer order.

    Args:
        producers: Expressions that compute candidate intermediate tensors.
        consumers: Downstream expressions that use some of those intermediates.
        metadata: Metadata used to resolve tensor indices to spaces.

    Returns:
        Keys for producer tensors consumed by at least one downstream expression.
    """
    index_spaces = {index: space for space, indices in metadata.indices.items() for index in indices}

    def tensor_key(tensor: Tensor) -> tuple[str, tuple[str, ...]]:
        try:
            spaces = tuple(index_spaces[index] for index in tensor.indices)
        except KeyError as error:
            raise ValueError(f"index {error.args[0]!r} does not belong to a metadata space") from error
        return tensor.symbol, spaces

    consumer_inputs = {
        tensor_key(tensor)  # type: ignore[arg-type]
        for expression in consumers
        for tensor in expression.rhs.search(lambda node: isinstance(node, Tensor))
    }
    return tuple(
        tensor_key(expression.lhs) for expression in producers if tensor_key(expression.lhs) in consumer_inputs
    )


def _validate_external_index_pairs(node: Node, index_pairs: list[tuple[str, str]], operation: str) -> None:
    external_indices = set(node.external_indices)
    for pair in index_pairs:
        if len(pair) != 2:
            raise ValueError(f"each {operation} index pair must contain exactly two indices")
        first, second = pair
        if not isinstance(first, str) or not isinstance(second, str):
            raise TypeError(f"{operation} indices must be strings")
        if first == second:
            raise ValueError(f"{operation} index pairs must contain two distinct indices, got {pair!r}")
        for index in pair:
            if index not in external_indices:
                raise ValueError(
                    f"{operation} index {index!r} is not external to the node; "
                    f"external indices are {node.external_indices!r}"
                )


def _space_of_index(index: str, metadata: Metadata) -> str:
    for space, indices in metadata.indices.items():
        if index in indices:
            return space
    raise ValueError(f"diagonal index {index!r} does not belong to a metadata space")


def _fresh_space_index(space: str, metadata: Metadata, used_indices: set[str]) -> str:
    index = next((candidate for candidate in metadata.indices[space] if candidate not in used_indices), None)
    if index is None:
        raise ValueError(f"no unused index is available in space {space!r} for operator diagonal extraction")
    used_indices.add(index)
    return index


def _operator_diagonal_term(
    term: Node,
    output: Tensor,
    vector_symbols: list[str],
    output_spaces: tuple[str, ...],
    *,
    metadata: Metadata,
    used_indices: set[str],
) -> list[Node]:
    factors = term.children if isinstance(term, Mul) else [term]
    vectors = [factor for factor in factors if isinstance(factor, Tensor) and factor.symbol in vector_symbols]
    if not vectors:
        return []
    if len(vectors) > 1:
        raise ValueError("operator diagonal requires an expression linear in its vector symbols")
    vector = vectors[0]
    if vector.rank != output.rank:
        return []
    external_indices = set(term.external_indices)
    row_replacements = {
        index: _fresh_space_index(_space_of_index(index, metadata), metadata, used_indices)
        for index in output.indices
        if index in external_indices
    }
    if len(row_replacements) != output.rank:
        raise ValueError("operator diagonal requires every output index to be external to each RHS term")
    renamed_factors = [
        factor.map_indices(
            {index: replacement for index, replacement in row_replacements.items() if index in factor.external_indices}
        )
        for factor in factors
    ]
    renamed_vector = renamed_factors[factors.index(vector)]
    if not isinstance(renamed_vector, Tensor):
        raise TypeError("mapped vector factor must remain a tensor")
    coefficient_factors = [factor for i, factor in enumerate(renamed_factors) if i != factors.index(vector)]
    if not coefficient_factors:
        base_coefficient: Node = Scalar(1.0)
    elif len(coefficient_factors) == 1:
        base_coefficient = coefficient_factors[0]
    else:
        base_coefficient = Mul(coefficient_factors)

    return _operator_diagonal_variants(
        renamed_vector,
        output,
        tuple(row_replacements[index] for index in output.indices),
        output_spaces,
        base_coefficient,
        metadata=metadata,
    )


def _operator_diagonal_variants(
    vector: Tensor,
    output: Tensor,
    row_indices: tuple[str, ...],
    output_spaces: tuple[str, ...],
    base_coefficient: Node,
    *,
    metadata: Metadata,
) -> list[Node]:
    variants: dict[tuple[str, ...], int] = {tuple(vector.indices): 1}
    seen_symmetries = {(tuple(range(vector.rank)), 1)}
    for symmetry in metadata.symmetries.get(vector.symbol, []):
        if len(symmetry.permutation) != vector.rank:
            raise ValueError(
                f"symmetry for vector tensor {vector.symbol!r} has rank {len(symmetry.permutation)}, "
                f"expected {vector.rank}"
            )
        indices = tuple(vector.indices[position] for position in symmetry.permutation)
        operation = (tuple(symmetry.permutation), int(symmetry.phase.value))
        if operation not in seen_symmetries:
            variants[indices] = variants.get(indices, 0) + int(symmetry.phase.value)
            seen_symmetries.add(operation)

    results: list[Node] = []
    for vector_indices, phase in variants.items():
        if phase == 0:
            continue
        vector_spaces = tuple(_space_of_index(index, metadata) for index in vector_indices)
        if vector_spaces != output_spaces:
            continue
        results.append(
            _operator_diagonal_variant(
                vector_indices,
                output,
                row_indices,
                output_spaces,
                base_coefficient=base_coefficient,
                phase=phase,
            )
        )
    return results


def _operator_diagonal_variant(
    vector_indices: tuple[str, ...],
    output: Tensor,
    row_indices: tuple[str, ...],
    output_spaces: tuple[str, ...],
    *,
    base_coefficient: Node,
    phase: int,
) -> Node:
    selectors = [
        Tensor("δ", [output_index, row_index, vector_index])
        for output_index, row_index, vector_index in zip(output.indices, row_indices, vector_indices, strict=True)
    ]
    coefficient = base_coefficient
    if phase != 1:
        coefficient = Mul([Scalar(float(phase)), coefficient])
    return Mul([coefficient, *selectors])


def operator_diagonal(expression: Expression, vector_symbols: list[str], *, metadata: Metadata) -> Node:
    """Extract a linear operator's diagonal by eliminating its trial-vector tensor.

    Each listed vector tensor on the RHS is removed and replaced by equality tensors that tie
    its input coordinates to the output coordinates. The LHS symbol may name a residual rather
    than the trial vector. Rank and index spaces select the matching diagonal block. Declared
    vector symmetries are expanded so every stored tensor entry representing the same
    independent coordinate contributes with its phase.

    Args:
        expression: One output equation, such as ``r_i = A_ij r_j``.
        vector_symbols: Symbols that represent trial-vector blocks in the RHS.
        metadata: Tensor metadata used to check spaces and allocate fresh dummy indices.

    Returns:
        A node for the diagonal tensor, with the same external indices as the equation's LHS.
    """
    if not vector_symbols or any(not isinstance(symbol, str) or not symbol for symbol in vector_symbols):
        raise ValueError("vector_symbols must contain non-empty tensor symbols")
    if len(set(vector_symbols)) != len(vector_symbols):
        raise ValueError("vector_symbols must not contain duplicates")
    output = expression.lhs

    output_spaces = tuple(_space_of_index(index, metadata) for index in output.indices)
    used_indices: set[str] = set()
    for tensor in expression.rhs.search(lambda child: isinstance(child, Tensor)):
        if isinstance(tensor, Tensor):
            used_indices.update(tensor.indices)
    used_indices.update(output.indices)

    expanded = flatten(expand(expression.rhs))
    terms = expanded.children if isinstance(expanded, Add) else [expanded]
    diagonal_terms = []
    for term in terms:
        diagonal_terms.extend(
            _operator_diagonal_term(
                term,
                output,
                vector_symbols,
                output_spaces,
                metadata=metadata,
                used_indices=used_indices.copy(),
            )
        )

    if not diagonal_terms:
        return Scalar(0.0)
    return simplify(flatten(Add(diagonal_terms)))


def diagonal(node: Node, index_pairs: list[tuple[str, str]], *, metadata: Metadata) -> Node:
    """Extract diagonals with explicit three-index equality tensors.

    Args:
        node: The expression to diagonalize.
        index_pairs: Pairs of external indices to diagonalize, in output-index order.
        metadata: Tensor metadata used to find fresh dummy indices in the same spaces.

    Returns:
        The diagonal expression. Each pair ``(i, j)`` produces an output index ``i``,
        contracts the original axes through a three-index equality tensor, and removes ``j``.
    """
    _validate_external_index_pairs(node, index_pairs, "diagonal")
    if not index_pairs:
        return node

    used_indices: set[str] = set()
    for child in node.search(lambda child: isinstance(child, Tensor)):
        if isinstance(child, Tensor):
            used_indices.update(child.indices)
    replacements: dict[str, str] = {}
    deltas: list[Tensor] = []
    paired_indices: set[str] = set()
    for first, second in index_pairs:
        if first in paired_indices or second in paired_indices:
            raise ValueError(f"diagonal index pairs must be disjoint, got {index_pairs!r}")
        paired_indices.update((first, second))

        first_space = next((space for space, indices in metadata.indices.items() if first in indices), None)
        second_space = next((space for space, indices in metadata.indices.items() if second in indices), None)
        if first_space is None:
            raise ValueError(f"diagonal index {first!r} does not belong to a metadata space")
        if second_space is None:
            raise ValueError(f"diagonal index {second!r} does not belong to a metadata space")
        if first_space != second_space:
            raise ValueError(f"diagonal indices {first!r} and {second!r} must belong to the same space")

        dummy = next((index for index in metadata.indices[first_space] if index not in used_indices), None)
        if dummy is None:
            raise ValueError(f"no unused index is available in space {first_space!r} for diagonal extraction")
        used_indices.add(dummy)
        # Keep `first` free in the copy tensor; sum the original pair over `second` and `dummy`.
        replacements[first] = second
        replacements[second] = dummy
        deltas.append(Tensor("δ", [first, second, dummy]))

    return Mul([node.map_indices(replacements), *deltas])


def trace(node: Node, index_pairs: list[tuple[str, str]]) -> Node:
    """Trace over pairs of external indices by identifying each second index with the first.

    Args:
        node: The expression to trace.
        index_pairs: Pairs of external indices to identify, in ``(first, second)`` order.

    Returns:
        The node with each second index replaced by its paired first index.
    """
    _validate_external_index_pairs(node, index_pairs, "trace")
    if not index_pairs:
        return node
    mapping: dict[str, str] = {}
    for first, second in index_pairs:
        if second in mapping and mapping[second] != first:
            raise ValueError(f"trace index {second!r} cannot be mapped to both {mapping[second]!r} and {first!r}")
        mapping[second] = first
    return node.map_indices(mapping)


def next_unused_index(node: Node, space: str, *, metadata: Metadata, skip: int = 0) -> str:
    """Get the next unused index in a given space for a node.

    Args:
        node: The node to check for used indices.
        space: The space to check for unused indices.
        metadata: The tensor metadata.
        skip: The number of unused indices to skip before returning one.

    Returns:
        The next unused index in the given space.
    """
    used_indices = set()
    for tensor in node.search(lambda n: isinstance(n, Tensor)):
        used_indices.update(tensor.external_indices)
    for index in metadata.indices[space]:
        if index not in used_indices:
            if skip == 0:
                return index
            skip -= 1
    raise ValueError(f"no available indices in space {space}")
