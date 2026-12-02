import numpy as np
import pytest

from albert import (
    Add,
    CostModel,
    Expression,
    Metadata,
    Mul,
    PathRequest,
    PathRequests,
    Permutation,
    Scalar,
    ScalingLimits,
    Tensor,
    canonical_key,
    canonicalize,
    collect,
    common_subexpression_elimination,
    evaluate_expression,
    expand,
    substitute_expressions,
)

CSE_OPTION_SETS = [
    pytest.param(
        {
            "intermediate_format": "__im{}__",
            "max_path_samples": 19,
            "max_bicliques": 8,
            "exhaustive_limit": 4,
        },
        id="defaults",
    ),
    pytest.param(
        {
            "intermediate_format": "__tmp{}__",
            "max_path_samples": 1,
            "max_bicliques": 1,
            "exhaustive_limit": 2,
        },
        id="small-search",
    ),
    pytest.param(
        {
            "intermediate_format": "__shared{}__",
            "max_path_samples": 32,
            "max_bicliques": 16,
            "exhaustive_limit": 5,
        },
        id="wide-search",
    ),
    pytest.param(
        {
            "intermediate_format": "__im{}__",
            "max_path_samples": 19,
            "max_bicliques": 8,
            "exhaustive_limit": 4,
            "scaling_limits": ScalingLimits(),
        },
        id="empty-scaling-limits",
    ),
]


def metadata() -> Metadata:
    return Metadata(
        indices={"I": ["i"], "J": ["j"], "K": ["k"], "L": ["l"]},
        sizes={"I": 20, "J": 20, "K": 20, "L": 20},
    )


def shared_sum(symbol: str) -> Expression:
    a = Tensor("A", ["i", "k"])
    b = Tensor("B", ["k", "j"])
    c = Tensor("C", ["j", "l"])
    d = Tensor("D", ["j", "l"])
    rhs = Add([Mul([a, b, c]), Mul([a, b, d])])
    return Expression(Tensor(symbol, ["i", "l"]), rhs)


def test_cse_reuses_contraction_equivalent_up_to_free_axis_permutation() -> None:
    metadata = Metadata(
        indices={"O": ["i", "j", "k", "l", "p", "q"]},
        sizes={"O": 4},
    )
    first = Mul(
        [
            Tensor("A", ["i", "p", "j", "q"]),
            Tensor("B", ["k", "q", "l", "p"]),
        ]
    )
    permuted = Mul(
        [
            Tensor("A", ["i", "p", "k", "q"]),
            Tensor("B", ["j", "q", "l", "p"]),
        ]
    )
    expression = Expression(
        Tensor("Y", ["i", "j", "k", "l"]),
        Add([first, permuted]),
    )

    optimized = common_subexpression_elimination([expression], metadata, intermediate_format="tmp{}")
    disabled = common_subexpression_elimination(
        [expression],
        metadata,
        intermediate_format="tmp{}",
        reuse_permuted_contractions=False,
    )

    assert len(optimized) == 2
    temporary, output = optimized
    assert temporary.lhs.symbol.startswith("tmp")
    references = output.rhs.search(lambda node: isinstance(node, Tensor))
    assert len(references) == 2
    assert all(reference.symbol == temporary.lhs.symbol for reference in references)
    assert references[0].indices != references[1].indices
    assert len(disabled) == 1

    rng = np.random.default_rng(123)
    arrays = {
        ("A", ("O", "O", "O", "O")): rng.normal(size=(4, 4, 4, 4)),
        ("B", ("O", "O", "O", "O")): rng.normal(size=(4, 4, 4, 4)),
    }
    expected = np.einsum("ipjq,kqlp->ijkl", arrays[("A", ("O",) * 4)], arrays[("B", ("O",) * 4)])
    expected += np.einsum("ipkq,jqlp->ijkl", arrays[("A", ("O",) * 4)], arrays[("B", ("O",) * 4)])
    actual = evaluate_expression(optimized, arrays, metadata)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
def test_cse_factors_a_shared_contraction_and_topologically_sorts(cse_options: dict) -> None:
    result = common_subexpression_elimination(
        [shared_sum("Y")],
        metadata(),
        cost_model=CostModel(multiply=1, add=0, read=0, write=0),
        **cse_options,
    )

    assert len(result) == 3
    positions = {expression.lhs.symbol: i for i, expression in enumerate(result)}
    output = next(expression for expression in result if expression.lhs.symbol == "Y")
    intermediate_symbols = set(positions) - {"Y"}
    output_symbols = {tensor.symbol for tensor in output.rhs.search(lambda node: isinstance(node, Tensor))}
    assert len(intermediate_symbols) == 2
    definitions = {expression.lhs.symbol: expression for expression in result}
    reachable = set(output_symbols)
    pending = list(output_symbols & intermediate_symbols)
    while pending:
        definition = definitions[pending.pop()]
        dependencies = {
            tensor.symbol for tensor in definition.rhs.search(lambda node: isinstance(node, Tensor))
        } & intermediate_symbols
        new_dependencies = dependencies - reachable
        reachable.update(new_dependencies)
        pending.extend(new_dependencies)
    assert intermediate_symbols <= reachable
    assert all(positions[symbol] < positions["Y"] for symbol in intermediate_symbols)

    def inline(node):
        def replace(item):
            if not isinstance(item, Tensor) or item.symbol not in definitions:
                return item
            definition = definitions[item.symbol]
            expanded = inline(definition.rhs)
            return expanded.map_indices(dict(zip(definition.lhs.indices, item.indices)))

        return node.apply(replace, predicate=lambda item: isinstance(item, Tensor))

    expected = collect(expand(shared_sum("Y").rhs))
    actual = collect(expand(inline(output.rhs)))
    assert canonical_key(canonicalize(actual, metadata())) == canonical_key(canonicalize(expected, metadata()))


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
def test_cse_round_trip_through_expression_substitution(cse_options: dict) -> None:
    inputs = [shared_sum("Y"), shared_sum("Z")]
    factored = common_subexpression_elimination(
        inputs,
        metadata(),
        cost_model=CostModel(multiply=1, add=0, read=0, write=0),
        **cse_options,
    )

    restored = substitute_expressions(factored, metadata())
    expected = {expression.lhs.symbol: expression for expression in inputs}
    actual = {expression.lhs.symbol: expression for expression in restored}

    assert actual.keys() == expected.keys()
    for symbol in expected:
        assert canonical_key(canonicalize(collect(expand(actual[symbol].rhs)), metadata())) == canonical_key(
            canonicalize(collect(expand(expected[symbol].rhs)), metadata())
        )


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
def test_cse_round_trip_maps_indices_across_space_aliases(cse_options: dict) -> None:
    meta = Metadata(
        indices={"I": ["i", "m"], "J": ["j"], "K": ["k", "q"], "L": ["l", "n"]},
        sizes={"I": 20, "J": 20, "K": 20, "L": 20},
    )
    first = shared_sum("Y")
    a = Tensor("A", ["m", "q"])
    b = Tensor("B", ["q", "j"])
    c = Tensor("C", ["j", "n"])
    d = Tensor("D", ["j", "n"])
    second = Expression(Tensor("Z", ["m", "n"]), Add([Mul([a, b, c]), Mul([a, b, d])]))
    inputs = [first, second]

    factored = common_subexpression_elimination(
        inputs,
        meta,
        cost_model=CostModel(multiply=1, add=0, read=0, write=0),
        **cse_options,
    )
    restored = substitute_expressions(factored, meta)
    expected = {expression.lhs.symbol: expression for expression in inputs}
    actual = {expression.lhs.symbol: expression for expression in restored}

    assert actual.keys() == expected.keys()
    for symbol in expected:
        assert canonical_key(canonicalize(collect(expand(actual[symbol].rhs)), meta)) == canonical_key(
            canonicalize(collect(expand(expected[symbol].rhs)), meta)
        )


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
@pytest.mark.parametrize(
    "path_requests",
    [
        PathRequests(
            bounds=(2,),
            requests=(PathRequest(greedy=2), PathRequest(branch=1, greedy=2, dynamic=True)),
        ),
        PathRequests(
            bounds=(2,),
            requests=(PathRequest(greedy=1), PathRequest(branch=1, greedy=1, dynamic=True)),
        ),
    ],
    ids=["greedy-2", "greedy-1"],
)
def test_cse_accepts_path_request_policy(cse_options: dict, path_requests: PathRequests) -> None:
    result = common_subexpression_elimination(
        [shared_sum("Y")],
        metadata(),
        cost_model=CostModel(multiply=1, add=0, read=0, write=0),
        path_requests=path_requests,
        **cse_options,
    )

    assert len(result) == 3


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
def test_cse_shares_generated_intermediates_across_outputs(cse_options: dict) -> None:
    result = common_subexpression_elimination(
        [shared_sum("Y"), shared_sum("Z")],
        metadata(),
        cost_model=CostModel(multiply=1, add=0, read=0, write=0),
        **cse_options,
    )

    assert len(result) == 4
    definitions = {expression.lhs.symbol: expression for expression in result}
    outputs = [definitions["Y"], definitions["Z"]]
    references = [
        {tensor.symbol for tensor in output.rhs.search(lambda node: isinstance(node, Tensor))} for output in outputs
    ]
    assert references[0] == references[1]
    assert len(references[0]) == 2
    assert references[0] & (definitions.keys() - {"Y", "Z"})


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
def test_cse_reuses_intermediates_with_renamed_internal_indices(cse_options: dict) -> None:
    meta = Metadata(
        indices={"I": ["i"], "J": ["j"], "K": ["k", "q"], "L": ["l"]},
        sizes={"I": 20, "J": 20, "K": 20, "L": 20},
    )
    first = shared_sum("Y")
    a = Tensor("A", ["i", "q"])
    b = Tensor("B", ["q", "j"])
    c = Tensor("C", ["j", "l"])
    d = Tensor("D", ["j", "l"])
    second = Expression(Tensor("Z", ["i", "l"]), Add([Mul([a, b, c]), Mul([a, b, d])]))

    result = common_subexpression_elimination([first, second], meta, **cse_options)
    intermediate_keys = [
        canonical_key(canonicalize(expression.rhs, meta))
        for expression in result
        if expression.lhs.symbol not in {"Y", "Z"}
    ]

    assert len(result) == 4
    assert len(intermediate_keys) == len(set(intermediate_keys))


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
def test_cse_advances_past_multiple_reserved_intermediate_names(cse_options: dict) -> None:
    expression = Expression(
        Tensor("Y", ["i", "l"]),
        Add(
            [
                Mul(
                    [
                        Tensor("__im5__", ["i", "k"]),
                        Tensor("__im6__", ["k", "j"]),
                        Tensor("C", ["j", "l"]),
                    ]
                ),
                Mul(
                    [
                        Tensor("__im5__", ["i", "k"]),
                        Tensor("__im6__", ["k", "j"]),
                        Tensor("D", ["j", "l"]),
                    ]
                ),
            ]
        ),
    )

    result = common_subexpression_elimination([expression], metadata(), **cse_options)
    symbols = [item.lhs.symbol for item in result]

    assert len(result) == 3
    assert len(symbols) == len(set(symbols))


@pytest.mark.parametrize("cse_options", CSE_OPTION_SETS)
def test_cse_cost_factors_are_opt_in_and_configurable(cse_options: dict) -> None:
    expression = shared_sum("Y")
    meta = Metadata(
        indices={"I": ["i"], "J": ["j"], "K": ["k"], "L": ["l"]},
        sizes={"I": 20, "J": 20, "K": 20, "L": 20},
    )
    cost_factors = {"A": 2, "B": 3, "C": 5, "D": 7}

    product = common_subexpression_elimination(
        [expression],
        meta,
        cost_model=CostModel(
            multiply=1,
            add=0,
            read=0,
            write=0,
            cost_factors=cost_factors,
            apply_cost_factors=True,
            cost_factor_aggregation="product",
        ),
        **cse_options,
    )
    maximum = common_subexpression_elimination(
        [expression],
        meta,
        cost_model=CostModel(
            multiply=1,
            add=0,
            read=0,
            write=0,
            cost_factors=cost_factors,
            apply_cost_factors=True,
            cost_factor_aggregation="maximum",
        ),
        **cse_options,
    )

    assert len(product) == len(maximum)
    assert len(product) > 1


def test_cse_shares_a_symmetric_intermediate_across_eom_blocks() -> None:
    meta = Metadata(
        indices={"O": ["i", "j"], "V": ["a", "b"]},
        sizes={"O": 20, "V": 20},
    )
    first = Expression(
        Tensor("Y", ["a", "b", "i", "j"]),
        Add(
            [
                Mul([Tensor("A", ["i"]), Tensor("B", ["j"]), Tensor("C", ["a", "b"])]),
                Mul([Tensor("A", ["j"]), Tensor("B", ["i"]), Tensor("C", ["a", "b"])]),
            ]
        ),
    )
    second = Expression(
        Tensor("Z", ["a", "b", "i", "j"]),
        Add(
            [
                Mul([Tensor("B", ["i"]), Tensor("A", ["j"]), Tensor("D", ["a", "b"])]),
                Mul([Tensor("B", ["j"]), Tensor("A", ["i"]), Tensor("D", ["a", "b"])]),
            ]
        ),
    )

    result = common_subexpression_elimination(
        [first, second],
        meta,
        cost_model=CostModel(multiply=1, add=0, read=0, write=0),
        intermediate_format="__sym{}__",
    )

    definitions = {expression.lhs.symbol: expression for expression in result}
    intermediates = set(definitions) - {"Y", "Z"}
    assert intermediates
    shared_symbol = definitions["Y"].rhs.children[0].symbol
    assert shared_symbol == definitions["Z"].rhs.children[0].symbol
    intermediate = definitions[shared_symbol]
    assert intermediate.lhs.indices == ["i", "j"]
    swapped = intermediate.rhs.map_indices({"i": "j", "j": "i"})
    assert canonical_key(canonicalize(collect(intermediate.rhs), meta)) == canonical_key(
        canonicalize(collect(swapped), meta)
    )


def test_cse_can_disable_intermediate_canonicalization() -> None:
    result = common_subexpression_elimination(
        [shared_sum("Y")],
        metadata(),
        cost_model=CostModel(multiply=1, add=0, read=0, write=0),
        canonicalize_intermediates=False,
    )

    assert len(result) == 3
    assert result[-1].lhs.symbol == "Y"


def test_cse_symmetry_inference_preserves_dummy_indices_during_canonicalization() -> None:
    metadata = Metadata(
        indices={"o": ["i", "j", "k", "l", "p", "m"], "v": ["a", "b"], "x": ["P"]},
        sizes={"o": 2, "v": 2, "x": 3},
        symmetries={"v_df": [Permutation((0, 1, 2))]},
    )
    expression = Expression(
        Tensor("out", ["i", "l", "j", "m"]),
        Mul(
            [
                Add(
                    [
                        Mul([Tensor("X", ["l", "a", "j"]), Tensor("t1", ["i", "a"])]),
                        Mul([Tensor("Y", ["P", "j"]), Tensor("Z", ["i", "P", "l"])]),
                        Mul(
                            [
                                Scalar(-1),
                                Tensor("r2ip", ["j", "i", "b"]),
                                Tensor("t1", ["p", "a"]),
                                Tensor("v_df", ["P", "l", "a"]),
                                Tensor("v_df", ["P", "p", "b"]),
                            ]
                        ),
                        Mul(
                            [
                                Scalar(2),
                                Tensor("r2ip", ["j", "i", "b"]),
                                Tensor("t1", ["p", "a"]),
                                Tensor("v_df", ["P", "l", "b"]),
                                Tensor("v_df", ["P", "p", "a"]),
                            ]
                        ),
                    ]
                ),
                Tensor("W", ["m"]),
            ]
        ),
    )
    cost_model = CostModel(
        cost_factors={f"r{rank}": 20 for rank in range(1, 6)},
        cost_factor_aggregation="maximum",
        apply_cost_factors=True,
        minimum_lifting_benefit=0.01,
    )
    scaling_limits = ScalingLimits(
        time={("o",): 4, ("v",): 4, ("o", "v", "x"): 6},
        memory={("o", "v", "x"): 4},
    )
    optimized = common_subexpression_elimination(
        [expression], metadata, cost_model=cost_model, scaling_limits=scaling_limits
    )

    rng = np.random.default_rng(17)
    arrays = {
        ("X", ("o", "v", "o")): rng.normal(size=(2, 2, 2)),
        ("W", ("o",)): rng.normal(size=(2,)),
        ("t1", ("o", "v")): rng.normal(size=(2, 2)),
        ("Y", ("x", "o")): rng.normal(size=(3, 2)),
        ("Z", ("o", "x", "o")): rng.normal(size=(2, 3, 2)),
        ("r2ip", ("o", "o", "v")): rng.normal(size=(2, 2, 2)),
        ("v_df", ("x", "o", "v")): rng.normal(size=(3, 2, 2)),
    }
    expected = evaluate_expression([expression], arrays, metadata)
    actual = evaluate_expression(optimized, arrays, metadata)
    np.testing.assert_allclose(actual, expected)


def test_cse_preserves_equations_when_inferring_intermediate_symmetries() -> None:
    meta = Metadata(
        indices={"o": ["i", "j", "k", "l"], "v": ["a", "b", "c", "d"], "x": ["P"]},
        sizes={"o": 2, "v": 2, "x": 3},
        symmetries={
            "l2": [
                Permutation((0, 1, 2, 3), 1),
                Permutation((1, 0, 3, 2), 1),
            ],
            "v_df": [Permutation((0, 1, 2), 1)],
        },
    )
    r1 = Expression(
        Tensor("r1", ["i", "a"]),
        Add(
            [
                Mul(
                    [
                        Scalar(-0.5),
                        Tensor("l2", ["c", "d", "i", "l"]),
                        Tensor("t1", ["j", "c"]),
                        Tensor("t1", ["k", "d"]),
                        Tensor("t1", ["l", "b"]),
                        Tensor("v_df", ["P", "j", "b"]),
                        Tensor("v_df", ["P", "k", "a"]),
                    ]
                ),
                Mul(
                    [
                        Tensor("l2", ["c", "d", "i", "l"]),
                        Tensor("t1", ["j", "d"]),
                        Tensor("t1", ["k", "c"]),
                        Tensor("t1", ["l", "b"]),
                        Tensor("v_df", ["P", "j", "b"]),
                        Tensor("v_df", ["P", "k", "a"]),
                    ]
                ),
            ]
        ),
    )
    r2 = Expression(
        Tensor("r2", ["i", "j", "a", "b"]),
        Mul([Tensor("v_df", ["P", "i", "a"]), Tensor("v_df", ["P", "j", "b"])]),
    )
    expressions = [r1, r2]
    cost_model = CostModel(
        cost_factors={"l1": 20, "l2": 20},
        cost_factor_aggregation="maximum",
        apply_cost_factors=True,
        minimum_lifting_benefit=0.01,
    )
    scaling_limits = ScalingLimits(
        time={("o",): 4, ("v",): 4, ("o", "v", "x"): 6},
        memory={("o", "v", "x"): 4},
    )
    result = common_subexpression_elimination(
        expressions,
        meta,
        cost_model=cost_model,
        scaling_limits=scaling_limits,
    )

    generator = np.random.default_rng(1)
    doubles = generator.normal(size=(2, 2, 2, 2))
    doubles = (doubles + doubles.transpose(1, 0, 3, 2)) / 2
    arrays = {
        ("l2", ("v", "v", "o", "o")): doubles,
        ("t1", ("o", "v")): generator.normal(size=(2, 2)),
        ("v_df", ("x", "o", "v")): generator.normal(size=(3, 2, 2)),
    }
    definitions = {expression.lhs.symbol: expression for expression in result}

    def reachable(target: str) -> list[Expression]:
        symbols = {target}
        pending = [target]
        while pending:
            expression = definitions[pending.pop()]
            for tensor in expression.rhs.search(lambda node: isinstance(node, Tensor)):
                if tensor.symbol in definitions and tensor.symbol not in symbols:
                    symbols.add(tensor.symbol)
                    pending.append(tensor.symbol)
        return [expression for expression in result if expression.lhs.symbol in symbols]

    for expression in expressions:
        actual = evaluate_expression(reachable(expression.lhs.symbol), arrays, meta)
        expected = evaluate_expression([expression], arrays, meta)
        np.testing.assert_allclose(actual, expected)


def test_cse_coalesces_repeated_ee_residual_contributions() -> None:
    meta = Metadata(
        indices={"O": ["i", "j"], "V": ["a", "b"]},
        sizes={"O": 2, "V": 2},
    )
    contractions = [
        (("i", "a", "j", "b"), 0.25),
        (("i", "a", "j", "b"), 0.25),
        (("i", "b", "j", "a"), -0.25),
        (("i", "b", "j", "a"), -0.25),
        (("j", "a", "i", "b"), -0.25),
        (("j", "a", "i", "b"), -0.25),
        (("j", "b", "i", "a"), 0.25),
        (("j", "b", "i", "a"), 0.25),
    ]
    expression = Expression(
        Tensor("r2_aaaa", ["a", "b", "i", "j"]),
        Add([Mul([Scalar(coefficient), Tensor("tmp233", indices)]) for indices, coefficient in contractions]),
    )

    result = common_subexpression_elimination([expression], meta)

    assert len(result) == 1
    assert result[0].rhs == Add(
        [
            Mul([Scalar(0.5), Tensor("tmp233", ["i", "a", "j", "b"])]),
            Mul([Scalar(-0.5), Tensor("tmp233", ["i", "b", "j", "a"])]),
            Mul([Scalar(-0.5), Tensor("tmp233", ["j", "a", "i", "b"])]),
            Mul([Scalar(0.5), Tensor("tmp233", ["j", "b", "i", "a"])]),
        ]
    )
