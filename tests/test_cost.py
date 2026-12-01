import math

import pytest

from albert import Add, CostEstimate, CostModel, Metadata, Mul, Scalar, Tensor, estimate_cost


def test_cost_estimate_can_be_constructed_with_named_fields() -> None:
    estimate = CostEstimate(multiplications=1, additions=2, reads=3, writes=4, total=5)

    assert estimate.multiplications == 1
    assert estimate.additions == 2
    assert estimate.reads == 3
    assert estimate.writes == 4
    assert estimate.total == 5


def test_cost_estimate_for_contraction_counts_arithmetic_and_traffic() -> None:
    metadata = Metadata(
        indices={"occupied": ["i", "k"], "virtual": ["j"]},
        sizes={"occupied": 2, "virtual": 3},
    )
    expression = Mul([Tensor("A", ["i", "j"]), Tensor("B", ["j", "k"])])

    estimate = estimate_cost(expression, metadata)

    assert estimate.multiplications == 12
    assert estimate.additions == 8
    assert estimate.reads == 12
    assert estimate.writes == 4
    assert estimate.total == pytest.approx(21.6)


def test_cost_model_weights_arithmetic_and_memory_traffic_independently() -> None:
    metadata = Metadata(
        indices={"occupied": ["i", "k"], "virtual": ["j"]},
        sizes={"occupied": 2, "virtual": 3},
    )
    expression = Mul([Tensor("A", ["i", "j"]), Tensor("B", ["j", "k"])])
    model = CostModel(multiply=2.0, add=3.0, read=0.5, write=0.25)

    estimate = estimate_cost(expression, metadata, model)

    assert estimate.multiplications == 12
    assert estimate.additions == 8
    assert estimate.reads == 12
    assert estimate.writes == 4
    assert estimate.total == pytest.approx(55.0)


def test_cost_estimate_for_elementwise_addition() -> None:
    metadata = Metadata(indices={"occupied": ["i"]}, sizes={"occupied": 7})
    expression = Add([Tensor("A", ["i"]), Tensor("B", ["i"])])

    estimate = estimate_cost(expression, metadata)

    assert estimate.multiplications == 0
    assert estimate.additions == 7
    assert estimate.reads == 14
    assert estimate.writes == 7
    assert estimate.total == pytest.approx(9.1)


def test_cost_estimate_includes_intermediate_traffic_for_a_contraction_chain() -> None:
    metadata = Metadata(
        indices={"occupied": ["i", "k"], "virtual": ["j", "l"]},
        sizes={"occupied": 2, "virtual": 3},
    )
    a = Tensor("A", ["i", "j"])
    b = Tensor("B", ["j", "k"])
    c = Tensor("C", ["k", "l"])

    estimate = estimate_cost(Mul([Mul([a, b]), c]), metadata)

    assert estimate.multiplications == 24
    assert estimate.additions == 14
    assert estimate.reads == 22
    assert estimate.writes == 10
    assert estimate.total == pytest.approx(41.2)


def test_cost_estimate_counts_scalar_broadcast_multiplication() -> None:
    metadata = Metadata(indices={"occupied": ["i"], "virtual": ["j"]}, sizes={"occupied": 2, "virtual": 3})

    estimate = estimate_cost(Mul([Scalar(2), Tensor("A", ["i", "j"])]), metadata)

    assert estimate.multiplications == 6
    assert estimate.additions == 0
    assert estimate.reads == 7
    assert estimate.writes == 6
    assert estimate.total == pytest.approx(7.3)


def test_cost_estimate_counts_a_tensor_trace() -> None:
    metadata = Metadata(indices={"occupied": ["i"]}, sizes={"occupied": 4})

    estimate = estimate_cost(Tensor("A", ["i", "i"]), metadata)

    assert estimate.multiplications == 0
    assert estimate.additions == 3
    assert estimate.reads == 4
    assert estimate.writes == 1
    assert estimate.total == pytest.approx(3.5)


def test_scalar_cost_does_not_depend_on_scalar_value_or_metadata() -> None:
    estimate = estimate_cost(Scalar(-7), Metadata())

    assert (
        estimate.multiplications,
        estimate.additions,
        estimate.reads,
        estimate.writes,
        estimate.total,
    ) == (0, 0, 0, 0, 0)


@pytest.mark.parametrize("weight", [-1.0, math.inf, math.nan])
def test_cost_model_rejects_negative_or_nonfinite_weights(weight: float) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        CostModel(multiply=weight)


def test_cost_factors_are_disabled_by_default_and_can_use_product() -> None:
    expression = Mul([Tensor("A", []), Tensor("B", [])])
    metadata = Metadata()

    unweighted = estimate_cost(expression, metadata)
    weighted = estimate_cost(
        expression,
        metadata,
        CostModel(cost_factors={"A": 3, "B": 4}, apply_cost_factors=True),
    )

    assert unweighted.total == pytest.approx(1.3)
    assert weighted.total == pytest.approx(unweighted.total * 12)


def test_cost_factors_can_use_maximum_for_overlapping_iterations() -> None:
    expression = Mul([Tensor("A", []), Tensor("B", [])])
    metadata = Metadata()
    model = CostModel(
        cost_factors={"A": 3, "B": 4},
        apply_cost_factors=True,
        cost_factor_aggregation="maximum",
    )

    weighted = estimate_cost(expression, metadata, model)

    assert weighted.total == pytest.approx(1.3 * 4)
    assert model.expected_iterations == 4


def test_expected_iterations_defaults_to_one_without_cost_factors() -> None:
    assert CostModel().expected_iterations == 1


def test_cost_model_rejects_invalid_minimum_lifting_benefit() -> None:
    for benefit in (-0.1, 1.1, math.inf, math.nan):
        with pytest.raises(ValueError, match="minimum_lifting_benefit"):
            CostModel(minimum_lifting_benefit=benefit)


def test_cost_factors_are_keyed_by_tensor_symbol_across_spaces() -> None:
    expression = Mul([Tensor("A", ["i"]), Tensor("A", ["a"])])
    metadata = Metadata(
        indices={"occupied": ["i"], "virtual": ["a"]},
        sizes={"occupied": 2, "virtual": 3},
    )

    estimate = estimate_cost(expression, metadata, CostModel(cost_factors={"A": 5}, apply_cost_factors=True))

    assert estimate.total == pytest.approx(35.5)


def test_cost_model_rejects_invalid_cost_factors() -> None:
    with pytest.raises(ValueError, match="positive integers"):
        CostModel(cost_factors={"A": 0})
    with pytest.raises(ValueError, match="non-empty tensor symbols"):
        CostModel(cost_factors={"": 2})
