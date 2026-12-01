import pytest

from albert import Expression, Mul, Tensor
from albert import Metadata as CoreMetadata
from albert.chemistry import density_fit, expand_antisymmetrized_eris
from albert.chemistry.factory import TensorFactory
from albert.chemistry.metadata import Metadata


def _metadata() -> CoreMetadata:
    return CoreMetadata(
        indices={
            "o": ["i", "j", "k", "l", "m", "n"],
            "v": ["a", "b", "c", "d"],
            "x": ["P", "Q", "R", "S"],
        },
        sizes={"o": 6, "v": 4, "x": 4},
    )


def test_antisymmetrized_eri_expansion_preserves_physicist_index_order() -> None:
    metadata = Metadata()
    i, j = metadata.indices["o"][:2]
    a, b = metadata.indices["v"][:2]
    tensor = TensorFactory("v_a")[i, j, a, b]

    result = tensor.apply(expand_antisymmetrized_eris)

    assert result.format() == f"v[{i}, {j}, {a}, {b}] - v[{i}, {j}, {b}, {a}]"


def test_antisymmetrized_eri_transform_leaves_other_nodes_unchanged() -> None:
    tensor = TensorFactory("v")["i", "j", "a", "b"]

    assert tensor.apply(expand_antisymmetrized_eris) == tensor


def test_antisymmetrized_eri_transform_checks_rank() -> None:
    tensor = Tensor("v_a", ["i", "j"])

    with pytest.raises(ValueError, match="must have rank 4"):
        tensor.apply(expand_antisymmetrized_eris)


def test_density_fit_replaces_an_eri_and_canonicalizes_its_auxiliary_index() -> None:
    tensor = TensorFactory("v")["i", "j", "a", "b"]

    result = density_fit(tensor, metadata=_metadata())

    assert result == Mul([Tensor("v_df", ["P", "i", "a"]), Tensor("v_df", ["P", "j", "b"])])


def test_density_fit_assigns_distinct_auxiliary_indices_per_eri_occurrence() -> None:
    expression = Mul(
        [
            TensorFactory("v")["i", "j", "a", "b"],
            TensorFactory("v")["k", "l", "c", "d"],
        ]
    )

    result = density_fit(expression, metadata=_metadata())

    factors = [tensor for tensor in result.search(lambda node: isinstance(node, Tensor)) if isinstance(tensor, Tensor)]
    first_auxiliaries = {tensor.indices[0] for tensor in factors if tensor.indices[1:] in (["i", "a"], ["j", "b"])}
    second_auxiliaries = {tensor.indices[0] for tensor in factors if tensor.indices[1:] in (["k", "c"], ["l", "d"])}
    assert len(first_auxiliaries) == 1
    assert len(second_auxiliaries) == 1
    assert first_auxiliaries.isdisjoint(second_auxiliaries)


def test_density_fit_leaves_other_tensors_unchanged() -> None:
    tensor = TensorFactory("v_a")["i", "j", "a", "b"]

    assert density_fit(tensor, metadata=_metadata()) == tensor


def test_density_fit_checks_ordinary_eri_rank() -> None:
    tensor = Tensor("v", ["i", "j"])

    with pytest.raises(ValueError, match="must have rank 4"):
        density_fit(tensor, metadata=_metadata())


def test_density_fit_expression_preserves_lhs_external_index_order() -> None:
    lhs = Tensor("r2", ["a", "i", "b", "j"])
    expression = Expression(lhs, TensorFactory("v")["i", "j", "a", "b"])

    result = density_fit(expression, metadata=_metadata())

    assert isinstance(result, Expression)
    assert result.lhs == lhs
    assert result.rhs == Mul([Tensor("v_df", ["P", "i", "a"]), Tensor("v_df", ["P", "j", "b"])])
