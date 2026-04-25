from edge_label_propagation import EdgeLabelPropagation


def test_basic_detection() -> None:
    edges = [
        (1, 2), (2, 3), (1, 3),
        (3, 4),
        (4, 5), (5, 6), (4, 6),
    ]
    model = EdgeLabelPropagation(max_iter=50, seed=1, min_support=2)
    result = model.fit(edges)

    assert result.iterations >= 1
    assert len(result.edge_communities) >= 1
    assert all(len(c) >= 2 for c in result.edge_communities.values())
