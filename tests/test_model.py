import torch
from torch_geometric.data import Data

from common import edge_features, knn_edges
from train_gnn import FieldGNN


def make_data(pos, features):
    edges = knn_edges(pos.numpy(), k=6)
    return Data(x=features, pos=pos, edge_index=edges, edge_attr=edge_features(pos, edges))


def test_output_shape_and_gradients():
    torch.manual_seed(0)
    model = FieldGNN(hidden=16, layers=2)
    out = model(make_data(torch.rand(100, 2), torch.rand(100, 7)))
    assert out.shape == (100, 4)
    out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_node_order_does_not_matter():
    torch.manual_seed(0)
    model = FieldGNN(hidden=16, layers=2).eval()
    pos, features = torch.rand(100, 2), torch.rand(100, 7)
    perm = torch.randperm(100)
    with torch.no_grad():
        a = model(make_data(pos, features))[perm]
        b = model(make_data(pos[perm], features[perm]))
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
