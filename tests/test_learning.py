import torch
from src.core.learning import CNN, aggregate, partition, snapshot, train_local, evaluate, load_data, seed_all
from torch.utils.data import TensorDataset


def test_weighted_average():
    result = aggregate([{'w': torch.tensor([1.])}, {'w': torch.tensor([5.])}], [1, 3])
    assert torch.allclose(result['w'], torch.tensor([4.]))


def test_partition():
    data = TensorDataset(torch.randn(20, 1, 28, 28), torch.arange(20)%10)
    data.targets = data.tensors[1]
    for mode in ('iid', 'non-iid'):
        parts = partition(data, 4, mode)
        assert sorted(i for p in parts for i in p.indices) == list(range(20))


def test_training():
    seed_all()
    data = TensorDataset(torch.randn(16, 1, 28, 28), torch.arange(16)%10)
    initial = snapshot(CNN())
    updated = train_local(initial, data, batch_size=8)
    assert any(not torch.equal(initial[k], updated[k]) for k in initial)
    metrics = evaluate(updated, data)
    assert 0 <= metrics['accuracy'] <= 1 and metrics['loss'] > 0
