import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32*7*7, 10))

    def forward(self, x):
        return self.net(x)


def load_data(root='data'):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    return (datasets.MNIST(root, train=True, download=False, transform=transform), datasets.MNIST(root, train=False, download=False, transform=transform))


def partition(dataset, clients=4, mode='iid', seed=42, limit=None):
    if clients < 1 or mode not in ('iid', 'non-iid'):
        raise ValueError('Invalid partition configuration')
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))[:limit]
    if len(indices) < clients:
        raise ValueError('Too few samples')
    if mode == 'non-iid':
        labels = np.asarray(dataset.targets)
        indices = indices[np.argsort(labels[indices], kind='stable')]
    return [Subset(dataset, part.tolist()) for part in np.array_split(indices, clients)]


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def aggregate(states, weights):
    if not states or len(states) != len(weights) or any(w <= 0 for w in weights):
        raise ValueError('Invalid aggregation inputs')
    total = sum(weights)
    return {k: sum((s[k] * (w / total) for s, w in zip(states, weights)), torch.zeros_like(states[0][k])) for k in states[0]}


def train_local(state, dataset, device='cpu', epochs=1, batch_size=64, lr=0.01, seed=42):
    model = CNN().to(device)
    model.load_state_dict(state)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
    return snapshot(model)


@torch.no_grad()
def evaluate(state, dataset, device='cpu', batch_size=256):
    model = CNN().to(device)
    model.load_state_dict(state)
    model.eval()
    loss, correct, count = 0., 0, 0
    for x, y in DataLoader(dataset, batch_size=batch_size):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += nn.functional.cross_entropy(logits, y, reduction='sum').item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    return {'loss': loss/count, 'accuracy': correct/count}
