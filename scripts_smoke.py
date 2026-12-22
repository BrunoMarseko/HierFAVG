import torch
from torch.utils.data import Subset
from src.core.learning import *

seed_all()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
train, test = load_data()
parts = partition(train, 4, 'iid', limit=4096)
state = snapshot(CNN())
print('Device:', device)
print('Client sizes:', [len(p) for p in parts])
print('Before:', evaluate(state, Subset(test, range(1000)), device))
updated = train_local(state, parts[0], device)
print('After:', evaluate(updated, Subset(test, range(1000)), device))
print('Core smoke test completed')
