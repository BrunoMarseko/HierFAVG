import argparse, csv, time
from pathlib import Path
import torch
from torch.utils.data import ConcatDataset, Subset
from src.core.learning import CNN, seed_all, load_data, partition, snapshot, aggregate, train_local, evaluate


def run(args):
    seed_all(args.seed)
    device = args.device
    train, test = load_data()
    parts = partition(train, args.clients, args.distribution, args.seed, args.samples)
    test = Subset(test, range(min(args.test_samples, len(test))))
    state = snapshot(CNN())
    size = sum(t.numel()*t.element_size() for t in state.values())
    groups = [parts[i::args.edges] for i in range(args.edges)]
    rows = []
    local_bytes = cloud_bytes = 0
    start = time.perf_counter()
    def record(step):
        metrics = evaluate(state, test, device)
        row = dict(algorithm=args.algorithm, distribution=args.distribution, step=step, **metrics, elapsed_seconds=time.perf_counter()-start, client_edge_bytes=local_bytes, cloud_bytes=cloud_bytes, total_bytes=local_bytes+cloud_bytes)
        rows.append(row)
        print(row, flush=True)
    def update(s, data, step):
        return train_local(s, data, device, epochs=args.local_epochs, lr=args.lr, seed=args.seed+step)
    record(0)
    for r in range(1,args.rounds+1):
        if args.algorithm == 'centralized':
            state = update(state, ConcatDataset(parts), r)
        elif args.algorithm == 'fedavg':
            state = aggregate([update(state,p,r) for p in parts], [len(p) for p in parts])
            cloud_bytes += 2*size*len(parts)
        else:
            edge_states = []
            for group in groups:
                edge = state
                for k in range(args.edge_steps):
                    edge = aggregate([update(edge,p,r*args.edge_steps+k) for p in group], [len(p) for p in group])
                    local_bytes += 2*size*len(group)
                edge_states.append(edge)
            state = aggregate(edge_states,[sum(map(len,g)) for g in groups])
            cloud_bytes += 2*size*len(groups)
        record(r*args.local_epochs*(args.edge_steps if args.algorithm=='hierfavg' else 1))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Saved:',path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--algorithm',choices=['centralized','fedavg','hierfavg'],required=True)
    p.add_argument('--distribution',choices=['iid','non-iid'],default='iid')
    for name,default in [('clients',4),('edges',2),('samples',4096),('test-samples',1000),('rounds',4),('edge-steps',2),('local-epochs',1),('seed',42)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if not 1<=a.edges<=a.clients or min(a.samples,a.test_samples,a.rounds,a.edge_steps,a.local_epochs)<1 or a.lr<=0: p.error('Invalid configuration')
    run(a)

if __name__=='__main__': main()
