"""Run the full experiment matrix, then write a summary table and plots."""
import subprocess, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'final'
SEEDS = [42, 43, 44]
FEDAVG = ['--algorithm', 'fedavg', '--rounds', '20']
HIER = ['--algorithm', 'hierfavg', '--rounds', '10', '--edge-steps', '2']
FAIL = ['--fail-edge', '2', '--fail-round', '5']
# Every configuration trains for 20 local epochs in total.
MAIN = {
    'fedavg': FEDAVG,
    'fedavg_e2': ['--algorithm', 'fedavg', '--rounds', '10', '--local-epochs', '2'],
    'hierfavg': HIER,
    'hierfavg_crash': HIER + FAIL,
    'hierfavg_hang': HIER + FAIL + ['--fail-mode', 'hang', '--failure-timeout', '20'],
}
SLOW = {'fedavg_slow': FEDAVG + ['--slow-ms', '500'], 'hierfavg_slow': HIER + ['--slow-ms', '500']}
RUNS = [(n, d, s, a) for d, group in [('iid', {**MAIN, **SLOW}), ('non-iid', MAIN)] for n, a in group.items() for s in SEEDS]


def execute():
    for i, (name, dist, seed, args) in enumerate(RUNS, 1):
        path = OUT / f'{name}_{dist}_s{seed}.csv'
        print(f'[{i}/{len(RUNS)}] {path.stem}', '(already done)' if path.exists() else '', flush=True)
        if not path.exists():
            subprocess.run([sys.executable, '-m', 'src.distributed.runner', *args, '--distribution', dist, '--seed', str(seed), '--test-samples', '10000', '--output', str(path)], cwd=ROOT, check=True)


def load():
    frames = [pd.read_csv(OUT / f'{n}_{d}_s{s}.csv').assign(config=n, seed=s) for n, d, s, _ in RUNS]
    df = pd.concat(frames, ignore_index=True)
    df['accuracy_pct'] = df.accuracy * 100
    df['cloud_mb'] = df.cloud_bytes / 1e6
    df['total_mb'] = df.total_bytes / 1e6
    return df


def summarize(df):
    keys = ['distribution', 'config']
    runs = df.groupby(keys + ['seed'], sort=False).agg(accuracy_pct=('accuracy_pct', 'last'), cloud_mb=('cloud_mb', 'last'), total_mb=('total_mb', 'last'), elapsed_seconds=('elapsed_seconds', 'last'), recovery_seconds=('recovery_seconds', 'sum'))
    table = runs.groupby(keys, sort=False).agg(['mean', 'std']).round(3)
    table.columns = ['_'.join(c) for c in table.columns]
    table.to_csv(OUT / 'summary.csv')
    print(table.to_string())


def plot(df, dist, configs, x, xlabel, name):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for config in configs:
        steps = df[(df.distribution == dist) & (df.config == config)].groupby('step')
        mean, std = steps.accuracy_pct.mean(), steps.accuracy_pct.std()
        line, = ax.plot(steps[x].mean(), mean, marker='o', markersize=3, label=config)
        ax.fill_between(steps[x].mean(), mean - std, mean + std, alpha=.15, color=line.get_color())
    ax.set(xlabel=xlabel, ylabel='Test accuracy (%)', title=f'{dist}: mean and std over {len(SEEDS)} seeds')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / f'{name}_{dist}.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    execute()
    df = load()
    summarize(df)
    for dist in ('iid', 'non-iid'):
        plot(df, dist, ['fedavg', 'fedavg_e2', 'hierfavg'], 'cloud_mb', 'Cloud traffic (MB)', 'accuracy_vs_traffic')
        plot(df, dist, ['hierfavg', 'hierfavg_crash', 'hierfavg_hang'], 'elapsed_seconds', 'Elapsed time (s)', 'failure_recovery')
    plot(df, 'iid', ['fedavg_slow', 'hierfavg_slow'], 'elapsed_seconds', 'Elapsed time (s)', 'stragglers')
    print('Saved:', OUT)
