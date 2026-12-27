"""Run the full experiment matrix, then write a summary table and plots."""
import json, subprocess, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from src.distributed.runner import parse, provenance, text_hash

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
COLUMNS = {'algorithm', 'distribution', 'seed', 'step', 'loss', 'accuracy', 'elapsed_seconds', 'client_edge_bytes', 'cloud_bytes', 'total_bytes', 'failed_cloud_bytes', 'measurement', 'round_seconds', 'detection_seconds', 'recovery_seconds', 'live_edges'}


def command(name, dist, seed, args):
    path = OUT / f'{name}_{dist}_s{seed}.csv'
    return path, [*args, '--distribution', dist, '--seed', str(seed), '--test-samples', '10000', '--output', str(path)]


def problem(path, argv, code):
    """Return why a saved result cannot be used, or None if it is valid for this configuration and code."""
    try:
        meta = json.loads(path.with_suffix('.json').read_text())
        df = pd.read_csv(path)
    except (OSError, ValueError) as exc:
        return f'unreadable CSV or JSON ({type(exc).__name__})'
    want = {k: v for k, v in vars(parse(argv)).items() if k != 'output'}
    have = meta.get('config', {})
    different = [k for k in want if have.get(k) != want[k]]
    if different:
        return 'different configuration: ' + ', '.join(different)
    if meta.get('code_sha256') != code:
        return 'produced by different code'
    if meta.get('csv_sha256') != text_hash(path):
        return 'CSV does not match its JSON file'
    if COLUMNS - set(df.columns):
        return 'missing columns: ' + ', '.join(sorted(COLUMNS - set(df.columns)))
    if df[sorted(COLUMNS)].isna().any().any():
        return 'missing values'
    for key in ('algorithm', 'distribution', 'seed'):
        if set(df[key]) != {want[key]}:
            return f'wrong {key}'
    hier = want['algorithm'] == 'hierfavg'
    per_round = want['local_epochs'] * (want['edge_steps'] if hier else 1)
    if df.step.tolist() != [r * per_round for r in range(want['rounds'] + 1)]:
        return 'incomplete or unexpected steps'
    live = [want['edges'] - bool(want['fail_edge'] and r >= want['fail_round']) if hier else 0 for r in range(want['rounds'] + 1)]
    if df.live_edges.tolist() != live:
        return 'unexpected edge failures (is --failure-timeout too short?)'
    return None


def execute():
    code = provenance()['code_sha256']
    for i, run in enumerate(RUNS, 1):
        path, argv = command(*run)
        label = f'[{i}/{len(RUNS)}] {path.stem}'
        if path.exists():
            why = problem(path, argv, code)
            if why is None:
                print(label, '(valid, skipped)', flush=True)
                continue
            stale = OUT / 'stale'
            stale.mkdir(exist_ok=True)
            for old in (path, path.with_suffix('.json')):
                if old.exists():
                    old.replace(stale / old.name)
            print(label, f'(moved old result to stale: {why})', flush=True)
        else:
            print(label, flush=True)
        subprocess.run([sys.executable, '-m', 'src.distributed.runner', *argv], cwd=ROOT, check=True)
        why = problem(path, argv, code)
        if why:
            raise SystemExit(f'{path.name} is not valid: {why}')


def load():
    df = pd.concat([pd.read_csv(command(*run)[0]).assign(config=run[0]) for run in RUNS], ignore_index=True)
    # Training time excludes evaluation, which FedAvg runs more often than HierFAVG.
    df['training_seconds'] = df.groupby(['distribution', 'config', 'seed']).round_seconds.cumsum()
    df['accuracy_pct'] = df.accuracy * 100
    for name in ('cloud', 'total', 'failed_cloud'):
        df[f'{name}_mb'] = df[f'{name}_bytes'] / 1e6
    return df


def summarize(df):
    keys = ['distribution', 'config']
    last = ['accuracy_pct', 'cloud_mb', 'total_mb', 'failed_cloud_mb', 'training_seconds', 'elapsed_seconds']
    runs = df.groupby(keys + ['seed'], sort=False).agg({**{c: 'last' for c in last}, 'detection_seconds': 'sum', 'recovery_seconds': 'sum'})
    table = runs.groupby(keys, sort=False).agg(['mean', 'std']).round(3)
    table.columns = ['_'.join(c) for c in table.columns]
    table.to_csv(OUT / 'summary.csv')
    print(table.T.to_string())


def plot(df, dist, configs, x, xlabel, name):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for config in configs:
        steps = df[(df.distribution == dist) & (df.config == config)].groupby('step')
        mean, std = steps.accuracy_pct.mean(), steps.accuracy_pct.std()
        line, = ax.plot(steps[x].mean(), mean, marker='o', markersize=3, label=config)
        ax.fill_between(steps[x].mean(), mean - std, mean + std, alpha=.15, color=line.get_color())
    ax.set(xlabel=xlabel, ylabel='Test accuracy (%)', title=f'{dist}: mean and std over {len(SEEDS)} seeds')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f'{name}_{dist}.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    execute()
    df = load()
    summarize(df)
    time_label = 'Training time, excluding evaluation (s)'
    for dist in ('iid', 'non-iid'):
        plot(df, dist, ['fedavg', 'fedavg_e2', 'hierfavg'], 'cloud_mb', 'Cloud traffic of successful RPCs (MB)', 'accuracy_vs_traffic')
        plot(df, dist, ['fedavg', 'fedavg_e2', 'hierfavg'], 'training_seconds', time_label, 'accuracy_vs_time')
        plot(df, dist, ['hierfavg', 'hierfavg_crash', 'hierfavg_hang'], 'training_seconds', time_label, 'failure_recovery')
    plot(df, 'iid', ['fedavg_slow', 'hierfavg_slow'], 'training_seconds', time_label, 'stragglers')
    print('Saved:', OUT)
