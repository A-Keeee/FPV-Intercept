"""Paired ablations using identical scenarios, camera clocks and sensor seeds."""
from copy import deepcopy
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from .config import validate
from .engine import simulate
from .scale_metrics import evaluate_boxes

VARIANTS = {
    'original_isb': None,
    'ttc_only': (True, False, False),
    'box_only': (False, True, False),
    'full_fixed_cost': (True, True, False),
    'full': (True, True, True),
    'all_off': (False, False, False),
}
FEATURES = ('ttc_enabled', 'box_fov_enabled', 'dynamic_cost_enabled')


def variants(config, names):
    for name in names:
        c = deepcopy(config)
        c['controller']['method'] = 'isb_nmpc' if VARIANTS[name] is None else 'scale_aware_isb_nmpc'
        c['plant']['model'] = 'auto'
        c['isb_nmpc']['control_period'] = .05
        c['scale_sensor']['apply_to_baseline'] = True
        if VARIANTS[name] is not None:
            c['scale_aware'].update(zip(FEATURES, VARIANTS[name]))
        validate(c)
        yield name, c


def compare(config, directory, motions, seeds, names, plots=True, replay=False):
    directory = Path(directory)
    rows = []
    combinations = list(product(motions, seeds, variants(config, names)))
    for index, (motion, seed, (name, settings)) in enumerate(combinations):
        c = deepcopy(settings)
        c['target']['mode'] = motion
        c['simulation']['seed'] = seed
        result = simulate(c)
        if name == 'original_isb':
            result.summary.update(evaluate_boxes(result))
            t = result.column('time_s')
            mask = (abs(t/.05-np.round(t/.05)) < 1e-8) & (result.column('phase') == 1)
            ms = result.column('solver_solve_ms')[mask]
            if len(ms):
                result.summary.update(solver_mean_ms=float(ms.mean()), solver_p95_ms=float(np.percentile(ms,95)),
                    solver_max_ms=float(ms.max()), solver_over_50ms_fraction=float(np.mean(ms > 50)))
        folder = directory/f'{index:03d}_{motion}_seed{seed}_{name}'
        result.summary['ablation'] = name
        result.save(folder)
        if plots:
            from .plotting import plot_result
            plot_result(result, folder)
        if replay:
            from .replay import save_replay
            save_replay(result, folder)
        row = dict(result.summary, result_directory=folder.name)
        rows.append(row)
        print(f'[{index+1}/{len(combinations)}] {motion}/{seed}/{name}: hit={row["hit"]}, '
              f'min={row["minimum_distance_m"]:.3f}m, full_box={row["full_box_visible_fraction"]:.1%}', flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(directory/'comparison.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (directory/'comparison.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    aggregates = []
    for name in names:
        group = [r for r in rows if r['ablation'] == name]
        aggregate = dict(ablation=name, runs=len(group), hit_rate=float(np.mean([r['hit'] for r in group])),
                         solver_failures=sum(bool(r['failure_reason']) for r in group))
        for key in ('full_box_visible_fraction','box_truncated_fraction','optical_ttc_mae_s','solver_p95_ms'):
            values = [r[key] for r in group if r.get(key) is not None]
            aggregate['mean_'+key] = float(np.mean(values)) if values else None
        aggregate['maximum_solver_ms'] = max((r.get('solver_max_ms',0) for r in group),default=0)
        aggregates.append(aggregate)
    (directory/'aggregates.json').write_text(json.dumps(aggregates, indent=2, allow_nan=False)+'\n')
    (directory/'protocol.json').write_text(json.dumps(dict(
        variants={k: VARIANTS[k] for k in names}, motions=list(motions), seeds=list(seeds),
        common_detection_dropout_stream=True, stop_on_hit=config['simulation']['stop_on_hit'],
        visibility_denominator='each actual run duration; hit stops early by default',
        runtime='KF + schedule + native solve for scale methods; native solve for original ISB',
        note='Paired numerical prototype comparison; no superiority or visibility guarantee implied.'),indent=2)+'\n')
    if plots:
        from .plotting import plot_comparison
        plot_comparison(rows, directory, title='Scale-Aware ISB-NMPC paired ablations')
    return rows
