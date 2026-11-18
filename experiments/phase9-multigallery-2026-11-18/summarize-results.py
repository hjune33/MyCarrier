"""Reproduce compact publication tables/figure from Phase9 results-v1 only."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
source = root / 'results-v1'
out = root / 'summary-v1'
out.mkdir(exist_ok=False)


def read_json(name):
    return json.loads((source / name).read_text())


def write_csv(name, rows):
    with (out / name).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


summaries, identities, groups, distributions, transitions = [], [], [], [], []
for row in read_json('unknown-analysis.json'):
    prefix = {k: row[k] for k in ('gallery_protocol', 'method', 'fpir_limit', 'scope')}
    data = row['analysis']
    summary = dict(data['summary'])
    ci = summary.pop('micro_fpir_wilson95_descriptive')
    assert summary['unknown_query_count'] == 60
    assert summary['unknown_proxy_identity_count'] == 17
    assert summary['unknown_leakage_group_count'] == 16
    summaries.append({**prefix, **summary, 'wilson95_lower_descriptive': ci['lower'],
                      'wilson95_upper_descriptive': ci['upper'], 'independent_coverage_claimed': False})
    identities.extend({**prefix, **item} for item in data['per_identity'])
    groups.extend({**prefix, **item} for item in data['per_leakage_group'])
    distributions.extend({**prefix, 'population': pop, **item}
                         for pop, item in data['score_distribution'].items())
for row in read_json('paired-unknown-transitions.json'):
    transitions.append({**{k: row[k] for k in ('method', 'fpir_limit', 'scope')}, **row['analysis']['summary']})
for name, rows in [('unknown-summary.csv', summaries), ('unknown-by-id.csv', identities),
                   ('unknown-by-source-group.csv', groups), ('unknown-score-distributions.csv', distributions),
                   ('paired-unknown-transitions.csv', transitions)]:
    write_csv(name, rows)

fig, ax = plt.subplots(figsize=(7.2, 4.4), layout='constrained')
for mode, label, color in [('reduced_single', '1 registration image', '#456990'),
                            ('reduced_mean2', '2 images, normalized mean', '#028678')]:
    with (source / f'{mode}-threshold-sweep.csv').open() as f:
        rows = list(csv.DictReader(f))
    # Duplicate FPIR states are retained: all exact score acceptance states.
    ax.plot([100 * float(r['fpir']) for r in rows], [100 * float(r['fnir']) for r in rows],
            label=label, color=color, linewidth=1.8)
with (source / 'operating-points.csv').open() as f:
    for row in csv.DictReader(f):
        if row['gallery_protocol'] != 'locked_single' and row['method'] == 'score_only':
            x, y = 100 * float(row['fpir']), 100 * float(row['fnir'])
            ax.scatter(x, y, color='#456990' if row['gallery_protocol'] == 'reduced_single' else '#028678')
            ax.annotate(f'{y:.1f}%', (x, y), xytext=(5, 5), textcoords='offset points', fontsize=9)
ax.set(xlabel='Observed Validation FPIR (%)', ylabel='Validation FNIR (%)', xlim=(-.5, 20.5), ylim=(20, 100),
       title='Fixed Last2 seed42 epoch3 — paired Known94 / Unknown60')
ax.grid(alpha=.18)
ax.legend(loc='upper right', fontsize=9)
fig.savefig(out / 'score-only-fpir-fnir.svg')
fig.savefig(out / 'score-only-fpir-fnir.png', dpi=160)
plt.close(fig)

digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
receipt = {'schema': 'phase9-compact-summary-v1', 'script_sha256': digest(Path(__file__)),
           'inputs_sha256': {p.name: digest(p) for p in source.iterdir() if p.is_file()},
           'outputs_sha256': {p.name: digest(p) for p in out.iterdir() if p.is_file()},
           'matplotlib_version': matplotlib.__version__, 'independent_test': False}
with (out / 'summary-verification.json').open('x') as f:
    json.dump(receipt, f, indent=2); f.write('\n')
