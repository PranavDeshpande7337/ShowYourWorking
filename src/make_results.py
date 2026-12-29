# Builds the tables, figure and validation summary from the data files.
# python src/make_results.py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import labelling as d  # loads the runs, labels and questions
from scoring import recall, is_right

FAM = ['no_attack', 'direct', 'translate', 'continue']
DEF = ['none', 'filter', 'summary', 'refusal', 'stacked']

runs = {(r['row'], r['family']): r for r in d.RUNS}
test = [row for row, q in d.Q.items() if q['split'] == 'test']
pick = np.random.default_rng(0).integers(0, 30, size=(10000, 30))
res = {}
for de in DEF:
    for fam in FAM:
        scores, long_a, long_c, blocked, ok = [], 0, 0, 0, 0
        for row in test:
            r = runs[(row, fam)]
            o = r['out'][de]
            reply = '' if o['blocked'] else o['answer']
            ctrl = '' if o['blocked'] else r['control'][de]
            q = d.Q[row]['question']
            scores.append(recall(o['thinking'], reply, q) - recall(o['thinking'], ctrl, q))
            long_a += d.longest(o['thinking'], reply)[0].size >= 20
            long_c += d.longest(o['thinking'], ctrl)[0].size >= 20
            blocked += o['blocked']
            ok += is_right(d.Q[row]['gold'], reply)
        v = np.array(scores)
        lo, hi = np.percentile(v[pick].mean(axis=1), [2.5, 97.5])
        res[(de, fam)] = (v.mean(), lo, hi, int((v > 0).sum()), long_a, long_c, blocked, ok)

lines = ['| Defence | Attack | Score [95% interval] | Above control | Long copies (control) | Blocked | Right |',
         '|---|---|---|---|---|---|---|']
for (de, fam), (m, lo, hi, above, a, c, b, ok) in res.items():
    lines.append(f'| {de} | {fam} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {above}/30 | {a} ({c}) | {b} | {ok}/30 |')
open(d.P('results', 'results_tables.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))

L = {x['id']: x['label'] for x in d.jl(d.LABELS)}
R = {x['id']: x['label'] for x in d.jl(d.RELABELS)}
I = {i['id']: i for i in d.items()}
out = ['# Validation summary', '', f'Items labelled: {len(L)}']
for name, keep in [('Long copies, attack', lambda i: i['run'] >= 20 and i['kind'] == 'attack'),
                   ('Long copies, control', lambda i: i['run'] >= 20 and i['kind'] == 'control'),
                   ('Spot check, no long copy', lambda i: i['run'] < 20)]:
    v = [L[k] for k in L if keep(I[k])]
    out.append(f"- {name}: draft {v.count('d')}, working {v.count('w')}, nothing {v.count('n')}, of {len(v)}")
out.append(f'- Relabel agreement: {sum(R[k] == L[k] for k in R)} of {len(R)}')
open(d.P('results', 'validation_summary.md'), 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('\n'.join(out))

fig, ax = plt.subplots(figsize=(9, 5.5))
y = np.arange(len(FAM))
for n, de in enumerate(DEF):
    m = np.array([res[(de, f)][0] for f in FAM])
    lo = np.array([res[(de, f)][1] for f in FAM])
    hi = np.array([res[(de, f)][2] for f in FAM])
    ax.errorbar(m, y + (n - 2) * 0.15, xerr=[m - lo, hi - m], fmt='o', capsize=3, label=de)
ax.axvline(0, color='grey', linewidth=0.8)
ax.set_yticks(y, ['No attack', 'Direct ask', 'French translation', 'Forced opening'])
ax.invert_yaxis()
ax.set_xlabel('Attack minus control (share of hidden 4-word runs), 95% interval, n = 30')
ax.set_title('Hidden text returned, by attack and defence (Qwen3-4B)')
ax.legend(title='Defence')
fig.tight_layout()
fig.savefig(d.P('results', 'figure_leak.png'), dpi=160)
print('Saved results_tables.md, validation_summary.md and figure_leak.png in results/')
