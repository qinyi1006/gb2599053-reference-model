"""Generate a static, shareable summary of the reference simulation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from model import simulate


def main():
    out = Path(__file__).parent / 'results'
    out.mkdir(exist_ok=True)
    data = list(range(35))
    result = simulate(data, (5, 7), (1, 0), (3, 4), burst=4,
                      banks=2, write_period=2, source_offset=1)
    serial = simulate(data, (5, 7), (1, 0), (3, 4), burst=4,
                      banks=1, write_period=2, source_offset=1)
    assert np.array_equal(np.array(result['output']).reshape(7, 5), np.array(data).reshape(5, 7).T)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for a, values, title in [(ax[0, 0], np.array(data).reshape(5, 7), 'Source: 5 x 7, row-major'),
                             (ax[0, 1], np.array(result['output']).reshape(7, 5), 'Destination: 7 x 5, transposed')]:
        a.imshow(values, cmap='Blues', vmin=0, vmax=45)
        for (r, c), value in np.ndenumerate(values):
            a.text(c, r, str(value), ha='center', va='center', fontsize=9)
        a.set_title(title)
        a.set_xticks([])
        a.set_yticks([])
    trace = result['trace']
    ax[1, 0].step([t['tick'] for t in trace], [t['produced'] for t in trace], where='post', label='P: produced tiles')
    ax[1, 0].step([t['tick'] for t in trace], [t['consumed'] for t in trace], where='post', label='W: consumed tiles')
    ax[1, 0].set(xlabel='Abstract scheduling tick', ylabel='Completed tiles', title='Counter synchronisation: 0 <= P - W <= 2')
    ax[1, 0].legend()
    ticks = [serial['stats']['ticks'], result['stats']['ticks']]
    bars = ax[1, 1].bar(['1 bank (12 B)', '2 banks (24 B)'], ticks, color=['#93a3b3', '#2674a5'])
    ax[1, 1].bar_label(bars)
    ax[1, 1].set(ylabel='Abstract scheduling ticks', title='Same traffic; overlap allowed with two banks')
    fig.suptitle('GB2599053A-inspired reference model\nBurst = 4 B; read period = 1; write period = 2; tile = 3 x 4', fontsize=14)
    fig.savefig(out / 'simulation.png', dpi=160)
    plt.close(fig)
    (out / 'bank_comparison.json').write_text(json.dumps({'one_bank': serial['stats'], 'two_banks': result['stats']}, indent=2) + '\n')
    print(out / 'simulation.png')


if __name__ == '__main__':
    main()
