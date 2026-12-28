"""Independent checks via scalar edge sums, a cut and a two-edge elimination."""
import json
from pathlib import Path
import numpy as np
from demo import diagnose, check, experiment


def direct(c, edges, weights):
    y = [0.]*len(c)
    for (i, j), w in zip(edges, weights):
        flow = w*(c[i]-c[j])
        y[i] -= flow
        y[j] += flow
    return y


def run():
    for alpha in (0., .01, .5, 1.):
        d = experiment(alpha)
        for k, w in enumerate(d['weights']):
            for c, y in zip(d['states'], d['rates'][k]):
                np.testing.assert_allclose(direct(c, d['edges'], w), y, atol=1e-13)
            p = d['reset_state']
            z = direct(p, d['edges'], w)
            np.testing.assert_allclose(z, d['reset_rates'][k], atol=1e-13)
            # Passive middle balance implies w01=w12. Reset middle measures it.
            s = d['with_reset'][k]
            assert s['in_row_space'] == bool(alpha)
            if alpha:
                adjacent = z[1]/(p[0]+p[2]-2*p[1])
                original = -d['rates'][k][0][0]-adjacent
                assert np.isclose(original, s['value']) and np.isclose(original, 2*w[2])
            else:
                assert s['value'] is None
        print('fraction', alpha, 'rank', s['rank'], 'gain', s['noise_gain'])
    b = json.loads(Path(__file__).with_name('bridge.json').read_text())
    a = diagnose(**b)
    assert a['rank'] < a['columns'] and np.isclose(a['value'], b['rates'][0][3])
    b['edge'] = 2
    assert not diagnose(**b)['in_row_space']
    b['edges'][3].reverse()
    b['edge'] = 3
    assert np.isclose(diagnose(**b)['value'], -a['value'])
    for delta in (.1, .01):
        g = diagnose([[0, 1]], [[delta, 0]], [[-delta, delta]], 0, [1, 0])
        assert np.isclose(g['noise_gain'], 1/(np.sqrt(2)*delta))
        eps = .001
        changed = diagnose([[0, 1]], [[delta, 0]], [[-delta-eps, delta+eps]], 0, [1, 0])
        assert np.isclose(changed['value']-g['value'], eps/delta)
        print('known drop', delta, 'unit-drop error', changed['value']-g['value'])
    assert diagnose([[0,1]], [[1,1]], [[0,0]], 0, [1,1])['value'] == 0
    assert diagnose([[0,1]], [[1,1]], [[0,0]], 0, [1,0])['value'] is None
    assert not check([[1,1]], [0], [1,0])['in_row_space']  # positivity would force zero
    for bad in (dict(rates=[[1,0,2,1]]), dict(edge=-1),
                dict(edges=[[0,1],[1,0],[0,2],[2,3]]), dict(query=[1,2,3])):
        try:
            diagnose(**{**b, **bad})
        except ValueError:
            continue
        raise AssertionError(bad)
    print('PASS scalar balances, elimination, cut, sign, noise and failure cases')


if __name__ == '__main__':
    run()
