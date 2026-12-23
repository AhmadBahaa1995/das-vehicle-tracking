"""
Tests of the LTC detection and tracking pipeline (notebooks/ltc_vehicle_tracking.ipynb).

The functions are taken directly from the notebook.  The first tests use a small
simulated image and need no data; the last one runs the whole notebook on the
Zenodo sample and is skipped if the sample is not in ``data/``.
"""
import ast
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

from dastrack.io import list_input_files

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
NOTEBOOK = os.path.join(ROOT, 'notebooks', 'ltc_vehicle_tracking.ipynb')
FOOTPRINT = os.path.join(ROOT, 'dastrack', 'footprint_parameters.json')
SAMPLES = list_input_files(os.path.join(ROOT, 'data'))


def notebook_code():
    with open(NOTEBOOK, encoding='utf-8') as f:
        cells = json.load(f)['cells']
    return [''.join(c['source']) for c in cells if c['cell_type'] == 'code']


@pytest.fixture(scope='module')
def nb():
    """Imports, settings (upper-case names), functions and classes of the notebook."""
    def keep(n):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            return True
        return isinstance(n, ast.Assign) and all(
            m.id.isupper() for t in n.targets for m in ast.walk(t) if isinstance(m, ast.Name)
        ) and not any(isinstance(m, ast.Name) and m.id == 'phase' for m in ast.walk(n))
    tree = ast.parse('\n'.join(notebook_code()))
    names = {'__name__': 'notebook'}
    exec(compile(ast.Module([n for n in tree.body if keep(n)], []), NOTEBOOK, 'exec'), names)
    return names


def simulated_image(nb, vehicles, seconds=60, monitor=100):
    """Moving ridges (crossing time, km/h) on weak noise, 201 channels at 25 Hz."""
    t = np.arange(seconds * nb['FS'])[:, None] / nb['FS']
    ch = np.arange(201)[None]
    image = 0.05 * np.random.default_rng(0).random((len(t), 201))
    for t0, v in vehicles:
        image += 0.6 * np.exp(-0.5 * ((ch - monitor - v / 3.6 * (t - t0) / nb['DX']) / 2.5) ** 2)
    return np.clip(image, 0, 1)


def detect(nb, image):
    return nb['remove_repeats'](nb['find_crossings'](*nb['ltc'](image, 100)))


def test_opposing_vehicles_one_second_apart(nb):
    image = simulated_image(nb, [(30.0, 35), (31.0, -30)])
    found = detect(nb, image)
    assert len(found) == 2
    for (t, v, _), (t0, v0) in zip(found, [(30.0, 35), (31.0, -30)]):
        assert abs(t - t0) < 0.3 and abs(v - v0) <= 3


def test_vibration_on_all_channels_is_ignored(nb):
    image = simulated_image(nb, [])
    image[700:712] += 0.6
    assert detect(nb, np.clip(image, 0, 1)) == []


def test_narrow_stationary_source_gives_no_track(nb):
    """Two channels shake four times as strongly for 4 s; only the moving vehicle is reported."""
    n, fs = 60 * nb['FS_FILTER'], nb['FS_FILTER']
    t, ch = np.arange(n)[:, None] / fs, np.arange(201)[None]
    strength = 1 + 4 * np.exp(-0.5 * ((ch - 100 - 35 / 3.6 * (t - 50) / nb['DX']) / 2.5) ** 2)
    strength[20 * fs:24 * fs, 99:101] *= 4
    phase = strength * np.random.default_rng(2).normal(size=(n, 201))
    image = nb['average'](nb['vibration_image'](phase), fs // nb['FS'])
    tracks = [(c, nb['track'](image, c[0], 100, c[1])) for c in detect(nb, image)]
    vehicles = nb['check'](image, [(c, r) for c, r in tracks if r is not None])
    assert len(vehicles) == 1
    assert abs(vehicles[0][0][0] - 50) < 0.3 and abs(vehicles[0][1]['speed'] - 35) < 2


def test_track_follows_the_vehicle(nb):
    image = simulated_image(nb, [(30.0, 35)])
    (c,) = detect(nb, image)
    r = nb['track'](image, c[0], 100, c[1])
    assert abs(r['speed'] - 35) < 2
    expected = 100 + 35 / 3.6 * (r['time'] - 30.0) / nb['DX']
    assert np.abs(r['channel'] - expected).max() < 2
    assert len(nb['check'](image, [(c, r)])) == 1


def test_footprint_file(nb):
    f = nb['Footprint'](FOOTPRINT)
    assert f.shapes.shape == (len(f.places), len(f.x)) and len(f.weights) == len(f.mean) + 1


@pytest.mark.skipif(not SAMPLES, reason='sample data not downloaded (see data/README.md)')
def test_whole_notebook_on_sample(tmp_path, monkeypatch):
    monkeypatch.chdir(os.path.join(ROOT, 'notebooks'))
    code = re.sub(r'RESULTS = Path\(.*?\)', f'RESULTS = Path({str(tmp_path)!r})', '\n'.join(notebook_code()))
    names = {'__name__': 'notebook'}
    exec(compile(code, NOTEBOOK, 'exec'), names)
    vehicles = names['vehicles']
    assert len(vehicles) == 31
    assert all(10 <= abs(v['speed']) <= 80 and v['updates'] >= 5 for v in vehicles)
    assert (tmp_path / 'vehicles.csv').exists()
