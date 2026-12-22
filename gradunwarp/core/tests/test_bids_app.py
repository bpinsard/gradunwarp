import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip('bids')

from gradunwarp.core import bids_app  # noqa: E402

DATA_DIR = Path(__file__).parent / 'data'
GRAD = DATA_DIR / 'gradunwarp_coeffs.grad'


@pytest.mark.parametrize('name,expected', [
    ('sub-01_rec-ND_T1w.nii.gz', 'sub-01_rec-gradunwarp_T1w.nii.gz'),
    ('sub-01_acq-a_rec-ND_run-1_T1w.nii', 'sub-01_acq-a_rec-gradunwarp_run-1_T1w.nii'),
    ('sub-01_T1w.nii.gz', 'sub-01_rec-gradunwarp_T1w.nii.gz'),
    ('sub-01_acq-a_run-2_T2w.nii.gz', 'sub-01_acq-a_rec-gradunwarp_run-2_T2w.nii.gz'),
])
def test_output_path(name, expected):
    assert bids_app.output_path(Path('x') / name) == Path('x') / expected


def test_dwi_warning(dataset, caplog):
    dwi = dataset / 'sub-01' / 'dwi'
    dwi.mkdir()
    data = np.ones((8, 8, 8, 2), np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(dwi / 'sub-01_rec-ND_dwi.nii.gz'))
    (dwi / 'sub-01_rec-ND_dwi.bval').write_text('0 1000\n')
    (dwi / 'sub-01_rec-ND_dwi.bvec').write_text('0 1\n0 0\n0 0\n')
    assert bids_app.is_dwi(dwi / 'sub-01_rec-ND_dwi.nii.gz')
    assert not bids_app.is_dwi(dwi / 'sub-01_rec-ND_T1w.nii.gz')
    assert bids_app.main([str(dataset), '-g', str(GRAD), '--dry-run']) == 0
    assert 'b-values' in caplog.text
    assert caplog.text.count('NOT corrected') == 1  # warned once


def test_parse_query():
    from bids.layout import Query
    assert bids_app.parse_query(None) == {'reconstruction': ['ND']}
    q = bids_app.parse_query(['suffix=T1w,T2w', 'run=none', 'subject=01'])
    assert q == {'suffix': ['T1w', 'T2w'], 'run': [Query.NONE], 'subject': ['01']}
    with pytest.raises(Exception):
        bids_app.parse_query(['nonsense'])


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'ds'
    anat = root / 'sub-01' / 'anat'
    anat.mkdir(parents=True)
    (root / 'dataset_description.json').write_text(
        json.dumps({'Name': 'x', 'BIDSVersion': '1.9.0'}))
    aff = np.diag([4., 4., 4., 1.])
    aff[:3, 3] = -60
    rng = np.random.default_rng(0)
    for name in ('sub-01_rec-ND_T1w', 'sub-01_rec-other_T2w'):
        data = rng.random((8, 8, 8)).astype(np.float32) + 1
        nib.save(nib.Nifti1Image(data, aff), str(anat / (name + '.nii.gz')))
        (anat / (name + '.json')).write_text(
            json.dumps({'Manufacturer': 'Siemens'}))
    # 4D image
    func = root / 'sub-01' / 'func'
    func.mkdir()
    bold = rng.random((8, 8, 8, 3)).astype(np.float32) + 1
    hdr = nib.Nifti1Image(bold, aff).header
    hdr.set_zooms((4., 4., 4., 2.))
    nib.save(nib.Nifti1Image(bold, aff, hdr),
             str(func / 'sub-01_task-x_rec-ND_bold.nii.gz'))
    return root


def test_dry_run(dataset, capsys):
    rc = bids_app.main([str(dataset), '-g', str(GRAD), '--dry-run'])
    assert rc == 0
    out = capsys.readouterr().out
    assert 'sub-01_rec-gradunwarp_T1w.nii.gz' in out
    assert 'T2w' not in out
    assert not list(dataset.rglob('*gradunwarp*'))


def test_end_to_end(dataset, tmp_path, monkeypatch):
    anat = dataset / 'sub-01' / 'anat'
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    args = [str(dataset), '-g', str(GRAD), '--numpoints', '10']
    assert bids_app.main(args) == 0

    out = anat / 'sub-01_rec-gradunwarp_T1w.nii.gz'
    assert out.exists()
    # the original and unselected inputs are untouched / not processed
    assert (anat / 'sub-01_rec-ND_T1w.nii.gz').exists()
    assert not (anat / 'sub-01_rec-gradunwarp_T2w.nii.gz').exists()
    # 4D image: all volumes processed, header (TR) preserved
    bold = nib.load(str(dataset / 'sub-01' / 'func' /
                        'sub-01_task-x_rec-gradunwarp_bold.nii.gz'))
    assert bold.shape == (8, 8, 8, 3)
    assert bold.header.get_zooms()[3] == 2.
    # no stray file in the working directory
    assert not list(cwd.iterdir())

    img, ref = nib.load(str(out)), nib.load(str(anat / 'sub-01_rec-ND_T1w.nii.gz'))
    assert img.shape == ref.shape
    np.testing.assert_allclose(img.affine, ref.affine)
    meta = json.loads((anat / 'sub-01_rec-gradunwarp_T1w.json').read_text())
    assert meta['Manufacturer'] == 'Siemens'
    assert meta['GradientUnwarp']['Software'] == 'gradunwarp'

    # existing outputs are kept unless --overwrite
    mtime = out.stat().st_mtime_ns
    assert bids_app.main(args) == 0
    assert out.stat().st_mtime_ns == mtime
    assert bids_app.main(args + ['--overwrite']) == 0
    assert out.stat().st_mtime_ns != mtime

    # a custom query selects other files
    assert bids_app.main(args + ['-q', 'reconstruction=other']) == 0
    assert (anat / 'sub-01_rec-gradunwarp_T2w.nii.gz').exists()
