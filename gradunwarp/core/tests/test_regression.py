import os

import numpy as np
from numpy.testing import assert_array_almost_equal

from gradunwarp.core.unwarp_resample import cart2sph, siemens_B
from gradunwarp.core import coeffs

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def test_siemens_B():
    gradfile = os.path.join(DATA_DIR, 'gradunwarp_coeffs.grad')

    siemens_coeffs = coeffs.get_coefficients('siemens', gradfile)
    R0 = siemens_coeffs.R0_m  * 1000

    vec = np.linspace(-300, 300, 60, dtype=np.float32)
    x, y ,z = np.meshgrid(vec, vec, vec)
    r, cos_theta, theta, phi = cart2sph(x, y, z)

    ref_b = np.load(os.path.join(DATA_DIR, 'siemens_B_output.npz'))

    for d in 'xyz':
        alpha_d = getattr(siemens_coeffs, "alpha_%s"%d)
        beta_d = getattr(siemens_coeffs, "beta_%s"%d)
        bd = siemens_B(alpha_d, beta_d, r, cos_theta, theta, phi, R0)

        # changes in legendre function is causing differences at 5th decimal
        assert_array_almost_equal(ref_b["b%s"%d], bd, decimal=5)


def test_unwarper_4d_matches_3d(tmp_path, monkeypatch):
    """A 4D series is unwarped like each of its volumes taken separately."""
    import nibabel as nib
    from gradunwarp.core.unwarp_resample import Unwarper

    monkeypatch.chdir(tmp_path)  # fullWarp_abs.nii.gz is written in the cwd
    c = coeffs.get_coefficients('siemens', os.path.join(DATA_DIR, 'gradunwarp_coeffs.grad'))
    aff = np.diag([-4., 4., 4., 1.])
    aff[:3, 3] = [30, -30, -30]
    vol = np.random.default_rng(1).random((8, 9, 6, 3)).astype(np.float32) + 1
    nib.save(nib.Nifti1Image(vol[..., 0], aff), 'in.nii.gz')

    def run(v, **kw):
        u = Unwarper(v, aff, 'siemens', c, 'in.nii.gz')
        u.numpoints = 10
        for k, val in kw.items():
            setattr(u, k, val)
        u.run()
        return u.out

    for kw in ({}, {'nojac': True}):
        out4d = run(vol, **kw)
        assert out4d.shape == vol.shape
        for t in range(vol.shape[-1]):
            assert_array_almost_equal(out4d[..., t], run(vol[..., t], **kw), decimal=6)


def test_warp_jacobian_inverted_once(tmp_path, monkeypatch):
    """With warp=True the Jacobian multiplier is inverted for every slice."""
    import nibabel as nib
    from gradunwarp.core import unwarp_resample
    from gradunwarp.core.unwarp_resample import Unwarper

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(unwarp_resample, 'eval_siemens_jacobian_mult',
                        lambda F, d: np.full(F.x.shape, 2., dtype=np.float32))
    c = coeffs.get_coefficients('siemens', os.path.join(DATA_DIR, 'gradunwarp_coeffs.grad'))
    aff = np.diag([-4., 4., 4., 1.])
    aff[:3, 3] = [20, -20, -20]
    vol = np.ones((6, 6, 5), np.float32)
    nib.save(nib.Nifti1Image(vol, aff), 'in.nii.gz')
    for warp, expected in ((False, 2.), (True, .5)):
        u = Unwarper(vol, aff, 'siemens', c, 'in.nii.gz')
        u.numpoints = 10
        u.warp = warp
        u.run()
        assert_array_almost_equal(u.vjacout, np.full(vol.shape, expected))
        # interior voxels only: edges may be sampled from outside the image
        inner = (slice(1, -1),) * 3
        assert_array_almost_equal(u.out[inner], np.full(vol[inner].shape, expected))
