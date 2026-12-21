#!/usr/bin/env python
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the gradunwarp package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""BIDS-app command line interface for gradunwarp.

Selects the images of a BIDS dataset matching a query (by default
``reconstruction=ND``, i.e. ``rec-ND`` images that were not distortion
corrected on the scanner), unwarps them and writes the result next to
the input, with ``rec-gradunwarp`` replacing ``rec-ND``.
"""
import argparse
import contextlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from gradunwarp.core import coeffs as coeffs_mod
from gradunwarp.core import globals
from gradunwarp.core.unwarp_resample import Unwarper

log = globals.get_logger()

OUTPUT_REC = 'gradunwarp'
DEFAULT_QUERY = {'reconstruction': ['ND']}
NIFTI_EXTENSIONS = ['.nii', '.nii.gz']
# Entities that follow ``rec`` in the BIDS filename order, used to insert
# ``rec-`` at a valid position when the input has no ``rec`` entity.
ENTITIES_AFTER_REC = (
    'dir', 'run', 'mod', 'echo', 'flip', 'inv', 'mt', 'part', 'proc',
    'hemi', 'space', 'split', 'recording', 'chunk', 'res', 'den', 'label',
    'desc',
)
# companion files copied alongside the unwarped image
COMPANION_EXTENSIONS = ('.json', '.bval', '.bvec')


def parse_query(items):
    """Turn ``['key=a,b', ...]`` into a pybids query dictionary.

    ``key=none`` selects files that do *not* have the entity and
    ``key=any`` files that have it, whatever its value.
    """
    from bids.layout import Query

    if not items:
        return {k: list(v) for k, v in DEFAULT_QUERY.items()}
    query = {}
    for item in items:
        key, sep, value = item.partition('=')
        if not sep or not key or not value:
            raise argparse.ArgumentTypeError(
                'invalid query %r, expected KEY=VALUE[,VALUE...]' % item)
        values = []
        for v in value.split(','):
            if v.lower() == 'none':
                v = Query.NONE
            elif v.lower() == 'any':
                v = Query.ANY
            values.append(v)
        query.setdefault(key, []).extend(values)
    return query


def output_path(path):
    """Return the path of the unwarped counterpart of ``path``."""
    path = Path(path)
    name = path.name
    if re.search(r'_rec-[^_.]+', name):
        new = re.sub(r'_rec-[^_.]+', '_rec-%s' % OUTPUT_REC, name, count=1)
    else:
        stem, _, ext = name.partition('.')
        parts = stem.split('_')
        suffix = parts.pop()
        idx = len(parts)
        for i, part in enumerate(parts):
            if part.split('-')[0] in ENTITIES_AFTER_REC:
                idx = i
                break
        parts.insert(idx, 'rec-%s' % OUTPUT_REC)
        new = '_'.join(parts + [suffix]) + '.' + ext
    return path.with_name(new)


def companion(path, ext):
    """Path of the file sharing ``path``'s name with extension ``ext``."""
    name = re.sub(r'\.nii(\.gz)?$', ext, Path(path).name)
    return Path(path).with_name(name)


@contextlib.contextmanager
def scratch_cwd():
    """Run in a throw-away directory.

    ``Unwarper.run`` writes ``fullWarp_abs.nii.gz`` in the working
    directory, which must not pollute the dataset.
    """
    prev = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='gradunwarp-') as tmp:
        os.chdir(tmp)
        try:
            yield tmp
        finally:
            os.chdir(prev)


def unwarp_image(infile, outfile, vendor, coeffs, args):
    """Unwarp ``infile`` into ``outfile`` (a NIfTI file)."""
    img = nib.load(str(infile))
    vol = np.asanyarray(img.dataobj)
    unwarper = Unwarper(vol, img.affine, vendor, coeffs, str(Path(infile).resolve()))
    unwarper.warp = args.warp
    unwarper.nojac = args.nojac
    unwarper.order = args.interp_order
    if args.fovmin is not None:
        unwarper.fovmin = args.fovmin
    if args.fovmax is not None:
        unwarper.fovmax = args.fovmax
    if args.numpoints is not None:
        unwarper.numpoints = args.numpoints
    with scratch_cwd():
        unwarper.run()
    if not hasattr(unwarper, 'out'):
        raise NotImplementedError(
            'unwarping is not implemented for vendor %r' % vendor)

    header = img.header.copy()
    header.set_data_dtype(np.float32)
    out = nib.Nifti1Image(unwarper.out.astype(np.float32), img.affine, header)
    out.header.set_slope_inter(None, None)
    # write atomically so an interrupted run never leaves a partial output
    tmp = outfile.with_name('.tmp-' + outfile.name)
    nib.save(out, str(tmp))
    os.replace(tmp, outfile)


def write_companions(infile, outfile, vendor, args):
    """Copy sidecars (adding provenance to the JSON) and bval/bvec files."""
    for ext in COMPANION_EXTENSIONS:
        src, dst = companion(infile, ext), companion(outfile, ext)
        if not src.exists():
            continue
        if ext != '.json':
            shutil.copyfile(src, dst)
            continue
        with open(src) as f:
            meta = json.load(f)
        meta['GradientUnwarp'] = {
            'Software': 'gradunwarp',
            'Version': globals.VERSION,
            'Vendor': vendor,
            'Direction': 'warp' if args.warp else 'unwarp',
            'JacobianIntensityCorrection': not args.nojac,
            'InterpolationOrder': args.interp_order,
        }
        meta.setdefault('Sources', []).append(
            'bids::' + str(infile.name))
        with open(dst, 'w') as f:
            json.dump(meta, f, indent=2)
            f.write('\n')


def infer_vendor(path):
    """Guess the vendor from the ``Manufacturer`` field of the sidecar."""
    sidecar = companion(path, '.json')
    if sidecar.exists():
        with open(sidecar) as f:
            manufacturer = json.load(f).get('Manufacturer', '').lower()
        for vendor in ('siemens', 'ge'):
            if manufacturer.startswith(vendor):
                return vendor
    return None


DWI_WARNING = (
    'DWI input (%s): the images are unwarped, but the .bval/.bvec files are '
    'copied unchanged. Gradient non-linearity also alters the effective '
    'b-values and gradient directions locally, which is NOT corrected here; '
    'use a tool that models it (e.g. QSIPrep with --gradient-file) for '
    'diffusion analyses.')


def is_dwi(path):
    return re.search(r'_dwi\.nii(\.gz)?$', Path(path).name) is not None


def get_parser():
    p = argparse.ArgumentParser(
        prog='gradunwarp-bids',
        description='Apply gradient non-linearity unwarping to the images of '
                    'a BIDS dataset. Outputs are written next to their input '
                    'with the "rec-%s" entity.' % OUTPUT_REC)
    p.add_argument('--version', '-v', action='version', version=globals.VERSION)
    p.add_argument('bids_dir', type=Path, help='root of the BIDS dataset')
    coef_grp = p.add_mutually_exclusive_group(required=True)
    coef_grp.add_argument('-g', '--gradfile', type=Path,
                          help='the .grad coefficient file')
    coef_grp.add_argument('-c', '--coeffile', type=Path,
                          help='the .coef coefficient file')
    p.add_argument('--vendor', choices=['siemens', 'ge'], default=None,
                   help='scanner vendor (default: from the "Manufacturer" '
                        'field of each sidecar, else siemens)')
    p.add_argument('-q', '--query', action='append', metavar='ENTITY=VALUE[,VALUE]',
                   help='BIDS entity query selecting the images to process '
                        '(repeatable, e.g. -q suffix=T1w,T2w -q subject=01). '
                        'Use "none"/"any" as value to require the absence/'
                        'presence of an entity. Replaces the default '
                        '"reconstruction=ND".')
    p.add_argument('--overwrite', action='store_true',
                   help='recompute outputs that already exist')
    p.add_argument('--dry-run', action='store_true',
                   help='only list the planned inputs and outputs')
    p.add_argument('-w', '--warp', action='store_true',
                   help='warp instead of unwarping')
    p.add_argument('-n', '--nojacobian', dest='nojac', action='store_true',
                   help='do not perform Jacobian intensity correction')
    p.add_argument('--fovmin', type=float,
                   help='minimum extent of the harmonics grid in meters')
    p.add_argument('--fovmax', type=float,
                   help='maximum extent of the harmonics grid in meters')
    p.add_argument('--numpoints', type=int,
                   help='number of grid points in each direction')
    p.add_argument('--interp_order', type=int, default=1, choices=range(1, 5),
                   help='interpolation order (1..4), 1 (linear) by default')
    p.add_argument('--verbose', action='store_true')
    return p


def select_images(bids_dir, query):
    """Return the sorted NIfTI files of ``bids_dir`` matching ``query``."""
    from bids import BIDSLayout

    layout = BIDSLayout(bids_dir, validate=False)
    query = dict(query)
    query.setdefault('extension', NIFTI_EXTENSIONS)
    return sorted(Path(f.path) for f in layout.get(return_type='object', **query))


def main(argv=None):
    args = get_parser().parse_args(argv)
    log.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    for f in (args.gradfile, args.coeffile):
        if f is not None and not f.exists():
            log.error('%s not found', f)
            return 2
    if not args.bids_dir.is_dir():
        log.error('%s is not a directory', args.bids_dir)
        return 2

    try:
        query = parse_query(args.query)
    except argparse.ArgumentTypeError as e:
        log.error(str(e))
        return 2
    try:
        images = select_images(args.bids_dir, query)
    except ImportError:
        log.error('PyBIDS is required: pip install "gradunwarp[bids]"')
        return 2

    coeffs_cache = {}
    dwi_warned = False
    failures = 0
    done = 0
    log.info('%d image(s) match the query', len(images))
    for infile in images:
        outfile = output_path(infile)
        if outfile == infile:
            continue
        if outfile.exists() and not args.overwrite:
            log.info('skipping %s: %s exists', infile.name, outfile.name)
            continue
        vendor = args.vendor or infer_vendor(infile) or 'siemens'
        if is_dwi(infile) and not dwi_warned:
            log.warning(DWI_WARNING, infile.name)
            dwi_warned = True
        if args.dry_run:
            print('%s -> %s (%s)' % (infile, outfile, vendor))
            continue
        try:
            ndim = len(nib.load(str(infile)).shape)
            if ndim < 3:
                log.warning('skipping %s: not a 3D/4D image', infile.name)
                continue
            if vendor not in coeffs_cache:
                coeffs_cache[vendor] = coeffs_mod.get_coefficients(
                    vendor, str(args.gradfile or args.coeffile))
            log.info('unwarping %s -> %s', infile.name, outfile.name)
            unwarp_image(infile, outfile, vendor, coeffs_cache[vendor], args)
            write_companions(infile, outfile, vendor, args)
            done += 1
        except Exception:
            log.exception('failed to process %s', infile)
            failures += 1
    log.info('%d image(s) written, %d failure(s)', done, failures)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
