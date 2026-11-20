"""Tests for the ground-based light curve reader in src/io/read_gb.py.

Every file format is written to a temporary directory from the same synthetic light
curve, in the layout the corresponding instrument really uses, so the tests pin down the
header and file name handling without needing the observations themselves.
"""
import warnings

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from numpy.testing import assert_allclose

import helpers  # noqa: F401 (sets sys.path)
from src.io.read_gb import _load_frame, _parse_name, PASSBANDS, read_gb, read_lc, read_muscat2

T0, P = 2460000.5, 3.4
ZE, PR = [T0, T0 + 1.3], [P, 7.1]


def light_curve(tc=T0, n=120, seed=0):
    rng = np.random.default_rng(seed)
    time = tc + np.linspace(-0.08, 0.08, n)
    flux = 2.5 * (1.0 + 1e-3 * rng.standard_normal(n))
    err = np.full(n, 2.5e-3)
    airmass = 1.2 + 3.0 * (time - tc) ** 2
    fwhm = 4.0 + 0.3 * rng.standard_normal(n)
    sky = 500.0 + 20.0 * rng.standard_normal(n)
    return time, flux, err, airmass, fwhm, sky


def write_aij(path, tc=T0, exptime=180.0, index_column=False, seed=0):
    """An AstroImageJ measurements table: tab separated, text label in every row."""
    time, flux, err, airmass, fwhm, sky = light_curve(tc, seed=seed)
    names = ['Label', 'slice', 'JD_SOBS', 'BJD_TDB', 'AIRMASS', 'EXPTIME', 'FWHM_Mean',
             'rel_flux_T1', 'rel_flux_err_T1', 'Sky/Pixel_T1']
    lines = ['\t'.join(([' '] if index_column else []) + names)]
    for i in range(time.size):
        row = [f'img {i:03d}_out.fits', str(i + 1), 'NaN', f'{time[i]:.6f}', f'{airmass[i]:.6f}',
               f'{exptime:.3f}', f'{fwhm[i]:.6f}', f'{flux[i]:.6f}', f'{err[i]:.6f}', f'{sky[i]:.4f}']
        lines.append('\t'.join(([str(i + 1)] if index_column else []) + row))
    path.write_text('\n'.join(lines) + '\n')
    return time, flux


# ----------------------------------------------------------------------
# File names
# ----------------------------------------------------------------------
@pytest.mark.parametrize('name, sector, instrument, passband', [
    ('TIC68035559-01_20240418_LCO-McD-1m0_gp_measurements.tbl', 20240418, 'LCO-McD-1m0', 'g'),
    ('TIC_152563846-01_20230430_LCO-SSO-1m0_ip_11pix_measurements.tbl', 20230430, 'LCO-SSO-1m0', 'i'),
    ('TIC418255064.01_20250127_Brierfield036m_Rc__measurements.tbl', 20250127, 'Brierfield036m', 'r'),
    ('TIC_20318757-02_20220409_LCO-CTIO-1m0-ip_20pix_measurements.xls', 20220409, 'LCO-CTIO-1m0', 'i'),
    ('TOI_1266b_UT20220126_MuSCAT3_z_detrended_light_curve.csv', 20220126, 'MuSCAT3', 'zs'),
    ('TIC54962195-02_20200324_muscat_g_measurements.csv', 20200324, 'muscat', 'g'),
    ('TOI-663_2021-03-13_T2_ExTrA.txt', 20210313, 'T2', None),
    ('lightcurve.txt', None, None, None),
])
def test_parse_name(tmp_path, name, sector, instrument, passband):
    assert _parse_name(tmp_path / name, PASSBANDS) == dict(sector=sector, instrument=instrument,
                                                           passband=passband)


# ----------------------------------------------------------------------
# Table formats
# ----------------------------------------------------------------------
def test_aij_table(tmp_path):
    f = tmp_path / 'TIC1-01_20230225_LCO-CTIO-1m0_ip_measurements.tbl'
    time, flux = write_aij(f)
    lc = read_lc(f, ZE, PR)
    assert_allclose(lc.time, time)
    assert_allclose(lc.flux, flux / np.median(flux), rtol=1e-6)
    assert lc.passband == ('i',) and lc.instrument == 'LCO-CTIO-1m0' and lc.sector == 20230225
    assert lc.pids == (0,)
    assert tuple(lc.covariate_names) == ('airmass', 'fwhm', 'sky')
    assert_allclose(lc.covariates.mean(0), 0.0, atol=1e-10)
    assert_allclose(lc.covariates.std(0), 1.0)
    assert_allclose(lc.exptime, 180.0 / 86400.0)
    assert lc.nsamples == 3


def test_aij_table_with_an_unnamed_index_column(tmp_path):
    f = tmp_path / 'TIC1-01_20230225_SaintEx_z_Measurements.txt'
    time, _ = write_aij(f, index_column=True)
    lc = read_lc(f, ZE, PR)
    assert_allclose(lc.time, time)
    assert lc.passband == ('zs',)


def test_all_nan_column_is_skipped(tmp_path):
    """AIJ writes columns such as JD_SOBS as all-NaN; they must not shadow a good one."""
    f = tmp_path / 'TIC1-01_20230225_LCO_ip_measurements.tbl'
    write_aij(f)
    df = _load_frame(f)
    assert 'jd_sobs' in df.columns and 'bjd_tdb' in df.columns


def test_muscat_csv(tmp_path):
    time, flux, err, airmass, fwhm, _ = light_curve()
    f = tmp_path / 'TIC1-02_20200324_muscat_r_measurements.csv'
    Table([time, flux, err, airmass, fwhm],
          names=['BJD_TDB', 'Flux', 'Err', 'Airmass', 'FWHM(pix)']).write(f, format='ascii.csv')
    lc = read_lc(f, ZE, PR)
    assert lc.passband == ('r',)
    assert tuple(lc.covariate_names) == ('airmass', 'fwhm')
    assert lc.exptime == 0.0 and lc.nsamples == 1


def test_hash_header_and_headerless_tables(tmp_path):
    time, flux, err, airmass, fwhm, sky = light_curve()
    f1 = tmp_path / 'TIC1-01_20200428_PEST_Rc_detrend.txt'
    with open(f1, 'w') as f:
        f.write('#BJD_TDB   flux flux_err   fwhm airmass   sky\n')
        for row in zip(time, flux, err, fwhm, airmass, sky):
            f.write(' '.join(f'{v:.7f}' for v in row) + '\n')
    f2 = tmp_path / 'TIC1-01_20200428_PEST_Rc_data.txt'
    np.savetxt(f2, np.c_[time, flux, err], fmt='%.7f')
    a, b = read_lc(f1, ZE, PR), read_lc(f2, ZE, PR)
    assert_allclose(a.time, b.time)
    assert_allclose(a.flux, b.flux)
    assert a.passband == b.passband == ('r',)
    assert a.ncov == 3 and b.ncov == 0


def test_comma_header_over_tab_data(tmp_path):
    """ExTrA: the header and the rows use different separators, and no passband token."""
    time, flux, err, airmass, _, sky = light_curve()
    f = tmp_path / 'TOI-1_2021-03-13_T2_ExTrA.txt'
    with open(f, 'w') as fh:
        fh.write('# BJD_TDB, flux, sigma flux, airmass, background\n')
        for row in zip(time, flux, err, airmass, sky):
            fh.write('\t'.join(f'{v:.6f}' for v in row) + '\n')
    with pytest.raises(ValueError, match='passband'):
        read_lc(f, ZE, PR)
    lc = read_lc(f, ZE, PR, passband='ExTrA', instrument='ExTrA')
    assert lc.passband == ('ExTrA',) and lc.instrument == 'ExTrA' and lc.sector == 20210313
    assert tuple(lc.covariate_names) == ('airmass', 'sky')


def test_space_aligned_header_with_units(tmp_path):
    """TRAPPIST: names carry a parenthesised unit separated by a space."""
    time, flux, err, airmass, fwhm, sky = light_curve()
    f = tmp_path / 'TIC_1.01_20200401_TRAPPIST-North_V_measurements.txt'
    with open(f, 'w') as fh:
        fh.write('    BJD (d)        RFlux     Err_RFlux  dX(pix) dY(pix)  airmass   FWHM   backg   Texp(s)\n')
        for i in range(time.size):
            fh.write('\t'.join(f'{v:.6f}' for v in (time[i], flux[i], err[i], 0.0, 0.0, airmass[i],
                                                     fwhm[i], sky[i], 60.0)) + '\n')
    lc = read_lc(f, ZE, PR)
    assert lc.passband == ('V',) and lc.instrument == 'TRAPPIST-North'
    assert_allclose(lc.time, time)
    assert_allclose(lc.exptime, 60.0 / 86400.0)


def test_truncated_dates_need_an_offset(tmp_path):
    time, flux, err, *_ = light_curve()
    f = tmp_path / 'TIC1-01_20230620_ASTEP-ANTARCTICA_B_measurements.csv'
    Table([time - 2460000.0, flux, err], names=['BJD', 'FLUX', 'ERRFLUX']).write(f, format='ascii.csv')
    with pytest.raises(ValueError, match='time_offset'):
        read_lc(f, ZE, PR)
    lc = read_lc(f, ZE, PR, time_offset=2460000.0)
    assert_allclose(lc.time, time, atol=1e-6)
    assert lc.passband == ('B',) and lc.pids == (0,)


# ----------------------------------------------------------------------
# Uncertainties, planet ids
# ----------------------------------------------------------------------
def test_error_sources(tmp_path):
    f = tmp_path / 'TIC1-01_20230225_LCO_ip_measurements.tbl'
    _, flux = write_aij(f)
    fn = flux / np.median(flux)
    assert_allclose(read_lc(f, ZE, PR).error, np.diff(fn).std() / np.sqrt(2), rtol=1e-5)
    assert_allclose(read_lc(f, ZE, PR, errors='file').error, 2.5e-3 / np.median(flux), rtol=1e-5)
    with pytest.raises(ValueError, match='errors'):
        read_lc(f, ZE, PR, errors='nope')


def test_pids_come_from_the_ephemeris_not_the_name(tmp_path):
    """The '-01' in the name is a TOI number; the light curve covers planet 1's transit."""
    f = tmp_path / 'TIC1-01_20230301_LCO_ip_measurements.tbl'
    write_aij(f, tc=ZE[1] + 4 * PR[1])
    assert read_lc(f, ZE, PR).pids == (1,)


def test_padding_catches_a_displaced_transit(tmp_path):
    f = tmp_path / 'TIC1-01_20230301_LCO_ip_measurements.tbl'
    write_aij(f, tc=T0 + 0.1)                  # the predicted centre is 0.02 d before the start
    assert read_lc(f, ZE, PR).pids == ()
    assert read_lc(f, ZE, PR, padding=1.0).pids == (0,)


# ----------------------------------------------------------------------
# MuSCAT2
# ----------------------------------------------------------------------
def write_muscat2(path, night='230701', tc=T0):
    time, flux, *_ = light_curve(tc)
    hdus = [fits.PrimaryHDU(header=fits.Header({'NIGHT': night}))]
    for pb in ('g', 'z_s'):
        h = fits.table_to_hdu(Table([time, flux / 2.5, flux, flux * 0 + 1],
                                    names=['time_bjd', 'flux', 'flux_rel', 'baseline']))
        h.name, h.header['FILTER'] = f'flux_{pb}', pb
        a = fits.table_to_hdu(Table([1.2 + (time - tc), np.sin(40 * time)], names=['airmass', 'xshift']))
        a.name = f'aux_{pb}'
        hdus += [h, a]
    fits.HDUList(hdus).writeto(path)
    return time


def test_muscat2(tmp_path):
    f = tmp_path / 'toi00001.01_230701_chromatic_k.fits'
    time = write_muscat2(f)
    lcs = read_muscat2(f, ZE, PR)
    assert [lc.passband for lc in lcs] == [('g',), ('zs',)]
    assert all(lc.instrument == 'MuSCAT2' and lc.sector == 20230701 and lc.pids == (0,) for lc in lcs)
    assert tuple(lcs[0].covariate_names) == ('airmass', 'xshift')
    assert_allclose(lcs[0].exptime, np.median(np.diff(time)))


# ----------------------------------------------------------------------
# read_gb
# ----------------------------------------------------------------------
@pytest.fixture
def gbdir(tmp_path):
    d = tmp_path / 'gb'
    (d / 'lco').mkdir(parents=True)
    (d / '.ipynb_checkpoints').mkdir()
    write_aij(d / 'lco' / 'TIC1-01_20230225_LCO-CTIO-1m0_zs_measurements.tbl', T0, seed=1)
    write_aij(d / 'lco' / 'TIC1-01_20230225_LCO-CTIO-1m0_gp_measurements.tbl', T0, seed=2)
    write_aij(d / 'lco' / 'TIC1-01_20230304_LCO-SSO-1m0_gp_measurements.tbl', T0 + 2 * P, seed=3)
    write_aij(d / 'TIC1-02_20230310_KUO_R_measurements.tbl', T0 + 1.0, seed=4)     # no transit
    write_aij(d / '.ipynb_checkpoints' / 'TIC1-01_20230225_LCO_gp_measurements-checkpoint.tbl')
    (d / 'TIC1-01_20230225_LCO-CTIO-1m0_gp_lightcurve.png').write_bytes(b'\x89PNG')
    write_muscat2(d / 'toi00001.01_230701_chromatic_k.fits', tc=T0 + 5 * P)
    return d


def test_read_gb_orders_blue_to_red_then_by_time(gbdir):
    g = read_gb(gbdir, ZE, PR)
    assert g.size == 6
    assert g.passband_names == ['g', 'r', 'zs']
    gt = [lc.time.min() for lc in g if lc.passband == ('g',)]
    assert gt == sorted(gt)
    assert len(set(g.wnids)) == g.size          # every light curve has its own white noise


def test_read_gb_filters(gbdir):
    assert read_gb(gbdir, ZE, PR, drop_empty=True).size == 5
    assert read_gb(gbdir, ZE, PR, instruments=['lco']).size == 3
    assert read_gb(gbdir, ZE, PR, exclude=['*KUO*', 'toi00001.01_230701_chromatic_k.fits']).size == 3
    assert read_gb(gbdir, ZE, PR, recursive=False).size == 3
    assert read_gb(gbdir / '.ipynb_checkpoints', ZE, PR).size == 1


def test_read_gb_unreadable_file_policy(gbdir):
    (gbdir / 'notes.txt').write_text('observed under thin cirrus\nseeing poor\n')
    with pytest.raises(ValueError, match='notes.txt'):
        read_gb(gbdir, ZE, PR)
    with pytest.warns(UserWarning, match='Skipping notes.txt'):
        assert read_gb(gbdir, ZE, PR, on_error='warn').size == 6
    with pytest.raises(ValueError, match='on_error'):
        read_gb(gbdir, ZE, PR, on_error='ignore')


def test_read_gb_warns_about_a_second_reduction_of_a_night(gbdir):
    src = gbdir / 'lco' / 'TIC1-01_20230225_LCO-CTIO-1m0_gp_measurements.tbl'
    (gbdir / 'lco' / 'TIC1-01_20230225_LCO-CTIO-1m0_gp_12px_measurements.tbl').write_text(src.read_text())
    with pytest.warns(UserWarning, match='two reductions'):
        read_gb(gbdir, ZE, PR)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        read_gb(gbdir, ZE, PR, check_duplicates=False)


def test_read_gb_of_an_empty_directory(tmp_path):
    assert read_gb(tmp_path, ZE, PR).size == 0
    with pytest.raises(ValueError, match='not a directory'):
        read_gb(tmp_path / 'missing', ZE, PR)
