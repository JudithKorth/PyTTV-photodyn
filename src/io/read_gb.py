"""Ground-based light curve reader returning PyTransit `LCData` objects.

A sibling of `read_tess`, `read_kepler` and `read_cheops` for the follow-up photometry
that arrives as one text table per night, plus the MuSCAT2 pipeline's FITS products.
Where the space-mission readers can rely on a fixed file format, ground-based data comes
in whatever shape the observer exported, so this reader works from two vocabularies
rather than from a format list:

*column names*
    The time, flux, uncertainty, covariate and exposure-time columns are found by name
    among the candidates in `TIME_COLUMNS`, `FLUX_COLUMNS`, `ERROR_COLUMNS`,
    `COVARIATE_COLUMNS` and `EXPTIME_COLUMNS`, compared case-insensitively. This covers
    AstroImageJ measurement tables (``rel_flux_T1``), MuSCAT/MuSCAT3 CSVs (``Flux``),
    PEST, TRAPPIST, ASTEP and ExTrA tables, and headerless three-column files.

*file name tokens*
    The TFOP convention ``TIC<id>-<pp>_<YYYYMMDD>_<observatory>_<filter>_...`` puts the
    night, the instrument and the passband in the name. They are matched by *value*
    rather than by position, because real names drift: a ``TIC_<id>`` prefix or an extra
    aperture token shifts everything after it.

Whatever the name does not provide can be given explicitly, so a directory of files that
follow no convention is read by naming its passband and instrument::

    lcs = read_gb('data/gb/lco', zero_epochs, periods)
    lcs += read_gb('data/gb/ExTrA', zero_epochs, periods, passband='ExTrA', instrument='ExTrA')

The planet number in a TFOP file name is the TOI catalogue number, which need not match
the planet's index in the fit. The planet ids (`pids`) are therefore computed from the
ephemerides, as `read_tess` and `read_cheops` do: a planet transits in a light curve if
its predicted transit centre falls inside it.
"""

import re
import warnings
from fnmatch import fnmatch
from math import ceil
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence, Union

import pandas as pd
from astropy.io import fits
from astropy.table import Table
from numpy import column_stack, diff, floor, full_like, isfinite, median, ndarray, sqrt, zeros

from pytransit.utils.io.lcdata import LCData, LCDataGroup

from ._common import _check_ephemerides, _transiting_planets

__all__ = ['read_gb', 'read_lc', 'read_muscat2', 'PASSBANDS', 'PASSBAND_ORDER']


# File name vocabulary
# --------------------

#: File name token (or MuSCAT2 FILTER keyword) -> passband name. The Cousins bands are
#: folded into their Sloan neighbours to keep the number of limb darkening pairs down;
#: override this through the `passband_map` argument if the fit should keep them apart.
PASSBANDS = {'U': 'U', 'B': 'B', 'V': 'V',
             'gp': 'g', 'g': 'g',
             'rp': 'r', 'r': 'r', 'R': 'r', 'Rc': 'r',
             'ip': 'i', 'i': 'i', 'I': 'i', 'Ic': 'i',
             'zs': 'zs', 'z_s': 'zs', 'z': 'zs', 'zp': 'zs',
             'clear': 'clear'}

#: Passbands blue to red. `LCDataGroup.passband_names` follows insertion order, so
#: `read_gb` sorts by this; passbands missing from it sort last, alphabetically.
PASSBAND_ORDER = ('U', 'B', 'g', 'V', 'r', 'i', 'zs', 'clear')

#: Suffixes `read_gb` treats as light curves. Everything else in a directory (plots,
#: notebooks, reports) is ignored without comment.
TABLE_SUFFIXES = ('.tbl', '.xls', '.txt', '.csv', '.dat')
FITS_SUFFIXES = ('.fits',)


# Column vocabulary
# -----------------
# All compared case-insensitively, best candidate first.

TIME_COLUMNS = ('bjd_tdb', 'bjd_tdb_mobs', 'bjd_mobs', 'bjd', 'bjd (d)', 'time_bjd', 'time')
FLUX_COLUMNS = ('rel_flux_t1', 'flux', 'rflux', 'detrended_flux')
ERROR_COLUMNS = ('rel_flux_err_t1', 'flux_err', 'err', 'errflux', 'err_rflux', 'sigma flux',
                 'ferr')

#: Canonical covariate name -> column candidates. Not every instrument has all of them,
#: so the covariate matrices are ragged across a group, which `LSTSQBaseline` handles.
COVARIATE_COLUMNS = {'airmass': ('airmass', 'air'),
                     'fwhm': ('fwhm_mean', 'fwhm(pix)', 'fwhm'),
                     'sky': ('sky/pixel_t1', 'sky', 'backg', 'background')}

#: Exposure time columns, all in seconds.
EXPTIME_COLUMNS = ('exptime', 'exposure', 'texp(s)')


# Table loading
# -------------

def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _split(line: str) -> list:
    """Split a line on tabs if it has any, else on commas, else on whitespace."""
    line = line.rstrip('\r\n')
    if '\t' in line:
        return [t.strip() for t in line.split('\t')]
    if ',' in line:
        return [t.strip() for t in line.split(',')]
    return line.split()


def _load_frame(path: Path) -> pd.DataFrame:
    """Read a text table into a DataFrame with lower-cased column names.

    The header and the data rows are split independently, because they do not always
    agree: ExTrA writes a comma-separated header over tab-separated data, and TRAPPIST a
    space-aligned header whose names contain spaces. A header is the last non-numeric
    line before the data, with or without a leading '#'. A file with no header at all
    must have three columns, taken as time, flux and uncertainty.
    """
    with open(path, errors='replace') as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]

    # Leading '#' lines are comments, the last of which may be the header. The first line
    # after them is the header unless it is all numbers. Data rows cannot be told from a
    # header by content alone further down: AstroImageJ rows start with a text label.
    header, nskip = None, 0
    while nskip < len(lines) and lines[nskip].lstrip().startswith('#'):
        header, nskip = lines[nskip], nskip + 1
    if nskip < len(lines) and not all(_is_number(t) for t in _split(lines[nskip]) if t):
        header, nskip = lines[nskip], nskip + 1
    data = lines[nskip:]
    if not data:
        raise ValueError(f"No data rows in {path.name!r}.")

    rows = [_split(ln) for ln in data]
    ncol = len(rows[0])
    rows = [r for r in rows if len(r) == ncol]

    if header is None:
        if ncol != 3:
            raise ValueError(f"{path.name!r} has no header and {ncol} columns; only a "
                             f"headerless (time, flux, error) table can be read.")
        names = ['bjd_tdb', 'flux', 'flux_err']
    else:
        h = header.lstrip('#')
        if '\t' in h or ',' in h:
            names = _split(h)
        else:
            # Space-aligned header: keep a parenthesised unit with its name ('BJD (d)').
            names = re.split(r'\s+(?!\()', h.strip())
        if len(names) != ncol:
            raise ValueError(f"The header of {path.name!r} names {len(names)} columns but "
                             f"the data has {ncol}.")
        names = [n.lower() if n else f'_c{i}' for i, n in enumerate(names)]

    df = pd.DataFrame(rows, columns=names)
    return df.loc[:, ~df.columns.duplicated()]


def _first_column(df: pd.DataFrame, candidates: Sequence[str]):
    """The first candidate column that exists and is not entirely NaN, as floats."""
    for c in candidates:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors='coerce').to_numpy(float)
            if isfinite(v).any():
                return v
    return None


# File name parsing
# -----------------

def _parse_name(path: Path, passbands: Mapping[str, str]) -> dict:
    """Night, instrument and passband from a file name, each `None` if not found.

    The night is the first ``YYYYMMDD`` token (optionally prefixed with ``UT``) or
    ``YYYY-MM-DD`` token, the instrument the token following it, and the passband the
    first later token found in `passbands`. A passband glued to the instrument with a
    hyphen ('LCO-CTIO-1m0-ip') is found by splitting the tokens on hyphens as a fallback.
    """
    tokens = path.name.rsplit('.', 1)[0].split('_')
    sector = instrument = passband = None

    for i, t in enumerate(tokens):
        m = re.fullmatch(r'(?:UT)?(\d{8})', t) or re.fullmatch(r'(\d{4})-(\d{2})-(\d{2})', t)
        if m:
            sector = int(''.join(m.groups()))
            rest = tokens[i + 1:]
            break
    else:
        rest = tokens[1:]

    if sector is not None and rest:
        instrument = rest[0]

    passband = next((passbands[t] for t in rest if t in passbands), None)
    if passband is None:
        sub = [s for t in rest for s in t.split('-')[1:]]
        passband = next((passbands[s] for s in sub if s in passbands), None)
        if passband is not None and instrument is not None:
            # Strip the glued passband from the instrument name.
            instrument = '-'.join(s for s in instrument.split('-') if s not in passbands)
    return dict(sector=sector, instrument=instrument, passband=passband)


# Light curve construction
# ------------------------

def _covariates(columns: Mapping[str, ndarray], npt: int) -> tuple:
    """Zero-mean, unit-variance covariate matrix and the names of its columns.

    Columns with no scatter are dropped: they duplicate the intercept `LSTSQBaseline`
    already fits and would make the design matrix singular.
    """
    cols, names = [], []
    for name, v in columns.items():
        v = v.astype(float)
        s = v[isfinite(v)].std() if isfinite(v).any() else 0.0
        if s > 0.0 and isfinite(v).all():
            cols.append((v - v.mean()) / s)
            names.append(name)
    return (column_stack(cols) if cols else zeros((npt, 0))), names


def _build_lc(name: str, time: ndarray, flux: ndarray, ferr: Optional[ndarray],
              covariates: Optional[Mapping[str, ndarray]], exptime: float, normalise: bool,
              errors: str, zero_epochs, periods, padding: float, meta: dict) -> LCData:
    """Common tail of `read_lc` and `read_muscat2`: an `LCData` from cleaned arrays.

    `exptime` is in seconds and `padding` in hours. `meta` holds the `LCData` keyword
    arguments `sector`, `instrument` and `passband`.
    """
    if time.size < 2:
        raise ValueError(f"{name!r} has fewer than two usable points.")
    if median(time) < 2_400_000.0:
        raise ValueError(f"The times in {name!r} (median {median(time):.3f}) are not full "
                         f"Julian dates. Give the offset to add as `time_offset`.")

    fn = median(flux) if normalise else 1.0
    flux = flux / fn

    if errors == 'file':
        if ferr is None:
            raise ValueError(f"{name!r} has no uncertainty column; use errors='scatter'.")
        ferr = ferr / fn
    elif errors == 'scatter':
        # Point-to-point scatter: robust against the under- and overestimated formal
        # uncertainties that are common in ground-based photometry.
        ferr = full_like(flux, diff(flux).std() / sqrt(2))
    else:
        raise ValueError(f"errors must be 'scatter' or 'file', got {errors!r}.")

    cova, covnames = (None, []) if covariates is None else _covariates(covariates, flux.size)

    # One supersample per minute of exposure: enough to follow ingress and egress at
    # exposures of a few minutes, and a no-op below 60 s where smearing is negligible.
    nsamples = max(1, ceil(exptime / 60.0))

    pids = _transiting_planets(time, zero_epochs, periods, padding / 24.0)
    lc = LCData(time, flux, error=ferr, covariates=cova, pids=pids,
                exptime=exptime / 86400.0, nsamples=nsamples, **meta)
    lc.covariate_names = covnames
    return lc


def read_lc(path, zero_epochs: Sequence[float], periods: Sequence[float], *,
            passband: Optional[str] = None, instrument: Optional[str] = None,
            sector: Optional[int] = None,
            padding: float = 0.0, covariates: bool = True, normalise: bool = True,
            errors: Literal['scatter', 'file'] = 'scatter',
            exptime: Optional[float] = None, time_offset: float = 0.0,
            passband_map: Optional[Mapping[str, str]] = None) -> LCData:
    """Read one ground-based light curve table into an `LCData`.

    Parameters
    ----------
    path
        The text table to read; see the module docstring for what is recognised.
    zero_epochs
        Zero epoch of each planet, in BJD_TDB, in the planet order the fit uses.
    periods
        Orbital period of each planet, in days.
    passband, instrument, sector
        Override what the file name says, or supply what it does not. The passband is
        used as given, without going through the passband map. The sector is the
        observing night as a ``YYYYMMDD`` integer and defaults, when the name carries no
        date, to the integer Julian date the light curve starts on.
    padding
        Margin **in hours** by which the light curve's time bounding box is widened
        before testing whether a transit centre falls inside it. Raise it to catch
        partial transits, or transits displaced by TTVs, whose predicted centre falls
        just outside the observations.
    covariates
        Attach the airmass, FWHM and sky covariates where the file provides them. The
        names of the ones actually used are stored in ``lc.covariate_names``.
    normalise
        Divide the flux by its median.
    errors
        'scatter' (default) replaces the uncertainties with the point-to-point scatter of
        the light curve; 'file' keeps the file's own.
    exptime
        Exposure time in **seconds**, overriding the file's own column. Without either
        the exposure time is zero and the model is not supersampled.
    time_offset
        Added to the time column, for files that store a truncated Julian date.
    passband_map
        Extra or overriding ``{file name token: passband}`` entries on top of `PASSBANDS`.

    Raises
    ------
    ValueError
        If the table cannot be parsed, has no usable time or flux column, carries
        truncated dates without a `time_offset`, or if no passband can be determined.
    """
    path = Path(path)
    _check_ephemerides(zero_epochs, periods)
    pbs = {**PASSBANDS, **(passband_map or {})}

    df = _load_frame(path)
    meta = _parse_name(path, pbs)

    time = _first_column(df, TIME_COLUMNS)
    flux = _first_column(df, FLUX_COLUMNS)
    ferr = _first_column(df, ERROR_COLUMNS)
    if time is None or flux is None:
        raise ValueError(f"No usable time or flux column in {path.name!r}; it has "
                         f"{list(df.columns)[:12]}.")

    m = isfinite(time) & isfinite(flux)
    if ferr is not None:
        m &= isfinite(ferr)

    cov = None
    if covariates:
        cov = {name: v[m] for name, candidates in COVARIATE_COLUMNS.items()
               if (v := _first_column(df, candidates)) is not None}

    # Falling back to zero rather than guessing keeps the model unsmeared instead of
    # wrongly smeared.
    if exptime is None:
        v = _first_column(df, EXPTIME_COLUMNS)
        exptime = 0.0 if v is None else float(median(v[m & isfinite(v)]))

    time = time[m] + time_offset
    meta['passband'] = passband if passband is not None else meta['passband']
    meta['instrument'] = instrument if instrument is not None else (meta['instrument'] or '')
    if sector is not None:
        meta['sector'] = sector
    elif meta['sector'] is None:
        meta['sector'] = int(floor(time.min())) if time.size else -1
    if meta['passband'] is None:
        raise ValueError(f"No passband token in {path.name!r}; give `passband` explicitly "
                         f"or extend `passband_map`.")

    return _build_lc(path.name, time, flux[m], None if ferr is None else ferr[m], cov,
                     exptime, normalise, errors, zero_epochs, periods, padding, meta)


def read_muscat2(path, zero_epochs: Sequence[float], periods: Sequence[float], *,
                 padding: float = 0.0, covariates: bool = True, normalise: bool = True,
                 errors: Literal['scatter', 'file'] = 'scatter',
                 exptime: Optional[float] = None,
                 passband_map: Optional[Mapping[str, str]] = None) -> list:
    """Read a MuSCAT2 pipeline FITS file into one `LCData` per passband.

    Each passband has a ``flux_<pb>`` table (time_bjd, flux, flux_rel, flux_trg,
    flux_ref, baseline, model) and a row-matched ``aux_<pb>`` table of covariates
    (airmass, xshift, yshift, entropy).

    The flux read is ``flux_rel`` = ``flux_trg / flux_ref``, the relative flux *before*
    detrending. The file's ``flux`` column is ``flux_rel / baseline``, with a baseline the
    pipeline fitted jointly with its own transit model; using it would detrend twice and
    hide the baseline uncertainty from the photodynamical fit.

    Parameters
    ----------
    path
        The ``.fits`` file to read.
    zero_epochs, periods, padding, normalise, passband_map
        As in `read_lc`. Each passband gets its own planet ids from its own times.
    covariates
        Attach every column of the ``aux`` tables as a covariate.
    errors
        Only 'scatter' is available: the pipeline product carries no uncertainties.
    exptime
        Exposure time in **seconds**. Defaults to the median cadence, because the
        pipeline product is binned, so each point integrates over its whole bin.

    Returns
    -------
    list[LCData]
        One per passband, in file order, with ``segment`` left at 0.
    """
    path = Path(path)
    _check_ephemerides(zero_epochs, periods)
    pbs = {**PASSBANDS, **(passband_map or {})}

    with fits.open(path) as hdul:
        night = str(hdul[0].header.get('NIGHT', '')).strip()
        flux_hdus = [h.name for h in hdul[1:] if h.name.lower().startswith('flux_')]

    if not flux_hdus:
        raise ValueError(f"{path.name!r} is not a MuSCAT2 pipeline product: it has no "
                         f"'flux_<passband>' tables.")
    if not re.fullmatch(r'\d{6}', night):
        raise ValueError(f"No YYMMDD NIGHT in {path.name!r}: {night!r}.")
    sector = int('20' + night)

    lcs = []
    for hname in flux_hdus:
        ft = Table.read(path, hdu=hname)
        filt = str(ft.meta.get('FILTER', hname[5:])).strip()
        if filt not in pbs:
            raise ValueError(f"Unknown MuSCAT2 filter {filt!r} in {path.name!r}.")

        time = ft['time_bjd'].data.astype(float)
        flux = ft['flux_rel'].data.astype(float)
        m = isfinite(time) & isfinite(flux)

        cov = None
        if covariates:
            at = Table.read(path, hdu='aux' + hname[4:])
            cov = {c: at[c].data[m] for c in at.colnames}

        texp = float(median(diff(time[m])) * 86400.0) if exptime is None else exptime
        meta = dict(sector=sector, instrument='MuSCAT2', passband=pbs[filt])
        lcs.append(_build_lc(f'{path.name}[{hname}]', time[m], flux[m], None, cov, texp,
                             normalise, errors, zero_epochs, periods, padding, meta))
    return lcs


# Directory reader
# ----------------

def _warn_about_duplicates(lcs: Sequence[LCData], names: Sequence[str]) -> None:
    """Warn, once, about same-passband light curves sharing most of their time stamps.

    Two reductions of one night are a common way for a transit to be counted twice, and
    they give themselves away by carrying the same mid-exposure times. Telescopes that
    expose in lockstep (the three ExTrA telescopes) look the same from here, so this only
    warns; pass ``check_duplicates=False`` to `read_gb` where that is expected. The
    passbands of one multi-passband file are not compared with each other.
    """
    stamps = [set((lc.time * 1e5).round().astype(int).tolist()) for lc in lcs]
    pairs = []
    for i in range(len(lcs)):
        for j in range(i + 1, len(lcs)):
            if lcs[i].passband != lcs[j].passband or names[i] == names[j]:
                continue
            if len(stamps[i] & stamps[j]) > 0.5 * min(len(stamps[i]), len(stamps[j])):
                pairs.append(f'{names[i]} / {names[j]}')
    if pairs:
        more = f' (and {len(pairs) - 5} more pairs)' if len(pairs) > 5 else ''
        warnings.warn("These light curves share most of their time stamps in the same "
                      "passband and may be two reductions of the same observation; drop "
                      "one of each pair with `exclude`, or pass check_duplicates=False if "
                      "they are simultaneous observations:\n  " + '\n  '.join(pairs[:5]) + more)


def read_gb(datadir: Union[str, Path], zero_epochs: Sequence[float], periods: Sequence[float], *,
            passband: Optional[str] = None, instrument: Optional[str] = None,
            padding: float = 0.0, drop_empty: bool = False,
            instruments: Optional[Sequence[str]] = None,
            exclude: Sequence[str] = (),
            covariates: bool = True, normalise: bool = True,
            errors: Literal['scatter', 'file'] = 'scatter',
            exptimes: Optional[Mapping[str, float]] = None,
            time_offsets: Optional[Mapping[str, float]] = None,
            passband_map: Optional[Mapping[str, str]] = None,
            recursive: bool = True, check_duplicates: bool = True,
            on_error: Literal['raise', 'warn'] = 'raise') -> LCDataGroup:
    """Read the ground-based light curves under a directory into an `LCDataGroup`.

    Text tables go through `read_lc` and ``.fits`` files through `read_muscat2`. Files
    with any other suffix, hidden files, and hidden directories are ignored.

    Parameters
    ----------
    datadir
        The directory holding the light curves.
    zero_epochs
        Zero epoch of each planet, in BJD_TDB, in the planet order the fit uses.
    periods
        Orbital period of each planet, in days.
    passband, instrument
        Applied to every table read, overriding the file names. Meant for a directory of
        files from one instrument whose names carry no passband; MuSCAT2 files keep the
        passbands of their headers.
    padding
        Margin **in hours** passed through to `read_lc` and `read_muscat2`.
    drop_empty
        Drop the light curves in which no planet transits. Defaults to `False`, which
        keeps them with an empty `pids`, as `read_tess` does.
    instruments
        Keep only the light curves whose instrument name contains one of these strings,
        compared case-insensitively, e.g. ``('LCO', 'MuSCAT2')``. All by default.
    exclude
        File names or shell-style patterns (``'*PEST_Rc_data.txt'``) to skip, typically
        duplicate reductions of a night another file already covers.
    covariates, normalise, errors, passband_map
        Passed through to `read_lc` and `read_muscat2`.
    exptimes
        ``{file name: seconds}`` exposure-time overrides. For a MuSCAT2 file the value
        applies to all of its passbands.
    time_offsets
        ``{file name: days}`` to add to the time column of files that store a truncated
        Julian date.
    recursive
        Descend into subdirectories.
    check_duplicates
        Warn about same-passband light curves that share most of their time stamps,
        which is what two reductions of one observation look like.
    on_error
        What to do with a file that cannot be read: 'raise' (default) aborts with the
        file's error, 'warn' skips the file with a warning. A silently dropped night is
        invisible in a TTV fit, so 'warn' is best kept for exploration.

    Returns
    -------
    LCDataGroup
        Sorted blue to red and then by time. Every light curve gets its own ``segment``
        within its instrument and night, which gives each its own white noise parameter.
    """
    _check_ephemerides(zero_epochs, periods)
    if on_error not in ('raise', 'warn'):
        raise ValueError(f"on_error must be 'raise' or 'warn', got {on_error!r}.")

    datadir = Path(datadir)
    if not datadir.is_dir():
        raise ValueError(f"{str(datadir)!r} is not a directory.")
    exptimes = exptimes or {}
    time_offsets = time_offsets or {}

    def wanted(p: Path) -> bool:
        if not p.is_file() or any(part.startswith('.') for part in p.relative_to(datadir).parts):
            return False
        if p.suffix.lower() not in TABLE_SUFFIXES + FITS_SUFFIXES:
            return False
        return not any(fnmatch(p.name, pattern) for pattern in exclude)

    files = sorted(p for p in (datadir.rglob('*') if recursive else datadir.iterdir())
                   if wanted(p))

    common = dict(padding=padding, covariates=covariates, normalise=normalise, errors=errors,
                  passband_map=passband_map)
    lcs, names = [], []
    for f in files:
        try:
            if f.suffix.lower() in FITS_SUFFIXES:
                new = read_muscat2(f, zero_epochs, periods, exptime=exptimes.get(f.name),
                                   **common)
            else:
                new = [read_lc(f, zero_epochs, periods, passband=passband,
                               instrument=instrument, exptime=exptimes.get(f.name),
                               time_offset=time_offsets.get(f.name, 0.0), **common)]
        except (ValueError, OSError) as e:
            if on_error == 'raise':
                raise ValueError(f"Could not read {f}: {e}") from e
            warnings.warn(f"Skipping {f.name}: {e}")
            continue
        for lc in new:
            if instruments is not None and not any(s.lower() in lc.instrument.lower()
                                                   for s in instruments):
                continue
            if drop_empty and not lc.pids:
                continue
            lcs.append(lc)
            names.append(f.name)

    if not lcs:
        return LCDataGroup()

    if check_duplicates:
        _warn_about_duplicates(lcs, names)

    def order(lc: LCData) -> tuple:
        pb = lc.passband[0]
        known = pb in PASSBAND_ORDER
        return (PASSBAND_ORDER.index(pb) if known else len(PASSBAND_ORDER),
                '' if known else pb, lc.time.min())

    group = LCDataGroup(lcs).sorted_by(order)

    counts: dict = {}
    for lc in group:
        key = (lc.instrument, lc.sector)
        lc.segment = counts[key] = counts.get(key, -1) + 1
    return group
