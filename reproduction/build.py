from __future__ import annotations

import pathlib
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from source_io import fetch

SOURCE_URL = 'https://data.cityofnewyork.us/api/v3/views/52dp-yji6/export.csv?accessType=DOWNLOAD'
SOURCE_NAME = 'nyc_dob_now_safety_boiler_52dp-yji6.csv'

REQUIRED = [
    'Tracking Number', 'Boiler ID', 'Report Type', 'Boiler Make',
    'Pressure Type', 'Inspection Type', 'Inspection Date',
    'Defects Exist', 'Bin Number',
]

FEATURES = [
    'boiler_make', 'pressure_type', 'inspection_type', 'borough',
    'building_boiler_count', 'prior_defect_count', 'prior_inspection_count',
    'days_since_prior_inspection', 'inspection_year',
]

OUT_COLUMNS = [
    'tracking_number', 'boiler_id', 'inspection_date',
    'boiler_make', 'pressure_type', 'inspection_type', 'borough',
    'building_boiler_count', 'prior_defect_count', 'prior_inspection_count',
    'days_since_prior_inspection', 'inspection_year', 'defect_found',
]

TRAIN_START = pd.Timestamp('2018-01-01')
TRAIN_END = pd.Timestamp('2022-01-01')
EVAL_START = pd.Timestamp('2023-01-01')
EVAL_END = pd.Timestamp('2024-01-01')
HOLDOUT_START = pd.Timestamp('2025-01-01')
HOLDOUT_END = pd.Timestamp('2026-01-01')
SCORED_YEARS = {2018, 2019, 2020, 2021, 2023, 2025}


def _bounded(message: str, limit: int = 4000) -> str:
    if len(message) <= limit:
        return message
    return message[:limit] + '...'


def _fmt_counter(counter: Counter) -> str:
    items = sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[:20]
    return '; '.join(f'{key!r}: {int(value)}' for key, value in items)


def _fmt_counts(series: pd.Series) -> str:
    counts = series.value_counts(dropna=False).head(20)
    return '; '.join(f'{key!r}: {int(value)}' for key, value in counts.items())


def _parse_dates(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.strip()
    try:
        return pd.to_datetime(raw, errors='coerce', format='mixed', dayfirst=False)
    except (TypeError, ValueError):
        return pd.to_datetime(raw, errors='coerce', dayfirst=False)


def _canon_pressure(value: str) -> str:
    text = str(value).strip()
    key = text.casefold()
    if key == 'low pressure':
        return 'Low Pressure'
    if key == 'high pressure':
        return 'High Pressure'
    return text


def _canon_inspection(value: str) -> str:
    text = str(value).strip()
    key = text.casefold()
    if key == 'internal':
        return 'Internal'
    if key == 'external':
        return 'External'
    return text


def build(output: pathlib.Path, cache: pathlib.Path) -> list[dict[str, Any]]:
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    source_path = pathlib.Path(fetch(SOURCE_URL, cache, SOURCE_NAME))
    header = pd.read_csv(source_path, nrows=0, encoding='utf-8-sig')
    observed_header = [str(col).strip() for col in header.columns]
    missing = [col for col in REQUIRED if col not in observed_header]
    checks = []
    header_ok = len(missing) == 0
    checks.append({
        'check': 'source header contains required filing fields',
        'observed': f'columns {observed_header}',
        'expected': f'required columns {REQUIRED}',
        'passed': bool(header_ok),
    })
    if not header_ok:
        raise AssertionError(_bounded(
            f'Missing required source columns {missing}. Observed header {observed_header}. '
            f'Selected member {source_path.name}. Source URL {SOURCE_URL}.'
        ))

    initial_parts = []
    first_parts = []
    report_counts = Counter()
    initial_defect_counts = Counter()
    total_rows = 0
    valid_date_count = 0
    invalid_nonblank_date_count = 0
    date_min = None
    date_max = None

    for chunk in pd.read_csv(
        source_path,
        usecols=REQUIRED,
        dtype=str,
        keep_default_na=False,
        encoding='utf-8-sig',
        chunksize=200000,
    ):
        chunk.columns = [str(col).strip() for col in chunk.columns]
        chunk_missing = [col for col in REQUIRED if col not in chunk.columns]
        if chunk_missing:
            raise AssertionError(_bounded(
                f'Missing required source columns {chunk_missing}. '
                f'Observed header {list(chunk.columns)}. Selected member {source_path.name}.'
            ))
        for col in REQUIRED:
            chunk[col] = chunk[col].astype(str).str.strip()

        total_rows += int(chunk.shape[0])
        chunk['report_type'] = chunk['Report Type'].astype(str).str.strip()
        chunk['is_initial'] = chunk['report_type'].str.casefold().eq('initial')
        chunk['inspection_dt'] = _parse_dates(chunk['Inspection Date'])

        for key, value in chunk['report_type'].value_counts(dropna=False).items():
            report_counts[str(key)] += int(value)
        if chunk['is_initial'].any():
            initial_defect_counts.update(
                chunk.loc[chunk['is_initial'], 'Defects Exist'].astype(str).str.strip().tolist()
            )

        valid = chunk['inspection_dt'].notna()
        valid_date_count += int(valid.sum())
        nonblank_date = chunk['Inspection Date'].ne('')
        invalid_nonblank_date_count += int((~valid & nonblank_date).sum())
        if valid.any():
            cmin = chunk.loc[valid, 'inspection_dt'].min()
            cmax = chunk.loc[valid, 'inspection_dt'].max()
            if date_min is None or cmin < date_min:
                date_min = cmin
            if date_max is None or cmax > date_max:
                date_max = cmax

        bmask = valid & chunk['Bin Number'].ne('') & chunk['Boiler ID'].ne('')
        if bmask.any():
            b = chunk.loc[bmask, ['Bin Number', 'Boiler ID', 'inspection_dt']].copy()
            b.columns = ['bin_number', 'boiler_id', 'inspection_dt']
            first_parts.append(
                b.groupby(['bin_number', 'boiler_id'], as_index=False)['inspection_dt'].min()
            )

        imask = chunk['is_initial'] & valid & chunk['Boiler ID'].ne('')
        if imask.any():
            part = chunk.loc[
                imask,
                ['Tracking Number', 'Boiler ID', 'Bin Number', 'Boiler Make',
                 'Pressure Type', 'Inspection Type', 'Defects Exist', 'inspection_dt'],
            ].copy()
            part.columns = [
                'tracking_number', 'boiler_id', 'bin_number', 'boiler_make_raw',
                'pressure_type_raw', 'inspection_type_raw', 'defects_raw', 'inspection_dt',
            ]
            initial_parts.append(part)

    if total_rows == 0:
        raise AssertionError(_bounded(
            f'Source CSV contained no data rows. Observed header {observed_header}. '
            f'Selected member {source_path.name}.'
        ))
    if not initial_parts:
        raise AssertionError(_bounded(
            f'No Initial rows with valid dates and nonempty Boiler ID. '
            f'Observed header {observed_header}. Selected member {source_path.name}.'
        ))
    init_df = pd.concat(initial_parts, ignore_index=True)

    report_text = _fmt_counter(report_counts)
    initial_count = int(sum(value for key, value in report_counts.items() if str(key).casefold() == 'initial'))
    report_ok = initial_count > 0
    checks.append({
        'check': 'Report Type includes Initial filings',
        'observed': f'Initial count {initial_count}; value counts {report_text}',
        'expected': 'Initial filings present; other report type codes are counted and excluded from the scored population',
        'passed': bool(report_ok),
    })
    if not report_ok:
        raise AssertionError(_bounded(
            f'No Initial filings found. Observed Report Type counts {report_text}. '
            f'Observed header {observed_header}. Selected member {source_path.name}.'
        ))

    defect_norm = Counter()
    for key, value in initial_defect_counts.items():
        defect_norm[str(key).strip().casefold()] += int(value)
    positive_count = int(sum(defect_norm[k] for k in ('yes', 'true')))
    negative_count = int(sum(defect_norm[k] for k in ('no', 'false')))
    defect_text = _fmt_counter(initial_defect_counts)
    defect_ok = positive_count > 0 and negative_count > 0
    checks.append({
        'check': 'Defects Exist has both positive and negative labels among Initial filings',
        'observed': f'positive {positive_count}; negative {negative_count}; raw value counts {defect_text}',
        'expected': 'Both positive and negative labels present among Initial filings using observed Yes or No or documented true or false values; other or blank values remain unlabeled',
        'passed': bool(defect_ok),
    })
    if not defect_ok:
        raise AssertionError(_bounded(
            f'Defects Exist lacks a usable class among Initial filings. Observed values {defect_text}. '
            f'Observed header {observed_header}. Selected member {source_path.name}.'
        ))

    date_ok = valid_date_count > 0
    checks.append({
        'check': 'Inspection Date parses to timestamps',
        'observed': f'valid dates {valid_date_count}; invalid nonblank dates {invalid_nonblank_date_count}; min {date_min}; max {date_max}',
        'expected': 'At least one valid inspection date; invalid or missing dates are excluded from history and scored rows',
        'passed': bool(date_ok),
    })
    if not date_ok:
        raise AssertionError(_bounded(
            f'No valid Inspection Date values. Observed header {observed_header}. '
            f'Selected member {source_path.name}.'
        ))

    defect_text_series = init_df['defects_raw'].astype(str).str.strip().str.casefold()
    init_df['label'] = np.nan
    init_df.loc[defect_text_series.isin(['yes', 'true']), 'label'] = 1.0
    init_df.loc[defect_text_series.isin(['no', 'false']), 'label'] = 0.0
    init_df['defect_flag'] = (init_df['label'] == 1).astype(int)

    init_df['boiler_make'] = init_df['boiler_make_raw'].astype(str).str.strip()
    init_df['pressure_type'] = init_df['pressure_type_raw'].astype(str).map(_canon_pressure)
    init_df['inspection_type'] = init_df['inspection_type_raw'].astype(str).map(_canon_inspection)
    init_df['borough'] = init_df['boiler_id'].str[:1].str.upper()

    init_df = init_df.sort_values(
        ['boiler_id', 'inspection_dt', 'tracking_number'], kind='mergesort'
    ).reset_index(drop=True)
    date_grp = init_df.groupby(['boiler_id', 'inspection_dt'], as_index=False).agg(
        n_initial=('tracking_number', 'size'),
        n_defect=('defect_flag', 'sum'),
    )
    date_grp = date_grp.sort_values(['boiler_id', 'inspection_dt'], kind='mergesort').reset_index(drop=True)
    date_grp['cum_n'] = date_grp.groupby('boiler_id')['n_initial'].cumsum()
    date_grp['cum_defect'] = date_grp.groupby('boiler_id')['n_defect'].cumsum()
    date_grp['prior_inspection_count'] = (date_grp['cum_n'] - date_grp['n_initial']).astype(int)
    date_grp['prior_defect_count'] = (date_grp['cum_defect'] - date_grp['n_defect']).astype(int)
    date_grp['prev_dt'] = date_grp.groupby('boiler_id')['inspection_dt'].shift(1)
    date_grp['days_since_prior_inspection'] = (
        date_grp['inspection_dt'] - date_grp['prev_dt']
    ).dt.days

    init_df = init_df.merge(
        date_grp[['boiler_id', 'inspection_dt', 'prior_inspection_count',
                  'prior_defect_count', 'days_since_prior_inspection']],
        on=['boiler_id', 'inspection_dt'],
        how='left',
        validate='many_to_one',
    )

    init_df['inspection_year'] = init_df['inspection_dt'].dt.year.astype(int)
    scored = init_df[init_df['label'].notna() & init_df['prior_inspection_count'].ge(1)].copy()
    scored = scored[scored['inspection_year'].isin(SCORED_YEARS)].copy()
    if scored.empty:
        year_counts = Counter(
            init_df.loc[
                init_df['label'].notna() & init_df['prior_inspection_count'].ge(1),
                'inspection_year',
            ].astype(int).tolist()
        )
        raise AssertionError(_bounded(
            f'No labeled Initial rows had strictly earlier Initial history in the scored windows. '
            f'Eligible year counts {dict(year_counts)}. Observed header {observed_header}. '
            f'Selected member {source_path.name}.'
        ))

    if first_parts:
        first_all = pd.concat(first_parts, ignore_index=True)
        first_all = first_all.groupby(
            ['bin_number', 'boiler_id'], as_index=False
        )['inspection_dt'].min()
        first_date = first_all.groupby(
            ['bin_number', 'inspection_dt'], as_index=False
        ).agg(new_boilers=('boiler_id', 'size'))
        first_date = first_date.sort_values(
            ['bin_number', 'inspection_dt'], kind='mergesort'
        ).reset_index(drop=True)
        first_date['cum_after'] = first_date.groupby('bin_number')['new_boilers'].cumsum()

        left = scored.sort_values('inspection_dt', kind='mergesort').reset_index(drop=True)
        right = first_date.rename(columns={'inspection_dt': 'first_dt'}).sort_values(
            'first_dt', kind='mergesort'
        ).reset_index(drop=True)
        merged = pd.merge_asof(
            left,
            right[['bin_number', 'first_dt', 'new_boilers', 'cum_after']],
            left_on='inspection_dt',
            right_on='first_dt',
            by='bin_number',
            direction='backward',
            allow_exact_matches=True,
        )
        exact = merged['first_dt'].eq(merged['inspection_dt'])
        building = (
            merged['cum_after'].fillna(0).astype(float)
            - np.where(exact, merged['new_boilers'].fillna(0).astype(float), 0.0)
        )
        merged['building_boiler_count'] = building
        merged.loc[merged['bin_number'].eq(''), 'building_boiler_count'] = np.nan
        scored = merged
    else:
        scored['building_boiler_count'] = np.nan

    scored['_dt'] = pd.to_datetime(scored['inspection_dt'])
    scored['_split'] = np.select(
        [
            (scored['_dt'] >= TRAIN_START) & (scored['_dt'] < TRAIN_END),
            (scored['_dt'] >= EVAL_START) & (scored['_dt'] < EVAL_END),
            (scored['_dt'] >= HOLDOUT_START) & (scored['_dt'] < HOLDOUT_END),
        ],
        ['train', 'eval', 'holdout'],
        default='',
    )
    unassigned = int(scored['_split'].eq('').sum())
    if unassigned:
        raise AssertionError(_bounded(
            f'Scored rows fell outside fixed split windows. Unassigned count {unassigned}. '
            f'Observed header {observed_header}. Selected member {source_path.name}.'
        ))
    scored['inspection_date'] = scored['_dt'].dt.strftime('%Y-%m-%dT%H:%M:%S')

    id_empty = int(scored['tracking_number'].astype(str).str.strip().eq('').sum())
    id_dups = int(scored['tracking_number'].astype(str).duplicated().sum())
    id_ok = id_empty == 0 and id_dups == 0
    checks.append({
        'check': 'shipped stable IDs are nonempty and unique',
        'observed': f'empty IDs {id_empty}; duplicate IDs {id_dups}',
        'expected': 'Zero empty IDs and zero duplicate Tracking Number values',
        'passed': bool(id_ok),
    })
    if not id_ok:
        sample = scored[
            scored['tracking_number'].astype(str).duplicated(keep=False)
        ].head(10).to_dict('records')
        raise AssertionError(_bounded(
            f'Stable ID check failed. Observed header {observed_header}. '
            f'Shipped columns {OUT_COLUMNS}. Sample duplicate rows {sample}. '
            f'Selected member {source_path.name}.'
        ))

    scored['defect_found'] = scored['label'].astype(int)
    target_values = sorted(int(value) for value in scored['defect_found'].unique())
    target_ok = set(target_values).issubset({0, 1})
    checks.append({
        'check': 'target column is binary',
        'observed': f'target values {target_values}',
        'expected': 'Only 0 and 1',
        'passed': bool(target_ok),
    })
    if not target_ok:
        raise AssertionError(_bounded(
            f'Target is not binary. Observed values {target_values}.'
        ))

    split_frames = {}
    split_stats = {}
    for split_name in ['train', 'eval', 'holdout']:
        frame = scored[scored['_split'].eq(split_name)].copy()
        frame = frame.sort_values(['_dt', 'tracking_number'], kind='mergesort').reset_index(drop=True)
        split_frames[split_name] = frame
        positives = int(frame['defect_found'].eq(1).sum())
        rows = int(frame.shape[0])
        split_stats[split_name] = (rows, positives, rows - positives)
    split_ok = all(
        rows > 0 and positives > 0 and negatives > 0
        for rows, positives, negatives in split_stats.values()
    )
    split_text = '; '.join(
        f'{name}: rows {values[0]}, positives {values[1]}, negatives {values[2]}'
        for name, values in split_stats.items()
    )
    checks.append({
        'check': 'each scored split has positive and negative rows',
        'observed': split_text,
        'expected': 'Nonempty train, eval, and holdout with both classes present',
        'passed': bool(split_ok),
    })
    if not split_ok:
        raise AssertionError(_bounded(
            f'Scored split class coverage failed. Observed {split_text}.'
        ))

    train_max = split_frames['train']['_dt'].max()
    eval_min = split_frames['eval']['_dt'].min()
    eval_max = split_frames['eval']['_dt'].max()
    holdout_min = split_frames['holdout']['_dt'].min()
    chrono_ok = bool(train_max < eval_min and eval_max < holdout_min)
    checks.append({
        'check': 'chronological split windows are ordered and disjoint',
        'observed': f'train max {train_max}; eval min {eval_min}; eval max {eval_max}; holdout min {holdout_min}',
        'expected': 'Train ends before eval starts and eval ends before holdout starts',
        'passed': bool(chrono_ok),
    })
    if not chrono_ok:
        raise AssertionError(_bounded(
            f'Chronological split order failed. Observed {train_max} {eval_min} {eval_max} {holdout_min}.'
        ))

    years_present = sorted({int(value) for value in scored['inspection_year'].unique()})
    forbidden_years = sorted(set(years_present).intersection({2022, 2024, 2026}))
    embargo_ok = len(forbidden_years) == 0
    checks.append({
        'check': 'embargo and partial years are absent from scored output',
        'observed': f'years present {years_present}; forbidden years {forbidden_years}',
        'expected': 'No 2022, 2024, or 2026 rows in train, eval, or holdout',
        'passed': bool(embargo_ok),
    })
    if not embargo_ok:
        raise AssertionError(_bounded(
            f'Forbidden split years present {forbidden_years}.'
        ))

    coverage = {}
    for col in FEATURES:
        if col in ('boiler_make', 'pressure_type', 'inspection_type', 'borough'):
            coverage[col] = int(scored[col].astype(str).str.strip().ne('').sum())
        else:
            coverage[col] = int(scored[col].notna().sum())
    coverage_ok = all(value > 0 for value in coverage.values())
    checks.append({
        'check': 'every declared feature has nonempty shipped coverage',
        'observed': f'nonempty counts {coverage}',
        'expected': 'Each feature has at least one nonempty value; missing values are not zero-filled',
        'passed': bool(coverage_ok),
    })
    if not coverage_ok:
        raise AssertionError(_bounded(
            f'Empty feature coverage {coverage}.'
        ))

    pressure_series = scored['pressure_type'].astype(str).str.strip()
    pressure_values = sorted(set(pressure_series[pressure_series.ne('')].tolist()))
    pressure_ok = len(pressure_values) > 0 and set(pressure_values).issubset(
        {'Low Pressure', 'High Pressure'}
    )
    checks.append({
        'check': 'Pressure Type values among shipped rows are publisher categories',
        'observed': f'values {pressure_values}',
        'expected': 'Low Pressure and High Pressure plus missing',
        'passed': bool(pressure_ok),
    })
    if not pressure_ok:
        raise AssertionError(_bounded(
            f'Unexpected Pressure Type values in shipped rows {pressure_values}. '
            f'Observed header {observed_header}. Selected member {source_path.name}.'
        ))

    inspection_series = scored['inspection_type'].astype(str).str.strip()
    inspection_values = sorted(set(inspection_series[inspection_series.ne('')].tolist()))
    inspection_ok = len(inspection_values) > 0 and set(inspection_values).issubset(
        {'Internal', 'External'}
    )
    checks.append({
        'check': 'Inspection Type values among shipped rows are publisher categories',
        'observed': f'values {inspection_values}',
        'expected': 'Internal and External plus missing',
        'passed': bool(inspection_ok),
    })
    if not inspection_ok:
        raise AssertionError(_bounded(
            f'Unexpected Inspection Type values in shipped rows {inspection_values}. '
            f'Observed header {observed_header}. Selected member {source_path.name}.'
        ))

    prior_series = pd.to_numeric(scored['prior_inspection_count'], errors='coerce')
    days_series = pd.to_numeric(scored['days_since_prior_inspection'], errors='coerce')
    prior_bad = int((prior_series < 1).sum() + prior_series.isna().sum())
    days_bad = int((days_series < 0).sum() + days_series.isna().sum())
    causal_ok = prior_bad == 0 and days_bad == 0
    checks.append({
        'check': 'prior-history features are causal and based on earlier Initial filings',
        'observed': f'rows with prior_inspection_count below one or missing {prior_bad}; rows with negative or missing days_since_prior_inspection {days_bad}',
        'expected': 'Every shipped row has at least one strictly earlier Initial filing and a nonnegative day count',
        'passed': bool(causal_ok),
    })
    if not causal_ok:
        raise AssertionError(_bounded(
            f'Causal prior-history check failed. prior_bad {prior_bad}; days_bad {days_bad}.'
        ))

    building_series = pd.to_numeric(scored['building_boiler_count'], errors='coerce')
    building_negative = int((building_series < 0).sum())
    building_missing_unexpected = int(
        (building_series.isna() & scored['bin_number'].ne('')).sum()
    )
    missing_bin_count = int(scored['bin_number'].eq('').sum())
    building_ok = building_negative == 0 and building_missing_unexpected == 0
    checks.append({
        'check': 'building_boiler_count is nonnegative and missing only when Bin Number is missing',
        'observed': f'negative values {building_negative}; unexpected missing values {building_missing_unexpected}; missing Bin Number rows {missing_bin_count}',
        'expected': 'Nonnegative integer counts; missing only where Bin Number is missing',
        'passed': bool(building_ok),
    })
    if not building_ok:
        raise AssertionError(_bounded(
            f'Building count check failed. negative {building_negative}; '
            f'unexpected missing {building_missing_unexpected}; missing Bin Number rows {missing_bin_count}.'
        ))

    unit_sample = scored[['inspection_date', 'days_since_prior_inspection']].head(3).to_dict('records')
    unit_ok = bool(days_series.notna().all() and (days_series >= 0).all())
    checks.append({
        'check': 'days_since_prior_inspection is a nonnegative integer day count',
        'observed': f'sample {unit_sample}; minimum {days_series.min()}',
        'expected': 'Unit is calendar days; strict prior filing; nonnegative integer',
        'passed': bool(unit_ok),
        'kind': 'unit',
    })
    if not unit_ok:
        raise AssertionError(_bounded(
            f'Unit check for days_since_prior_inspection failed. Observed sample {unit_sample}.'
        ))

    split_paths = {
        'train': output / 'public' / 'train.csv',
        'eval': output / 'public' / 'eval.csv',
        'holdout': output / 'private' / 'holdout.csv',
    }
    for split_name, frame in split_frames.items():
        out = frame[OUT_COLUMNS].copy()
        out = out.sort_values(
            ['inspection_date', 'tracking_number'], kind='mergesort'
        ).reset_index(drop=True)
        for col in [
            'building_boiler_count', 'prior_defect_count', 'prior_inspection_count',
            'days_since_prior_inspection', 'inspection_year', 'defect_found',
        ]:
            out[col] = pd.array(out[col], dtype='Int64')
        out.to_csv(split_paths[split_name], index=False)

    return checks
