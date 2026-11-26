"""
Read the mother-cell Excel sheets written by the mother machine pipeline (excel_madres.py).

One file per area:  <area>-<date>_longitud_madres.xlsx
    row 1: time of each image (HH:MM:SS)
    row 2: image number
    then two rows per channel:
      upper: length (px) of the mother (the cell at the closed end of the channel) in each image
      lower: only in the first image where a division of the mother is seen, the length of the daughter
    column A: channel number
Cell colours / comments used here:
    red NaN   the mother is past the channel exit (no length); a red cell with a number typed by hand is a length
    comment   in the mother row, saying the top cell changed without a division ('... sin división ...', or 'lost' /
              'perdida' written by hand): the mother is lost from that image on. Other comments are just notes.
    empty     no cell in the channel
Lengths typed by hand are used as they are, also as text with a decimal comma ('23,5').
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl

RED = 'FFFF7B7B'
FILE_RE = re.compile(r'^(\d+)-(\d+)_longitud_madres\.xlsx$')


# ------------------------------------------------------------------ small parsers
def parse_areas(spec):
    """'all' / None -> None (every area);  '1-10' / '1-5, 8, 12-14' / [1, 2, 3] -> set of ints"""
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in ('', 'all')):
        return None
    if isinstance(spec, (int, np.integer)):
        return {int(spec)}
    if not isinstance(spec, str):
        return {int(a) for a in spec}
    out = set()
    for part in spec.replace(';', ',').split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-')
            out |= set(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def clock_to_min(s):
    """'HH:MM' or 'HH:MM:SS' -> minutes since midnight"""
    parts = [int(float(x)) for x in str(s).strip().split(':')]
    parts += [0] * (3 - len(parts))
    return parts[0] * 60 + parts[1] + parts[2] / 60


def _time_value(v):
    """one image time -> (minutes, is_clock); None if it cannot be read"""
    import datetime as dt
    if isinstance(v, dt.datetime):
        return v.hour * 60 + v.minute + v.second / 60, True
    if isinstance(v, dt.time):
        return v.hour * 60 + v.minute + v.second / 60, True
    if isinstance(v, dt.timedelta):
        return v.total_seconds() / 60, True
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1:
        return v * 1440, True                                            # Excel time as a fraction of the day
    s = str(v).strip()
    if re.fullmatch(r'\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?', s):
        return clock_to_min(s), True
    m = re.fullmatch(r'([\d.,]+)\s*min', s)
    if m:
        return float(m.group(1).replace(',', '.')), False
    return None


def _times(header):
    """
    Time of each image. Returns (minutes, is_clock).
    Clock times (HH:MM:SS text, or Excel times) are minutes since midnight (a run past midnight keeps increasing);
    '12.3 min' (written when the pipeline had no clock) are minutes since the first image.
    """
    vals = [_time_value(v) for v in header]
    bad = [h for h, v in zip(header, vals) if v is None]
    if bad:
        raise ValueError(f'cannot read the image times (row "hora"): {bad[:3]}; they must be HH:MM:SS')
    kinds = {k for _, k in vals}
    if len(kinds) > 1:
        raise ValueError('the image times mix clock times and minutes')
    t = np.array([x for x, _ in vals], float)
    if kinds == {True}:
        t = t + 1440 * np.r_[0, np.cumsum(np.diff(t) < -720)]           # past midnight
    return t, kinds == {True}


def _num(v):
    """a number; text such as '23,5' or '23.5' (typed by hand) is read as a number; anything else ('NaN', '?') is NaN"""
    if v is None:
        return np.nan
    if isinstance(v, str):
        try:
            return float(v.strip().replace(',', '.'))
        except ValueError:
            return np.nan
    return float(v)


LOST_WORDS = ('sin división', 'sin division', 'without a division', 'lost', 'perdid')


def _marks_lost(comment):
    """a comment in the mother row marks the mother as lost if it says so (the pipeline writes
    'La célula de arriba cambia sin división ...'; by hand, write e.g. 'lost' or 'perdida'). Other comments are notes."""
    return comment is not None and any(w in comment.text.lower() for w in LOST_WORDS)


# ------------------------------------------------------------------ one Excel file
TIME_LABELS = ('hora', 'time', 'hour', 'clock')
IMAGE_LABELS = ('foto', 'image', 'frame', 'slice')


def _label(v):
    return str(v).strip().lower() if isinstance(v, str) else None


def _channel(v):
    """channel number in column A (1, 1.0 or '1'), or None if the row is not a channel"""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v) if float(v).is_integer() else None
    s = str(v).strip()
    return int(s) if s.isdigit() else None


def read_mother_excel(path):
    """
    One row per channel and image:
        channel, image, clock (min), L (px), L_daughter (px, 0 if no division seen),
        divides, lost_here (top cell changed without a division), empty, past_exit

    The rows are found by their label in column A, so an extra row (a title, a note, an empty row) does not
    break the reading: the row 'hora' has the times, the row 'foto' the image numbers, a row with a channel number
    is a mother and the row right below it (empty column A) its daughters. Other rows are ignored.
    """
    wb = openpyxl.load_workbook(path)
    ws = next((w for w in wb.worksheets
               if any(_label(r[0]) in IMAGE_LABELS for r in w.iter_rows(max_col=1, max_row=30, values_only=True))),
              wb.worksheets[0])
    rows = list(ws.iter_rows())
    labels = [_label(r[0].value) if r else None for r in rows]
    i_time = next((i for i, l in enumerate(labels) if l in TIME_LABELS), 0)
    i_img = next((i for i, l in enumerate(labels) if l in IMAGE_LABELS), 1)
    head = rows[i_time]
    cols = [j for j in range(1, len(head)) if head[j].value is not None and str(head[j].value).strip() != '']
    if not cols:
        raise ValueError(f'{Path(path).name}: no image times found (row "hora")')
    try:
        t, is_clock = _times([head[j].value for j in cols])
    except ValueError as e:
        raise ValueError(f'{Path(path).name}: {e}') from None
    img_row = rows[i_img]
    images = [img_row[j].value if j < len(img_row) and img_row[j].value is not None else k + 1 for k, j in enumerate(cols)]
    cell = lambda r, j: r[j] if j < len(r) else None
    out, start = [], max(i_time, i_img) + 1
    for i in range(start, len(rows)):
        ch = _channel(rows[i][0].value) if rows[i] else None
        if ch is None:
            continue                                                     # daughter rows, empty rows, notes
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        dau = nxt if nxt is not None and _channel(nxt[0].value) is None and _label(nxt[0].value) is None else None
        for k, j in enumerate(cols):
            cm, cd = cell(rows[i], j), (cell(dau, j) if dau is not None else None)
            vm, vd = getattr(cm, 'value', None), getattr(cd, 'value', None)
            L = _num(vm)
            red = bool(cm is not None and cm.fill is not None and cm.fill.fill_type and cm.fill.fgColor.rgb == RED)
            out.append(dict(
                channel=ch, image=images[k], clock=t[k],
                L=L, L_daughter=0.0 if vd is None or (isinstance(vd, str) and not vd.strip()) else _num(vd),
                comment=_marks_lost(getattr(cm, 'comment', None)),
                empty=vm is None or (isinstance(vm, str) and not vm.strip()),
                past_exit=red and not np.isfinite(L)))                    # a red cell with a length typed by hand is a measurement
    if not out:
        raise ValueError(f'{Path(path).name}: no channels found (column A must have the channel numbers)')
    d = pd.DataFrame(out)
    d['divides'] = d.L_daughter.fillna(1.0) != 0                         # a daughter length (or a NaN daughter) = a division
    d['lost_here'] = d.comment & ~d.divides
    d.attrs['is_clock'] = is_clock
    return d


def list_excels(folder):
    """{area (int): path} of the *_longitud_madres.xlsx files of a folder"""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'folder not found: {folder.resolve()}')
    out = {}
    for f in sorted(folder.iterdir()):
        m = FILE_RE.match(f.name)
        if m and not f.name.startswith('~$'):
            out[int(m.group(1))] = f
    if not out:
        raise FileNotFoundError(f'no *_longitud_madres.xlsx files in {folder.resolve()}')
    return out


def _read_with_retries(p, tries=3):
    """
    read_mother_excel with a few retries when the file cannot be opened yet (a cloud folder such as OneDrive that is
    still downloading it, a network drive, Excel saving it). Data errors are not retried; every error names the file.
    """
    import time
    import zipfile
    for k in range(tries):
        try:
            return read_mother_excel(p)
        except (OSError, zipfile.BadZipFile) as err:
            if k == tries - 1:
                msg = str(err) if p.name in str(err) else f'{p.name}: {err}'
                raise type(err)(msg) from None
            time.sleep(1.5 * (k + 1))
        except ValueError as err:
            raise ValueError(str(err) if p.name in str(err) else f'{p.name}: {err}') from None
        except Exception as err:                                          # anything else: say which file
            raise ValueError(f'{p.name} cannot be read ({type(err).__name__}: {err})') from None


# ------------------------------------------------------------------ all the experiments
def load_experiments(experiments, base=None):
    """
    experiments: list of dicts (or config.Entry objects, or a DataFrame), one per (folder, condition):
        folder      folder with the <area>-<date>_longitud_madres.xlsx files
        condition   name of the condition (several entries can share one condition)
        areas       'all' (default), '1-10', '1-5, 8', [1, 2, 3]
        flow_start  'HH:MM' start of the flow; None -> the first image of the folder is time 0
        name        optional label of the experiment (default: the date in the file names)
    base: folder that relative paths are taken from (default: the current folder).

    Returns (LM, summary):
      LM       one row per channel and image: condition, experiment, area, channel, mother (unique id), image,
               t (min since time 0), L, L_daughter, divides, lost (the mother has already been lost), empty, past_exit
      summary  one row per entry: folder, areas, time 0, last image
    """
    from .config import as_entries
    frames, summary, cache = [], [], {}
    for k, e in enumerate(as_entries(experiments)):
        folder = Path(base or '.') / e.folder
        files = list_excels(folder)
        if folder not in cache:                                          # read each folder once
            cache[folder] = {}
            for a, p in files.items():
                cache[folder][a] = _read_with_retries(p)
        sheets = cache[folder]
        want = parse_areas(e.areas)
        areas = sorted(sheets) if want is None else sorted(want)
        missing = [a for a in areas if a not in sheets]
        if missing:
            raise FileNotFoundError(f"entry {k + 1} ({e.condition}): no Excel file for areas {missing} in {folder}")
        is_clock = all(s.attrs['is_clock'] for s in sheets.values())
        if e.flow_start and is_clock:
            t0, t0_from = clock_to_min(e.flow_start), f'flow start {e.flow_start}'
        else:
            t0 = min(s.clock.min() for s in sheets.values())               # first image of the whole folder
            t0_from = 'first image of the folder'
            if e.flow_start and not is_clock:
                t0_from += ' (the Excel has no clock times, flow_start ignored)'
        date = FILE_RE.match(files[areas[0]].name).group(2)
        name = e.name or (f'{date[:2]}/{date[2:4]}/{date[4:]}' if len(date) == 8 else date)
        for a in areas:
            d = sheets[a].copy()
            d['t'] = d.clock - t0
            d['condition'], d['experiment'], d['area'] = e.condition, name, a
            frames.append(d)
        contiguous = areas == list(range(areas[0], areas[-1] + 1))
        summary.append(dict(condition=e.condition, experiment=name, folder=str(e.folder),
                            areas=f'{areas[0]}–{areas[-1]}' if contiguous else ', '.join(map(str, areas)),
                            n_areas=len(areas), time_zero=t0_from,
                            last_image_min=round(max(sheets[a].clock.max() - t0 for a in areas), 1)))
    LM = pd.concat(frames, ignore_index=True)
    LM = LM.sort_values(['condition', 'experiment', 'area', 'channel', 'image']).reset_index(drop=True)
    LM['mother'] = LM.groupby(['condition', 'experiment', 'area', 'channel'], sort=False).ngroup()
    # a mother is lost from the first image where its top cell changes without a division
    LM['lost'] = LM.groupby('mother').lost_here.cummax()
    # ... or from the image where the channel becomes empty for good
    gone = LM.iloc[::-1].groupby('mother')['empty'].cummin().iloc[::-1].astype(bool)
    LM['lost'] |= gone
    cols = ['condition', 'experiment', 'area', 'channel', 'mother', 'image', 't', 'L', 'L_daughter',
            'divides', 'lost', 'empty', 'past_exit']
    return LM[cols], pd.DataFrame(summary)
