"""
Graphical interface of the analyses (runs in the web browser, on your own computer).

Start it with the launcher (start_mac.command / start_windows.bat) or, from this folder, with
    streamlit run app.py

It does exactly what the notebooks do (it calls the same functions of mmtools) and writes the same files:
    <results folder>/<analysis>/<run name>/   figures (PNG and SVG), tables (CSV), settings.json, messages.txt
"""
import io
import json
import logging
import os
import re
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mmtools as mm  # noqa: E402
from mmtools.excel import list_excels, FILE_RE  # noqa: E402

st.set_page_config(page_title='Mother machine · analyses', page_icon='📊', layout='wide')
MEMORY = Path.home() / '.mother_machine_analyses.json'
COLUMNS = ['folder', 'condition', 'areas', 'flow_start', 'name']
ANALYSES = {
    'curves': dict(page='2 · Growth curves', key='05_growth_curves', run=mm.run_growth_curves),
    'divisions': dict(page='3 · Division phenotypes', key='01_division_phenotypes', run=mm.run_division_phenotypes),
    'lengths': dict(page='4 · Length phenotypes', key='02_length_phenotypes', run=mm.run_length_phenotypes),
    'growth': dict(page='5 · Rate × length and Bliss', key='03_growth_rate_length_bliss', run=mm.run_growth_bliss),
    'quantiles': dict(page='6 · Bliss on quantiles', key='04_quantile_bliss', run=mm.run_quantile_bliss),
}
PAGES = ['1 · Experiments'] + [a['page'] for a in ANALYSES.values()] + ['Help']


# ============================================================================================== log and errors
def _logger():
    """log file: the one given by the launcher (MM_LOG), otherwise logs/interface.log (or the home folder)"""
    lg = logging.getLogger('mm_interface')
    if lg.handlers:
        return lg, Path(lg.handlers[0].baseFilename) if hasattr(lg.handlers[0], 'baseFilename') else None
    lg.setLevel(logging.INFO)
    for f in (os.environ.get('MM_LOG'), HERE / 'logs' / 'interface.log', Path.home() / 'mother_machine_interface.log'):
        if not f:
            continue
        try:
            Path(f).parent.mkdir(parents=True, exist_ok=True)
            h = logging.FileHandler(f, encoding='utf-8')
            h.setFormatter(logging.Formatter('%(asctime)s  %(levelname)s  %(message)s', '%Y-%m-%d %H:%M:%S'))
            lg.addHandler(h)
            return lg, Path(f)
        except Exception:
            continue
    lg.addHandler(logging.NullHandler())
    return lg, None


LOG, LOG_FILE = _logger()
ONEDRIVE_TIP = ('If the files are in **OneDrive** (or another cloud folder), make sure they are really on this computer: '
                'right-click the folder › **Always keep on this device**, wait until the cloud icons turn into green '
                'ticks, and try again. Copying the data to a normal local folder (e.g. Documents) also solves it.')


def explain(e):
    """(title, list of things to do) for an error, in plain words"""
    msg, low, name = str(e), str(e).lower(), type(e).__name__
    if isinstance(e, MemoryError):
        return ('The computer ran out of memory', [
            'Close other programs and press ▶ Run again.',
            'Use fewer bootstrap resamples (in "More settings"), fewer conditions or a shorter time range.'])
    if isinstance(e, PermissionError) or 'permission denied' in low or 'being used by another process' in low:
        return ('A file or folder is locked or cannot be written', [
            'Close the Excel files and any figure or table of the results that is open in another program '
            '(Excel, an image viewer), then press ▶ Run again.',
            'If the results folder is in OneDrive, wait until OneDrive finishes syncing, or choose a results folder '
            'outside OneDrive (panel on the left, "Choose the results folder").',
            'Check that you are allowed to create files in the results folder.'])
    if isinstance(e, zipfile.BadZipFile) or 'zip file' in low or 'invalidfile' in name.lower():
        return ('An Excel file is damaged or is not a real .xlsx file', [
            'Open that file in Excel and save it again as **Excel Workbook (.xlsx)** with the same name.',
            ONEDRIVE_TIP + ' (A file that is still downloading looks damaged.)'])
    if isinstance(e, (FileNotFoundError, NotADirectoryError)):
        return ('A file or folder was not found', [
            'Check the folders in **1 · Experiments**: they may have been moved, renamed or deleted.', ONEDRIVE_TIP])
    if isinstance(e, TimeoutError) or 'timed out' in low or 'cloud' in low:
        return ('Reading the files took too long', [ONEDRIVE_TIP, 'Check that the network drive (if any) is connected.'])
    if isinstance(e, OSError):
        return ('The computer could not read or write a file', [
            ONEDRIVE_TIP,
            'On Windows, very long paths can fail: move the data or the results folder to a shorter path '
            '(e.g. C:\\data) and try again.',
            'Check that the disk is not full.'])
    if isinstance(e, ValueError):
        return ('The data or the settings do not fit', [
            'The message above says which file, condition or setting is the problem: fix it and press ▶ Run again.',
            'Check the lines in **1 · Experiments** (areas, conditions, flow start) and the settings of this page.',
            'If an Excel file is named, open it and check that its layout is the one written by the pipeline '
            '(row "hora", row "foto", two rows per channel).'])
    return ('Something unexpected went wrong', [
        'Press ▶ Run again. If it happens again, close the black window of the interface and open it again.',
        'If it keeps happening, send the log file (below) and a screenshot to whoever maintains the program.'])


def show_error(e, where=''):
    """error card: what happened, what to do, technical details; everything goes to the log file too"""
    title, todo = explain(e)
    LOG.error('%s %s: %s\n%s', where, type(e).__name__, e, ''.join(traceback.format_exception(e)))
    st.error(f'**{title}**' + (f' ({where})' if where else '') + f'\n\n{e}')
    st.markdown('**What to do**\n\n' + '\n'.join(f'{i}. {t}' for i, t in enumerate(todo, 1)))
    with st.expander('Technical details (for whoever maintains the program)'):
        st.code(''.join(traceback.format_exception(e))[-4000:], language=None)
        if LOG_FILE:
            st.caption(f'Everything is also written to the log file: `{LOG_FILE}`')
            if st.button('Open the folder of the log file', key=f'log_{where}_{abs(hash(str(e))) % 10**8}'):
                open_path(LOG_FILE.parent)


def norm_path(s):
    """a path as typed or pasted: quotes and spaces removed (Windows 'Copy as path' adds quotes), ~ expanded;
    a file (e.g. one of the Excel files) is replaced by its folder"""
    s = str(s or '').strip().strip('"').strip("'").strip()
    if not s:
        return ''
    p = Path(os.path.expanduser(s))
    try:
        if p.is_file():
            p = p.parent
    except OSError:
        pass
    return str(p)


def writable(folder):
    """'' if results can be written in folder, otherwise the reason"""
    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
        t = Path(folder) / f'.write_test_{os.getpid()}'
        t.write_text('ok'); t.unlink()
        return ''
    except Exception as e:  # noqa: BLE001
        return str(e)


# ============================================================================================== helpers
def read_json(f, default=None):
    try:
        return json.loads(Path(f).read_text())
    except Exception:
        return {} if default is None else default


def write_json(f, d):
    try:
        Path(f).write_text(json.dumps(d, indent=1, default=str))
    except Exception:
        pass


def remember(**kw):
    d = read_json(MEMORY, {})
    d.update(kw)
    write_json(MEMORY, d)


def open_path(path):
    """open a file or folder with the default application of the computer"""
    path = str(path)
    try:
        if sys.platform.startswith('win'):
            os.startfile(path)  # noqa: S606
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', path])
        else:
            subprocess.Popen(['xdg-open', path])
    except Exception as e:
        st.error(f'Could not open {path}: {e}')


def dialog(kind, title):
    """folder / file dialog of the operating system, in a separate process so it does not block the interface"""
    if kind == 'folder':
        call = f'filedialog.askdirectory(title={title!r})'
    else:
        call = f'filedialog.askopenfilename(title={title!r}, filetypes=[("settings", "*.json"), ("all", "*.*")])'
    code = ('import tkinter as tk; from tkinter import filedialog; r = tk.Tk(); r.withdraw(); '
            f'r.attributes("-topmost", True); print({call})')
    try:
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        st.warning('The window to choose was open for more than 15 minutes and was closed. Try again, or paste the path.')
        return None
    except Exception as e:  # noqa: BLE001
        out = None; err = str(e)
    if out is not None and out.returncode == 0:
        return norm_path(out.stdout.strip()) or None                    # '' = the user pressed Cancel
    err = err if out is None else (out.stderr.strip().splitlines() or ['?'])[-1]
    LOG.warning('folder dialog failed: %s', err)
    st.warning('The window to choose a folder could not be opened on this computer. **Paste the path in the box '
               'instead**: on Windows, Shift + right-click the folder › *Copy as path*; on a Mac, right-click the '
               'folder, hold the Option key › *Copy "…" as Pathname*.')
    return None


def clean_table(df):
    """experiments table with the five text columns, empty rows removed"""
    df = pd.DataFrame(df).reindex(columns=COLUMNS)
    df = df.astype(object).where(df.notna(), '')
    df = df.map(lambda x: str(x).strip())
    df['folder'] = df.folder.map(norm_path)
    return df[(df.folder != '') | (df.condition != '')].reset_index(drop=True)


def entries_of(df):
    out = []
    for r in clean_table(df).to_dict('records'):
        out.append(dict(folder=r['folder'], condition=r['condition'], areas=r['areas'] or 'all',
                        flow_start=r['flow_start'] or None, name=r['name'] or None))
    return out


def safe_name(s):
    s = re.sub(r'[^\w\-+.]+', '_', str(s).strip()).strip('_')
    return s or datetime.now().strftime('run_%Y%m%d_%H%M')


def zip_files(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path(p).name)
    return buf.getvalue()


def zip_folder(folder):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(folder).iterdir()):
            z.write(p, p.name)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def folder_info(folder, stamp):
    """areas, date and image times of a folder of Excel files (read from its first file)"""
    files = list_excels(folder)
    first = files[min(files)]
    date = FILE_RE.match(first.name).group(2)
    info = dict(areas=sorted(files), date=f'{date[:2]}/{date[2:4]}/{date[4:]}' if len(date) == 8 else date,
                first='?', last='?', n_images=0, error=None)
    try:
        d = mm.read_mother_excel(first)
        t = np.sort(d.clock.unique())
        hm = lambda m: f'{int(m // 60) % 24:02d}:{int(m % 60):02d}' if d.attrs.get('is_clock') else f'{m:.0f} min'
        info.update(first=hm(t[0]), last=hm(t[-1]), n_images=len(t))
    except Exception as e:  # noqa: BLE001
        info['error'] = str(e)
    return info


def stamp_of(folders):
    """latest modification time of the Excel files of some folders (to know when to read them again)"""
    t = 0.0
    for f in folders:
        try:
            t = max([t] + [p.stat().st_mtime for p in Path(f).glob('*_longitud_madres.xlsx')])
        except Exception:
            pass
    return t


@st.cache_data(show_spinner='Reading the Excel files…')
def inspect(entries_json, stamp):
    LM, S = mm.load_experiments(json.loads(entries_json))
    mothers = LM.groupby('condition').mother.nunique()
    return S, mothers


# ============================================================================================== state
mem = read_json(MEMORY, {})
if 'exp_base' not in st.session_state:
    st.session_state.exp_base = clean_table(pd.DataFrame(mem.get('experiments', []), columns=COLUMNS))
    st.session_state.exp_version = 0
    st.session_state.results_dir = mem.get('results_dir') or str(HERE / 'results')
    st.session_state.settings = mem.get('settings', {})
    st.session_state.runs = {}
    st.session_state.new_folder = ''


def set_table(df):
    st.session_state.exp_base = clean_table(df)
    st.session_state.exp_current = st.session_state.exp_base
    st.session_state.exp_version += 1
    remember(experiments=st.session_state.exp_base.to_dict('records'))


# ============================================================================================== sidebar
st.sidebar.title('📊 Mother machine · analyses')
page = st.sidebar.radio('Go to', PAGES, key='page')
st.sidebar.divider()
st.sidebar.subheader('Results folder')
if st.sidebar.button('📂 Choose the results folder…', width='stretch',
                     help='A window opens to choose the folder (if you do not see it, look for it in the taskbar / Dock)'):
    r = dialog('folder', 'Folder where the results are saved')
    if r:
        st.session_state.results_dir = r
        st.session_state.pop('results_dir_field', None)
rd = st.sidebar.text_input('Results are saved in', value=st.session_state.results_dir, key='results_dir_field',
                           help='Each run is saved in <this folder>/<analysis>/<run name>/')
if norm_path(rd) != st.session_state.results_dir:
    st.session_state.results_dir = norm_path(rd) or str(HERE / 'results')
remember(results_dir=st.session_state.results_dir)
RESULTS = Path(st.session_state.results_dir).expanduser()
if 'results_ok' not in st.session_state or st.session_state.get('results_checked') != str(RESULTS):
    st.session_state.results_ok = writable(RESULTS); st.session_state.results_checked = str(RESULTS)
if st.session_state.results_ok:
    st.sidebar.error(f'Results cannot be saved in this folder ({st.session_state.results_ok}). Choose another one.')
if st.sidebar.button('Open the results folder', disabled=not RESULTS.exists(), width='stretch'):
    open_path(RESULTS)
st.sidebar.divider()
if st.sidebar.button('↩ Load a previous run (settings.json)…', width='stretch',
                     help='Every run saves a settings.json with its experiments and settings: load it to repeat or '
                          'change that run.'):
    f = dialog('file', 'settings.json of a previous run')
    if f:
        try:
            exps, sets = mm.load_config(f)
            set_table(mm.entries_table(exps))
            an = sets.pop('analysis', None)
            if an:
                key = next((k for k, a in ANALYSES.items() if a['key'] == an), None)
                if key:
                    st.session_state.settings[key] = sets
                    remember(settings=st.session_state.settings)
            st.sidebar.success(f'Loaded: {len(exps)} lines' + (f' and the settings of {an}' if an else ''))
        except Exception as e:  # noqa: BLE001
            LOG.warning('could not load %s: %s', f, e)
            st.sidebar.error(f'Could not read {f}: {e}. Choose the settings.json inside a results folder.')
with st.sidebar.expander('🆘 Something is not working?'):
    st.markdown(f"""
- **Stuck on "Running…" / "Reading the Excel files…"** for minutes: the files are probably in OneDrive and are
  being downloaded. Right-click the data folder › *Always keep on this device*, or copy the data to a local folder.
- **To stop a run**: press *Stop* (top right of the page), or close the black window and open the interface again.
- **The page is grey / says "Connecting"**: the black window was closed or the computer went to sleep. Open the
  interface again (start_windows.bat / start_mac.command).
- **"Choose…" does nothing**: the window may be hidden behind the browser (look in the taskbar), or paste the path.
- **Error about a file being used / permission**: close Excel and any open figure, try again.
- More in **Help**. Log file: `{LOG_FILE}`
""")
    if LOG_FILE and st.button('Open the folder of the log file', key='sidebar_log'):
        open_path(LOG_FILE.parent)


# ============================================================================================== 1. experiments
def page_experiments():
    if st.session_state.get('last_page') != PAGES[0] and 'exp_current' in st.session_state:
        # coming back from another page: show the table as it was left
        if not st.session_state.exp_current.equals(st.session_state.exp_base):
            st.session_state.exp_base = st.session_state.exp_current
            st.session_state.exp_version += 1
    st.title('1 · Experiments')
    st.markdown(
        'Tell the program **where the Excel files are** (`<area>-<date>_longitud_madres.xlsx`, written by the mother '
        'machine pipeline in `Stacks/Excel`) and **which condition each group of areas is**. One line per folder and '
        'condition: if one folder has several conditions (e.g. areas 1–10 one drug, 11–20 another), add one line for '
        'each. Several lines can have the same condition (e.g. two experiments of the same treatment).')

    st.subheader('Add a folder')
    c1, c2 = st.columns([1, 3])
    if c1.button('📂 Choose a folder of Excel files…', width='stretch'):
        r = dialog('folder', 'Folder with the *_longitud_madres.xlsx files')
        if r:
            st.session_state.new_folder = r
    folder = c2.text_input('Folder', value=st.session_state.new_folder, label_visibility='collapsed',
                           placeholder='…or paste the path of the folder here')
    folder = norm_path(folder)
    st.session_state.new_folder = folder
    c1.caption('A window opens (look for it in the taskbar if you do not see it).')
    if folder:
        try:
            info = folder_info(folder, stamp_of([folder]))
            a = info['areas']
            if info['error']:
                st.error(f"{len(a)} Excel files (areas {a[0]}–{a[-1]}), but this file cannot be read: {info['error']}")
            else:
                st.success(f"**{len(a)} Excel files**, areas {a[0]}–{a[-1]}, date {info['date']}; "
                           f"{info['n_images']} images from {info['first']} to {info['last']} (area {a[0]}).")
            with st.form('add_line', clear_on_submit=False, border=True):
                f1, f2, f3, f4 = st.columns([2, 2, 1.3, 1.3])
                cond = f1.text_input('Condition', placeholder='e.g. NIT+GEN',
                                     help='Name of the condition. Lines with the same name are pooled.')
                areas = f2.text_input('Areas', value='all', help="'all', a range '1-10', or a list '1-5, 8, 12-14'")
                flow = f3.text_input('Flow start (HH:MM)', placeholder='optional',
                                     help='Time the flow started: it becomes time 0. Empty: time 0 is the first image '
                                          'of this folder.')
                name = f4.text_input('Experiment name', placeholder=info['date'],
                                     help='Optional label of the experiment (default: the date in the file names).')
                if st.form_submit_button('➕ Add this line', type='primary'):
                    if not cond.strip():
                        st.error('Write the condition first.')
                    else:
                        row = dict(folder=folder, condition=cond, areas=areas or 'all', flow_start=flow, name=name)
                        set_table(pd.concat([current_table(), pd.DataFrame([row])], ignore_index=True))
                        st.rerun()
            st.caption('You can add several lines from the same folder (one per condition) before choosing another one.')
        except FileNotFoundError as e:
            st.error(f'{e}\n\nCheck the path: it must be the folder that contains the `…_longitud_madres.xlsx` '
                     'files (usually `Stacks/Excel`). ' + ONEDRIVE_TIP)
        except Exception as e:  # noqa: BLE001
            show_error(e, 'reading the folder')

    st.subheader('Lines')
    st.caption('Edit any cell directly. To delete a line, select it (left edge) and press Delete, or use the bin icon.')
    edited = st.data_editor(
        st.session_state.exp_base, key=f'editor_{st.session_state.exp_version}', num_rows='dynamic', width='stretch',
        hide_index=True,
        column_config={
            'folder': st.column_config.TextColumn('folder', width='large', help='Folder with the Excel files'),
            'condition': st.column_config.TextColumn('condition', help='Name of the condition'),
            'areas': st.column_config.TextColumn('areas', help="'all', '1-10' or '1-5, 8'"),
            'flow_start': st.column_config.TextColumn('flow start', help='HH:MM; empty = first image of the folder'),
            'name': st.column_config.TextColumn('experiment name', help='Optional'),
        })
    table = clean_table(edited)
    st.session_state.exp_current = table
    remember(experiments=table.to_dict('records'))
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button('🗑 Remove all lines', disabled=table.empty):
        set_table(pd.DataFrame(columns=COLUMNS)); st.rerun()
    if c2.button('🔄 Read the files again', help='If you have changed the Excel files'):
        inspect.clear(); folder_info.clear(); st.rerun()

    if table.empty:
        st.info('No lines yet: choose a folder above.')
        return
    st.subheader('Check')
    entries = entries_of(table)
    problems = mm.check_entries(entries)
    if problems:
        for p in problems:
            st.error(p)
        return
    try:
        S, mothers = inspect(json.dumps(entries), stamp_of({e['folder'] for e in entries}))
    except Exception as e:  # noqa: BLE001
        show_error(e, 'reading the Excel files')
        return
    conds = list(dict.fromkeys(e['condition'] for e in entries))
    st.success(f"Everything can be read: **{len(conds)} conditions** ({', '.join(conds)}), "
               f"{int(S.n_areas.sum())} areas, {int(mothers.sum())} channels. "
               f"Every condition has images up to **{S.last_image_min.min():.0f} min**.")
    show = S.rename(columns={'n_areas': 'areas (n)', 'time_zero': 'time 0', 'last_image_min': 'last image (min)'})
    st.dataframe(show.drop(columns='folder'), hide_index=True, width='stretch')
    st.markdown('Now choose an analysis in the panel on the left.')


def current_table():
    """the experiments table as last edited on page 1"""
    return clean_table(st.session_state.get('exp_current', st.session_state.exp_base))


# ============================================================================================== analyses
def need_data():
    """experiments of page 1, checked; stops the page if they are not ready"""
    table = current_table()
    entries = entries_of(table)
    if not entries:
        st.warning('First add the experiments in **1 · Experiments**.'); st.stop()
    problems = mm.check_entries(entries)
    if problems:
        st.error('The experiments have problems (see **1 · Experiments**):\n\n- ' + '\n- '.join(problems)); st.stop()
    try:
        S, _ = inspect(json.dumps(entries), stamp_of({e['folder'] for e in entries}))
    except Exception as e:  # noqa: BLE001
        show_error(e, 'reading the Excel files of 1 · Experiments'); st.stop()
    conds = list(dict.fromkeys(e['condition'] for e in entries))
    return entries, conds, float(S.last_image_min.min())


def get(key, name, default):
    return st.session_state.settings.get(key, {}).get(name, default)


def t_end_input(key, t_max, help_extra=''):
    v = st.number_input('Use the data up to (min since time 0)', min_value=0.0, max_value=float(np.ceil(t_max)),
                        value=float(min(get(key, 't_end', 0) or 0, np.ceil(t_max))), step=5.0,
                        help='Nothing after this time is used (e.g. a gap in the imaging). 0 = up to the latest time '
                             f'that every condition has images for ({t_max:.0f} min).' + help_extra)
    return None if v == 0 else v


def roles_input(key, conds):
    st.markdown('**Which condition is which**')
    c = st.columns(4)
    labels = [('control', 'Control (no drug)'), ('A', 'Drug A'), ('B', 'Drug B'), ('combination', 'Combination A + B')]
    saved = get(key, 'roles', {}) or {}
    roles = {}
    for i, (r, lab) in enumerate(labels):
        default = saved.get(r) if saved.get(r) in conds else conds[min(i, len(conds) - 1)]
        roles[r] = c[i].selectbox(lab, conds, index=conds.index(default), key=f'{key}_role_{r}')
    if len(set(roles.values())) < 4:
        st.warning('The four roles must be four different conditions.')
    return roles


def window_input(key, t_max, label='Window of the analysis (min since time 0)'):
    hi = float(np.floor(t_max))
    w = get(key, 'window', None) or [max(0.0, hi - 45), hi]
    w = [min(max(0.0, float(w[0])), hi), min(float(w[1]), hi)]
    if w[0] >= w[1]: w = [max(0.0, hi - 45), hi]
    return st.slider(label, 0.0, hi, (w[0], w[1]), step=5.0, format='%.0f',
                     help='The per-mother velocity, rate and length are averaged over this window. Use 2 · Growth curves '
                          'to choose it: where the effects have settled.')


def run_box(key, title, runner, kwargs, settings):
    """run name, Run button, progress; saves the result and remembers the settings"""
    default = get(key, 'run_name', '') or datetime.now().strftime('run_%Y%m%d_%H%M')
    c1, c2 = st.columns([3, 1])
    name = c1.text_input('Name of this run (folder of the results)', value=default, key=f'{key}_run_name')
    c2.write(''); c2.write('')
    go = c2.button('▶ Run', type='primary', width='stretch', key=f'{key}_run')
    st.caption('While it runs, do not change page or settings (that stops it). To stop it on purpose: **Stop**, top '
               'right of the page.')
    if not go:
        return
    if st.session_state.results_ok:
        st.error(f'Results cannot be saved in `{RESULTS}` ({st.session_state.results_ok}). Choose another results '
                 'folder in the panel on the left.')
        return
    st.session_state.settings[key] = {**settings, 'run_name': name}
    remember(settings=st.session_state.settings)
    LOG.info('RUN %s %s settings=%s', ANALYSES[key]['key'], name, json.dumps(settings, default=str))
    t0 = time.time()
    with st.status(f'Running {ANALYSES[key]["page"][4:]}…', expanded=True) as status:
        st.write('① Reading the Excel files and computing. With many areas this takes from a few seconds to a '
                 'couple of minutes; if it stays here much longer, see 🆘 on the left (OneDrive).')
        bar = st.progress(0.0, text='working…')
        prog = lambda d, t: bar.progress(min(d / max(t, 1), 1.0),
                                         text=f'resampling {d}/{t} · {time.time() - t0:.0f} s')
        try:
            res = runner(progress=prog, **kwargs)
        except Exception as e:  # noqa: BLE001
            status.update(label='Stopped with an error (see below)', state='error', expanded=False)
            show_error(e, 'while computing')
            return
        t1 = time.time()
        st.write(f'② Computed in {t1 - t0:.0f} s. Saving the figures and tables…')
        out = RESULTS / ANALYSES[key]['key'] / safe_name(name)
        if out.exists() and any(out.iterdir()):
            k = 2
            while (out.parent / f'{out.name}_{k}').exists(): k += 1
            out = out.parent / f'{out.name}_{k}'
        try:
            res.save(out, close=True)
        except Exception as e:  # noqa: BLE001
            status.update(label='The results could not be saved (see below)', state='error', expanded=False)
            show_error(e, f'saving in {out}')
            return
        status.update(label=f'Done in {time.time() - t0:.0f} s · saved in {out}', state='complete', expanded=False)
    LOG.info('DONE %s -> %s (%.0f s)', ANALYSES[key]['key'], out, time.time() - t0)
    st.session_state.runs[key] = dict(folder=str(out), res=res)


def show_run(key, tables, extra=None):
    """the last run of this page: folder, zip, messages, `extra(res, folder, run)` (e.g. downloads), tables, figures"""
    run = st.session_state.runs.get(key)
    if not run:
        return
    folder, res = Path(run['folder']), run['res']
    st.divider()
    st.subheader('Results')
    st.success(f'Saved in `{folder}`')
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button('📂 Open the folder', key=f'{key}_open'):
        open_path(folder)
    if not folder.exists():
        st.warning(f'The folder `{folder}` no longer exists (moved or deleted?). Run the analysis again.')
        return
    try:
        c2.download_button('⬇ Download all (zip)', data=zip_folder(folder),
                           file_name=f'{folder.parent.name}_{folder.name}.zip', key=f'{key}_zip')
    except Exception as e:  # noqa: BLE001
        c2.caption(f'(zip not available: {e})')
    for m in res.messages:
        (st.warning if m.startswith('WARNING') else st.caption)(m)
    if extra is not None:
        try:
            extra(res, folder, run)
        except Exception as e:  # noqa: BLE001
            show_error(e, 'preparing the downloads')
    for title, t in tables(res):
        st.markdown(f'**{title}**')
        st.dataframe(t, width='stretch')
    svgs = sorted(folder.glob('*.svg'))
    if svgs:
        try:
            st.download_button(f'⬇ Download all the figures as SVG (zip, {len(svgs)})', data=zip_files(svgs),
                               file_name=f'{folder.parent.name}_{folder.name}_figures_svg.zip', key=f'{key}_svgzip',
                               help='Vector figures: they can be scaled without losing quality, and their text, colours and '
                                    'lines edited in Inkscape, Illustrator or PowerPoint')
        except Exception as e:  # noqa: BLE001
            st.caption(f'(SVG zip not available: {e})')
    for png in sorted(folder.glob('*.png')):
        try:
            st.image(str(png), caption=png.stem, width='stretch')
        except Exception as e:  # noqa: BLE001
            st.caption(f'{png.name} cannot be shown here ({e}); open the folder to see it.')
        svg = png.with_suffix('.svg')
        if svg.exists():
            try:
                st.download_button(f'⬇ SVG · {png.stem}', data=svg.read_bytes(), file_name=f'{folder.name}_{svg.name}',
                                   mime='image/svg+xml', key=f'{key}_svg_{png.stem}')
            except Exception as e:  # noqa: BLE001
                st.caption(f'(SVG not available: {e})')


def fmt_fractions(res, key):
    P = res.objects.get(key)
    return P.fraction_table() if P is not None else res.tables['fractions']


def curves_downloads(res, folder, run):
    """download the individual trajectories of the mothers of the last growth-curves run, as CSV"""
    G = res.objects.get('curves')
    if G is None:
        return
    s = res.settings; lo, hi = s.get('dt_range', [3, 25]); u = G.unit
    st.markdown('**Individual trajectories of every mother (CSV)**')
    st.caption(f"With the settings of this run: bins of {s['width']:g} min, a mother counts in a bin if its intervals "
               f"cover ≥ {s['cover']:.0%} of it, intervals between images of {lo:g}–{hi:g} min, lengths in {u}"
               + (f", up to {s['t_end']:g} min" if s.get('t_end') else '') + '. To get them with other settings, change '
               'them above and press **▶ Run** again.')
    cache = run.setdefault('csv', {})
    if 'wide' not in cache:                  # computed once per run
        cache['wide'] = {v: G.wide(v) for v in ('v', 'lam', 'L')}
    W = cache['wide']
    if W['v'].shape[1] == 0:
        st.warning('There are no trajectories to download in this run.'); return
    names = {'v': (f'elongation velocity ({u}/min)', 'velocity'), 'lam': ('elongation rate (1/min)', 'rate'),
             'L': (f'length ({u})', 'length')}
    st.write(f'Three files, one per quantity: a column `time_min` (centre of each {s["width"]:g}-min bin) and one '
             f'column per mother ({W["v"].shape[1]} mothers, {W["v"].shape[0]} times). Empty cells: the mother was not '
             'seen long enough in that bin.')
    files = {v: (f'{folder.name}_{names[v][1]}_by_mother.csv', W[v].to_csv().encode('utf-8-sig')) for v in W}
    c = st.columns(4)
    for k, v in enumerate(('v', 'lam', 'L')):
        c[k].download_button(f'⬇ {names[v][0].split(" (")[0].capitalize()}', data=files[v][1], file_name=files[v][0],
                             mime='text/csv', key=f'curves_dl_{v}', width='stretch', help=names[v][0])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.values():
            z.writestr(name, data)
    c[3].download_button('⬇ The three (zip)', data=buf.getvalue(), file_name=f'{folder.name}_trajectories.zip',
                         type='primary', key='curves_dl_zip', width='stretch')
    with st.expander('What is in each file'):
        st.markdown(f"""
- **velocity**: $v = \\Delta L/\\Delta t$ ({u}/min), new length per minute; a division adds the length of the released
  daughter, so the velocity does not drop at divisions.
- **rate**: $\\lambda = \\Delta \\ln L/\\Delta t$ (1/min).
- **length**: length of the mother ({u}), time-weighted logarithmic mean over the bin ($v = \\lambda L$ holds exactly in each
  pair of images, and only approximately for the bin averages).

Each value is time-weighted over the pairs of images of that mother in that bin. Rows: `time_min`, the centre of the bin
in min since time 0. Columns: one per mother, named `condition · experiment · area · channel`, ordered by condition.
The same three tables are saved in the results folder (`velocity_by_mother.csv`, `rate_by_mother.csv`,
`length_by_mother.csv`).
""")
    with st.expander('Other format: one long table'):
        kinds = {'bin': f'mother and time bin ({s["width"]:g} min)',
                 'interval': 'mother and pair of consecutive images (no bins, noisier)'}
        kind = st.radio('One row per', list(kinds), format_func=kinds.get, horizontal=True, key='curves_dl_kind')
        if kind not in cache:
            t = G.trajectories() if kind == 'bin' else G.intervals()
            cache[kind] = None if t is None or t.empty else (t.to_csv(index=False).encode('utf-8-sig'), len(t))
        if cache[kind] is None:
            st.caption('Not available for this run.')
        else:
            data, n_rows = cache[kind]
            name = f'{folder.name}_trajectories_' + ('long_bins' if kind == 'bin' else 'intervals') + '.csv'
            st.download_button(f'⬇ Download the long table ({n_rows} rows)', data=data, file_name=name, mime='text/csv',
                               key=f'curves_dl_long_{kind}')
            st.caption(f'Columns: condition, experiment, area, channel, mother_id, the time of the bin or of the two images, '
                       f'`elongation_velocity_{u}_per_min`, `elongation_rate_per_min`, `length_{u}` and divisions. In the '
                       'results folder as `mother_trajectories.csv` (by bins).')


def page_curves():
    key = 'curves'
    st.title(ANALYSES[key]['page'])
    st.markdown('The **elongation velocity** $v = \\Delta L/\\Delta t$, the **elongation rate** '
                '$\\lambda = \\Delta \\ln L/\\Delta t$ and the **length** $L$ of every mother along time: each mother '
                'as a thin line in the background and the **median** of each condition as a thick line (with the '
                '25–75 % band), one panel per condition plus one with all the medians. Same as notebook '
                '`05_growth_curves.ipynb`. After a run, the trajectory of every mother can be downloaded as a CSV.')
    entries, conds, t_max = need_data()
    t_all = max(t_max, float(inspect(json.dumps(entries), stamp_of({e['folder'] for e in entries}))[0].last_image_min.max()))
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        te = c1.number_input('Draw up to (min since time 0)', 0.0, float(np.ceil(t_all)),
                             float(min(get(key, 't_end', 0) or 0, np.ceil(t_all))), 10.0,
                             help=f'0 = everything: each condition up to its last image (the longest goes to {t_all:.0f} min).')
        width = c2.number_input('Time bin (min)', 2.0, 120.0, float(get(key, 'width', 10)), 1.0,
                                help='Each mother gets one value per bin (time-weighted over its pairs of images in the '
                                     'bin). Wider bins = smoother lines; narrower = more detail but noisier, especially '
                                     'the rate. It should be at least the time between two images.')
        names = {'v': 'velocity', 'lam': 'rate', 'L': 'length'}
        variables = c3.multiselect('What to draw', list(names), default=get(key, 'variables', ['v', 'lam', 'L']),
                                   format_func=names.get)
        c1, c2, c3, c4 = st.columns(4)
        max_lines = c1.number_input('Mothers drawn per condition', 0, 5000, int(get(key, 'max_lines', 0) or 0), 50,
                                    help='0 = all. With many mothers, drawing a random sample is clearer (the medians '
                                         'always use all of them).')
        min_n = c2.number_input('Fewest mothers for a median', 1, 100, int(get(key, 'min_mothers', 5)), 1,
                                help='Bins with fewer mothers have no median point')
        iqr = c3.checkbox('25–75 % band', value=get(key, 'iqr', True))
        log_l = c4.checkbox('Length on a log scale', value=get(key, 'log_length', False),
                            help='Exponential growth looks like a straight line')
        with st.expander('More settings'):
            c1, c2, c3 = st.columns(3)
            um = c1.number_input('µm per pixel', 0.0, 10.0, float(get(key, 'um_per_px', 0) or 0), 0.001, format='%.4f',
                                 help='0 = keep pixels')
            cover = c2.slider('A mother counts in a bin if its intervals cover at least', 0.1, 1.0,
                              float(get(key, 'cover', 0.5)), 0.05, help='fraction of the bin')
            dtr = c3.slider('Intervals between images allowed (min)', 0.0, 60.0,
                            tuple(float(x) for x in get(key, 'dt_range', [3, 25])), 1.0,
                            help='Pairs of images further apart (e.g. across a pause of the imaging) are not used')
        if not variables:
            st.warning('Choose at least one thing to draw.'); st.stop()
        sets = dict(t_end=te or None, width=width, variables=variables, max_lines=max_lines or None, min_mothers=min_n,
                    iqr=iqr, log_length=log_l, um_per_px=um or None, cover=cover, dt_range=list(dtr))
        run_box(key, 'curves', mm.run_growth_curves,
                dict(experiments=entries, t_end=te or None, width=width, cover=cover, dt_range=tuple(dtr),
                     um_per_px=um or None, variables=variables, max_lines=max_lines or None, log_length=log_l, iqr=iqr,
                     min_mothers=min_n), sets)
    show_run(key, lambda r: [('Number of mothers in each bin (rows: centre of the bin, min)',
                              r.tables['median_curves'].pivot(index='t', columns='condition', values='n')
                              .reindex(columns=[c for c in conds if c in set(r.tables['median_curves'].condition)]))],
             extra=curves_downloads)


def page_divisions():
    key = 'divisions'
    st.title(ANALYSES['divisions']['page'])
    st.markdown('Each mother as its **cumulative number of divisions** $N(t)$ on a time grid (e.g. `0001111222233`); '
                'all the mothers clustered together; heatmaps ordered by the dendrogram; **fraction of each phenotype '
                'in each condition**. Same as notebook `01_division_phenotypes.ipynb`.')
    entries, conds, t_max = need_data()
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1: t_end = t_end_input(key, t_max)
        step = c2.number_input('Time step of the vector (min)', 1.0, 60.0, float(get(key, 'step', 10)), 1.0,
                               help='One entry of the vector every this many minutes')
        opts = ['auto'] + list(range(2, 11))
        k = c3.selectbox('Number of phenotypes', opts, index=opts.index(get(key, 'n_phenotypes', 'auto')),
                         help="'auto' = the one with the highest silhouette")
        n_boot = st.select_slider('Resamples for the stability of the clusters', [0, 50, 100, 200, 500],
                                  value=get(key, 'n_boot', 100), help='0 = skip (faster)')
        sets = dict(t_end=t_end, step=step, n_phenotypes=k, n_boot=n_boot)
        run_box(key, 'divisions', mm.run_division_phenotypes,
                dict(experiments=entries, step=step, t_end=t_end, n_phenotypes=k, n_boot=n_boot), sets)
    show_run(key, lambda r: [('Mothers used', r.tables['mothers_used']),
                             ('Fraction of each phenotype in each condition, % (95 % interval over areas)',
                              fmt_fractions(r, 'divisions')),
                             ('Choice of the number of phenotypes', r.tables['k_selection'].round(3))])


def page_lengths():
    key = 'lengths'
    st.title(ANALYSES['lengths']['page'])
    st.markdown('Each mother as the vector of its **length** $L(t)$: saw-tooth = dividing, flat = arrested, brighter '
                'and brighter = filament. Clustering, heatmaps, fractions, and the comparison with the division '
                'phenotypes. Same as notebook `02_length_phenotypes.ipynb`.')
    entries, conds, t_max = need_data()
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1: t_end = t_end_input(key, t_max)
        step = c2.number_input('Time step of the vector (min)', 1.0, 60.0, float(get(key, 'step', 10)), 1.0)
        opts = ['auto'] + list(range(2, 11))
        k = c3.selectbox('Number of phenotypes', opts, index=opts.index(get(key, 'n_phenotypes', 'auto')),
                         help="'auto' = the one with the highest silhouette")
        c1, c2, c3, c4 = st.columns(4)
        pe = c1.radio('Mothers past the channel exit', ['exclude', 'cap'],
                      index=['exclude', 'cap'].index(get(key, 'past_exit', 'exclude')),
                      help="exclude: left out (they have no length); cap: given the channel length while they are out")
        ch = c2.number_input('Channel length (px), for "cap"', 0.0, 5000.0, float(get(key, 'channel_px', 0) or 0), 10.0,
                             help='0 = the longest length measured', disabled=pe != 'cap')
        um = c3.number_input('µm per pixel', 0.0, 10.0, float(get(key, 'um_per_px', 0) or 0), 0.001, format='%.4f',
                             help='0 = keep pixels')
        gap = c4.number_input('Fill gaps of up to (grid points)', 0, 10, int(get(key, 'max_gap', 2)), 1)
        n_boot = st.select_slider('Resamples for the stability of the clusters', [0, 50, 100, 200, 500],
                                  value=get(key, 'n_boot', 100), help='0 = skip (faster)')
        sets = dict(t_end=t_end, step=step, n_phenotypes=k, past_exit=pe, channel_px=ch or None, um_per_px=um or None,
                    max_gap=gap, n_boot=n_boot)
        run_box(key, 'lengths', mm.run_length_phenotypes,
                dict(experiments=entries, step=step, t_end=t_end, n_phenotypes=k, n_boot=n_boot, max_gap=gap,
                     past_exit=pe, channel_px=ch or None, um_per_px=um or None), sets)
    show_run(key, lambda r: [('Mothers used', r.tables['mothers_used']),
                             ('Fraction of each phenotype in each condition, % (95 % interval over areas)',
                              fmt_fractions(r, 'length')),
                             ('Division phenotypes (rows) against length phenotypes (columns)', r.tables['divisions_vs_length'])])


def page_growth():
    key = 'growth'
    st.title(ANALYSES['growth']['page'])
    st.markdown('The elongation velocity of each mother split **exactly** into rate × length, $v = \\lambda L$. Given a '
                'control, two drugs and their combination: the **effect of each drug on each part** and the **Bliss '
                'prediction** of the combination, in a window of time. Same as notebook '
                '`03_growth_rate_length_bliss.ipynb`.')
    entries, conds, t_max = need_data()
    if len(conds) < 4:
        st.warning('This analysis needs four conditions: control, drug A, drug B and the combination.'); st.stop()
    with st.container(border=True):
        roles = roles_input(key, conds)
        c1, c2 = st.columns([1, 2])
        with c1: t_end = t_end_input(key, t_max)
        with c2: window = window_input(key, t_end or t_max)
        with st.expander('More settings'):
            c1, c2, c3 = st.columns(3)
            um = c1.number_input('µm per pixel', 0.0, 10.0, float(get(key, 'um_per_px', 0) or 0), 0.001, format='%.4f',
                                 help='0 = keep pixels')
            cover = c2.slider('A mother counts if its intervals cover at least', 0.1, 1.0, float(get(key, 'cover', 0.6)), 0.05,
                              help='fraction of the window')
            dtr = c3.slider('Intervals between images allowed (min)', 0.0, 60.0, tuple(float(x) for x in get(key, 'dt_range', [3, 25])), 1.0)
            c1, c2 = st.columns(2)
            n_boot = c1.select_slider('Bootstrap resamples', [200, 500, 1000, 2000], value=get(key, 'n_boot', 1000))
            along = c2.checkbox('Also along time (30-min windows)', value=get(key, 'along_time', True))
        sets = dict(roles=roles, window=list(window), t_end=t_end, um_per_px=um or None, cover=cover, dt_range=list(dtr),
                    n_boot=n_boot, along_time=along)
        run_box(key, 'growth', mm.run_growth_bliss,
                dict(experiments=entries, roles=roles, window=window, t_end=t_end, cover=cover, dt_range=tuple(dtr),
                     um_per_px=um or None, n_boot=n_boot, along_time=along), sets)
    show_run(key, lambda r: [('Log-effects relative to the control (95 % interval over areas)', r.tables['log_effects']),
                             ('Bliss prediction in the units of the data', r.tables['bliss_prediction'].round(4)),
                             ('Mothers in the window', r.tables['window_summary'].round(4))])


def page_quantiles():
    key = 'quantiles'
    st.title(ANALYSES['quantiles']['page'])
    st.markdown('Bliss on the **whole distributions** of velocity, rate and length: Bliss at every rank, the effects as '
                '**vectors in 3-d**, and **how much of each drug is in the combination**, the plane '
                '$Q_{AB}\\approx Q_{ctrl}\\,\\rho_A^{\\alpha}\\rho_B^{\\beta}$ ((1,1) = Bliss, (0,1) = B alone, '
                '(1,0) = A alone). Same as notebook `04_quantile_bliss.ipynb`.')
    entries, conds, t_max = need_data()
    if len(conds) < 4:
        st.warning('This analysis needs four conditions: control, drug A, drug B and the combination.'); st.stop()
    with st.container(border=True):
        roles = roles_input(key, conds)
        c1, c2 = st.columns([1, 2])
        with c1: t_end = t_end_input(key, t_max)
        with c2: window = window_input(key, t_end or t_max)
        names = {'v': 'velocity', 'lam': 'rate', 'L': 'length'}
        variables = st.multiselect('Variables', list(names), default=get(key, 'variables', ['v', 'lam', 'L']),
                                   format_func=names.get)
        other = st.text_input('Other windows to compare (optional)', value=get(key, 'other_windows_text', ''),
                              placeholder='e.g. 80-125, 95-170, 140-170',
                              help='The (α, β) table is repeated for these windows, to see whether the result depends on '
                                   'the window. Leave empty to skip.')
        with st.expander('More settings'):
            c1, c2, c3, c4 = st.columns(4)
            n_boot = c1.select_slider('Bootstrap resamples', [100, 200, 500, 1000], value=get(key, 'n_boot', 500))
            n_lev = c2.number_input('Quantile levels', 20, 500, int(get(key, 'n_levels', 100)), 10)
            v_min = c3.number_input('Lowest value used (control-median units)', 0.0, 1.0, float(get(key, 'v_min', 0.05)), 0.01)
            min_eff = c4.number_input('Smallest effect whose exponent is estimated', 0.0, 1.0,
                                      float(get(key, 'min_effect', 0.1)), 0.01)
            c1, c2, c3 = st.columns(3)
            um = c1.number_input('µm per pixel', 0.0, 10.0, float(get(key, 'um_per_px', 0) or 0), 0.001, format='%.4f',
                                 help='0 = keep pixels')
            cover = c2.slider('A mother counts if its intervals cover at least', 0.1, 1.0, float(get(key, 'cover', 0.6)), 0.05)
            dtr = c3.slider('Intervals between images allowed (min)', 0.0, 60.0, tuple(float(x) for x in get(key, 'dt_range', [3, 25])), 1.0)
        try:
            ow = [tuple(float(x) for x in w.split('-')) for w in re.split(r'[,;]', other) if w.strip()]
            assert all(len(w) == 2 and w[0] < w[1] for w in ow)
        except Exception:
            st.error("Write the other windows as 'start-end' separated by commas, e.g. 80-125, 95-170"); st.stop()
        if not variables:
            st.warning('Choose at least one variable.'); st.stop()
        sets = dict(roles=roles, window=list(window), t_end=t_end, variables=variables, other_windows_text=other,
                    n_boot=n_boot, n_levels=n_lev, v_min=v_min, min_effect=min_eff, um_per_px=um or None, cover=cover,
                    dt_range=list(dtr))
        run_box(key, 'quantiles', mm.run_quantile_bliss,
                dict(experiments=entries, roles=roles, window=window, t_end=t_end, variables=variables, other_windows=ow,
                     cover=cover, dt_range=tuple(dtr), um_per_px=um or None, n_levels=n_lev, v_min=v_min,
                     min_effect=min_eff, n_boot=n_boot), sets)

    def tabs(r):
        out = [('(α, β): how much of each drug is in the combination', r.tables['alpha_beta'].T.astype(str)),
               ('The effects as vectors: angles (°) and distances', r.tables['vectors_3d'].round(3).T)]
        if 'alpha_beta_windows' in r.tables:
            out.append(('(α, β) in other windows', r.tables['alpha_beta_windows'].astype(str)))
        return out
    show_run(key, tabs)


def page_help():
    st.title('Help')
    st.markdown(f"""
**What this is.** A point-and-click version of the analysis notebooks of this folder. It reads the Excel sheets of
the mother cells written by the mother machine pipeline (`Stacks/Excel/<area>-<date>_longitud_madres.xlsx`) and
runs the same analyses with the same code.

### How to use it

1. **1 · Experiments**: choose each folder of Excel files and say which condition each group of areas is (and, if
   you know it, when the flow started: that is time 0). The page checks that everything can be read.
2. Choose an analysis in the panel on the left, adjust the settings (each one has a ⓘ with an explanation) and
   press **▶ Run**.
3. The figures and tables appear below and are saved in the **results folder** (panel on the left), in
   `<analysis>/<run name>/`: figures as PNG (200 dpi, sized for slides) and SVG (vector, to edit them in Inkscape or Illustrator: **⬇ SVG** under each figure), tables as CSV (open them with Excel), and
   `settings.json` with everything needed to repeat the run (**↩ Load a previous run**).

The experiments and the last settings of each analysis are remembered the next time you open the interface.

### The analyses

| page | what it shows |
|---|---|
| 2 · Growth curves | velocity, rate and length of every mother along time, and the median of each condition; after a run, **⬇ Download the trajectories** gives a CSV with the trajectory of every mother |
| 3 · Division phenotypes | which division patterns there are, and how often each condition shows each one |
| 4 · Length phenotypes | the same with the length (filaments, arrested cells) |
| 5 · Rate × length and Bliss | does a drug change the velocity through the rate or through the length; is the combination what Bliss predicts |
| 6 · Bliss on quantiles | the same on the whole distributions; how much of each drug is in the combination (α, β) |

The notebooks (`01_…ipynb` to `05_…ipynb`) explain every step and every formula in detail.

### If it gets stuck

| what you see | what is happening | what to do |
|---|---|---|
| "Running…" or "Reading the Excel files…" for minutes, the bar does not move | the Excel files are in **OneDrive** (or a network drive) and are being downloaded one by one | right-click the data folder › **Always keep on this device** and wait for the green ticks; or copy the data to a local folder (e.g. Documents) and choose that one in 1 · Experiments |
| the bar moves, slowly | the resampling (bootstrap) of 3 · and 6 · takes time with many mothers | wait (the bar shows how many are done), or use fewer resamples in "More settings" |
| you want to cancel a run | | press **Stop** (top right of the page). If that does not work, close the black window and open the interface again |
| the page turns grey or says "Connecting…" | the program in the black window stopped (the window was closed, or the computer went to sleep) | open the interface again with start_windows.bat / start_mac.command; your experiments and settings are kept |
| the browser says "This site can't be reached" | the interface is still starting, or it stopped | wait 20 s and reload the page; look at the black window for messages |
| "Choose…" does nothing | the window to choose the folder opened behind the browser | look for it in the taskbar (Windows) or the Dock (Mac); or paste the path in the box |
| a change in an Excel file is not seen | the file was not saved, or the page used the copy it had read before | save the file in Excel, then press **🔄 Read the files again** in 1 · Experiments |

### If something fails

Every error is shown in red with **What to do** under it. The most common ones:

- **A file is locked / permission denied**: close the Excel files and any open figure of the results; if the
  results folder is in OneDrive, choose one outside OneDrive.
- **An Excel file is damaged / is not a real .xlsx**: open it in Excel and save it again as *Excel Workbook
  (.xlsx)* with the same name; a file that is still downloading from OneDrive also looks damaged.
- **A folder was not found**: it was moved or renamed; fix the line in 1 · Experiments.
- **The data or settings do not fit**: the message says which file, condition or setting (e.g. a window outside
  the time of the data, too few mothers in a window, the same condition in two roles).
- **The black window closes as soon as it opens**: double-click the installer again (install_windows.bat /
  install_mac.command); at the end it checks that everything is installed.

**Log file.** Everything the interface does and every error is written to
`{LOG_FILE}`. If you need help, send that file and a screenshot.

### Editing the Excel files by hand

Every run reads the files again, so corrections are used at once (save the file first). A length typed in any cell
is used (also in red, yellow or grey cells; `23,5` works); a number in the row below the mother adds a division,
deleting it removes it; a comment in the mother row saying `sin división`, `lost` or `perdida` marks the mother as
lost from there (delete it if you fixed the tracking by hand), other comments are just notes. Extra rows (a title,
an empty row) are ignored, but do not insert a row between a mother and its daughter row. See the README.

### Conventions

Time 0 is the flow start if given, otherwise the first image of the folder. A mother is lost when its top cell
changes without a division or the channel empties; lost mothers are left out where the whole trajectory is needed.
Intervals (95 %) are bootstraps over **areas**: with one experiment per condition they do not include the variation
between days. To stop the interface, close the black window.
""")


# ============================================================================================== dispatch
try:
    {PAGES[0]: page_experiments, ANALYSES['curves']['page']: page_curves, ANALYSES['divisions']['page']: page_divisions,
     ANALYSES['lengths']['page']: page_lengths, ANALYSES['growth']['page']: page_growth,
     ANALYSES['quantiles']['page']: page_quantiles}.get(page, page_help)()
except Exception as e:  # noqa: BLE001
    if type(e).__name__ in ('StopException', 'RerunException', 'RerunData'):
        raise                                                            # st.stop() / st.rerun(): not errors
    show_error(e, f'page {page}')
finally:
    st.session_state.last_page = page
