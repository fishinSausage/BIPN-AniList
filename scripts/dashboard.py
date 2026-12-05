#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""What START.bat shows: runs the stages one after another and prints their results as one table.

    stage 1      LightGCN grid search                      (LightGCN/grid_search.py)
    stage 2 ...  one stage per derived behavior of SEARCH_COLUMNS: BIPN with that behavior + like,
                 compared with plain BIPN (likes only) on the same users (BIPN/codes/column_search.py).
                 Plain BIPN on all users is trained once, inside the first of these stages, and the
                 later ones reuse it.

The window shows only three things:
  * the results table: one row is added when a run has finished, in the same columns for every
    model. Nothing is redrawn, so the window scrolls like any other and old rows stay above.
  * one line at the bottom that says what is running right now
  * a short message if a stage fails
Everything the stages print themselves (every epoch, every warning, the full error text) goes to
a log file in the logs folder; its path is shown at the top.

All stages read the same train, validation and test csv (chosen once, in stage 1) and are scored
the same way. BIPN's settings, the sample share of a two-step search (SEARCH_SAMPLE) and the
number of cut-offs that go on to all users (SEARCH_TOP) are the ones at the top of
BIPN/scripts/setup_and_train_anilist.bat.

Safe to stop and start again: every stage skips what it has already finished, and its rows are
printed again.
"""
import argparse
import codecs
import collections
import csv
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata

# the derived behaviors that stages 2, 3, ... search, in this order (see BIPN/codes/column_search.py)
SEARCH_COLUMNS = ['recently_read', 'liked_author', 'liked_genre']

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LIGHTGCN = os.path.join(ROOT, 'LightGCN')
BIPN = os.path.join(ROOT, 'BIPN')
LOGS = os.path.join(ROOT, 'logs')
SETUP_BAT = os.path.join(BIPN, 'scripts', 'setup_and_train_anilist.bat')
LAST_FILES = os.path.join(LIGHTGCN, 'cache', 'last_files.json')          # the CSVs chosen in stage 1
LIGHTGCN_RESULT = os.path.join(LIGHTGCN, 'results', 'best_result.json')
COLUMN_SEARCH = os.path.join(BIPN, 'codes', 'column_search.py')

ROW = ' %-30s %-8s %-10s  %-8s %-10s  %s'      # label, validation ndcg, recall, test ndcg, recall, last column
ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
LOG_PREFIX = re.compile(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ \| \w+\s*\| \S+ - ')   # time | level | place - of BIPN's log


def read_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def bat_settings():
    """The settings at the top of BIPN's start file."""
    found = {'LR': '0.001', 'BETA': '0.3', 'GAMMA': '0.001', 'BATCH_SIZE': '512', 'SAVE_MINUTES': '30',
             'SEARCH_SAMPLE': '0.1', 'SEARCH_REPEATS': '3', 'SEARCH_TOP': '3'}
    try:
        with open(SETUP_BAT, encoding='ascii', errors='replace') as f:
            for line in f:
                match = re.match(r'set "(\w+)=([^"]*)"', line.strip())
                if match and match.group(1) in found:
                    found[match.group(1)] = match.group(2)
    except OSError:
        pass
    return found


def column_configs():
    """COLUMNS of BIPN/codes/column_search.py: the cut-offs of every derived column and how they are searched."""
    sys.path.insert(0, os.path.join(BIPN, 'codes'))
    try:
        import column_search
        return column_search.COLUMNS
    except Exception:
        return {}
    finally:
        sys.path.pop(0)


def search_csv(column):
    return os.path.join(BIPN, '%s_search_results.csv' % column)


def clock(seconds):
    seconds = int(seconds)
    return '%02d:%02d:%02d' % (seconds // 3600, seconds % 3600 // 60, seconds % 60)


def f4(value):
    return '%.4f' % float(value)


def metrics(result):
    """A result file's four numbers as text: validation ndcg, recall, test ndcg, recall."""
    return [f4(result[part][key]) for part in ('validation', 'test') for key in ('ndcg@20', 'recall@20')]


def fit(text, cells):
    """text cut so that it takes at most this many screen cells (Korean and other wide characters take two)."""
    used, kept = 0, []
    for char in text:
        size = 2 if unicodedata.east_asian_width(char) in ('W', 'F', 'A') else 1
        if used + size > cells:
            break
        kept.append(char)
        used += size
    return ''.join(kept)


# ---- the window and the log file ----------------------------------------------------------------
class Terminal:
    """Prints table rows that stay, and one status line at the bottom that is rewritten in place.

    The status line is only drawn in a real console window; with the output sent to a file there
    are only the rows. Everything given to log() goes to the log file, never to the window.
    """

    def __init__(self, log_path, force_status=False):
        self.live = force_status or sys.stdout.isatty()
        self.status_text = ''
        self.log_path = log_path
        self.log_file = open(log_path, 'a', encoding='utf-8')

    def width(self):
        return max(40, shutil.get_terminal_size((120, 30)).columns)

    def _wipe(self):
        if self.live and self.status_text:
            sys.stdout.write('\r' + ' ' * (self.width() - 1) + '\r')

    def _draw(self):
        if self.live and self.status_text:
            sys.stdout.write('\r' + fit(self.status_text, self.width() - 1))
        sys.stdout.flush()

    def row(self, text=''):
        """A line that stays in the window (and is copied to the log file)."""
        self._wipe()
        sys.stdout.write(text + '\n')
        self._draw()
        self.log('[window] ' + text)

    def status(self, text):
        """What is running right now: replaces the line at the bottom."""
        if text != self.status_text:
            self._wipe()
            self.status_text = text
            self._draw()

    def log(self, text):
        self.log_file.write(text + '\n')
        self.log_file.flush()

    def wait_for_key(self):
        """Keeps the window open until a key is pressed (only when a person is at the keyboard)."""
        self.status('')
        if not (sys.stdout.isatty() and sys.stdin and sys.stdin.isatty()):
            return
        self.row(' Press any key to close this window.')
        try:
            import msvcrt
            msvcrt.getch()
        except ImportError:
            try:
                input()
            except EOFError:
                pass

    def close(self):
        self.status('')
        self.log_file.close()


# ---- what is known so far ----------------------------------------------------------------------
class State:
    def __init__(self, n_stages, configs, sample, top, repeats, only_columns=None):
        self.started, self.stage_started = time.time(), time.time()
        self.n_stages, self.stage, self.title, self.progress = n_stages, 0, '', ''
        self.sample, self.n_candidates, self.repeats = sample, top, repeats
        self.files, self.counts, self.described = {}, {}, False
        self.lightgcn = None                             # the result file of stage 1
        self.tail = collections.deque(maxlen=40)         # the last lines the running stage printed
        self.run = {'epoch': 0, 'best': None, 'best_epoch': 0}   # the BIPN run going on
        # one search per derived column: stages 2, 3, ... after LightGCN, or with only_columns
        # (--columns) just those searches, stages 1, 2, ... without LightGCN
        self.with_lightgcn = not only_columns
        if only_columns:
            self.columns = [c for c in only_columns if c in configs]
        else:
            self.columns = [c for c in SEARCH_COLUMNS if c in configs][:max(0, n_stages - 1)]
        self.searches = {}
        for number, column in enumerate(self.columns, 2 if self.with_lightgcn else 1):
            config = configs[column]
            self.searches[column] = {
                'stage': number, 'percents': config['percents'], 'sign': config.get('sign', ''),
                'flag': bool(config.get('flag')), 'unit': '' if config.get('count') else '%',
                'no_plain': bool(config.get('no_plain')),
                'name': config.get('derived', column),     # the behavior's name in the rows
                'two_steps': sample < 1.0 and not config.get('all_users'),
                # read from the search's results file: sample {(sample number, cut-off): row},
                # sample_mean {cut-off: row}, all {cut-off: row}; the cut-off is None for plain BIPN
                'sample': {}, 'sample_mean': {}, 'all': {}, 'candidates': [], 'best': None,
                'printed': set(), 'headers': set(), 'told_candidates': False}


def show_status(term, state):
    """The line at the bottom: which stage, what it is doing, for how long."""
    if not state.stage:
        return
    now = time.time()
    term.status(' > stage %d of %d: %s - %s   [this stage %s, in total %s]'
                % (state.stage, state.n_stages, state.title, state.progress or 'starting',
                   clock(now - state.stage_started), clock(now - state.started)))


def describe_data(term, state):
    """Once, as soon as the CSVs have been read: which files and how much data, then the head of the table."""
    if state.described:
        return
    state.described = True
    if state.files:
        info = ' ' + ' - '.join(os.path.basename(state.files[p]) for p in ('train', 'validation', 'test') if p in state.files)
        if state.counts.get('users'):
            info += '    {:,} users - {:,} titles'.format(state.counts['users'], state.counts['titles'])
        if state.counts.get('likes'):
            info += ' - {:,} train likes'.format(state.counts['likes'])
        term.row(info)
    term.row()
    term.row(' %-30s %-19s  %-19s' % ('ALL USERS', 'validation', 'test'))
    term.row(ROW % ('', 'NDCG@20', 'Recall@20', 'NDCG@20', 'Recall@20', ''))


# ---- running a stage ---------------------------------------------------------------------------
def reader(pipe, events):
    """Turns what a stage prints into ('line', text) events; ('end', None) when it stops. Progress bars are dropped."""
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    text, after_cr = '', False
    while True:
        chunk = os.read(pipe.fileno(), 4096)
        if not chunk:
            break
        for char in decoder.decode(chunk):
            if char == '\n':
                events.put(('line', text))
                text, after_cr = '', False
            elif char == '\r':
                after_cr = True
            else:
                if after_cr:                       # a carriage return without a line feed: a progress bar being redrawn
                    text, after_cr = '', False
                text += char
    if text:
        events.put(('line', text))
    events.put(('end', None))


def run(command, cwd, term, state, on_line):
    """Runs one step of a stage. Its output goes to the log file and to on_line. Returns its exit code."""
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    term.log('\n$ ' + ' '.join(command))
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    events = queue.Queue()
    threading.Thread(target=reader, args=(process.stdout, events), daemon=True).start()
    while True:
        try:
            kind, text = events.get(timeout=1.0)
        except queue.Empty:
            kind, text = 'tick', None
        if kind == 'end':
            break
        if kind == 'line':
            text = LOG_PREFIX.sub('', ANSI.sub('', text)).replace('\t', '    ').rstrip()
            term.log(text)
            if text:
                state.tail.append(text)
            on_line(text)
        show_status(term, state)
    return process.wait()


def bipn_progress(state, line):
    """Follows a BIPN training run through what main.py logs. Returns the text for the status line."""
    match = re.search(r'epoch (\d+) [\d.]+s Train loss', line)
    if match:
        state.run['epoch'] = int(match.group(1))
    match = re.search(r"validate (\d+) cost time .*'ndcg@20': ([\d.]+)", line)
    if match and (state.run['best'] is None or float(match.group(2)) > state.run['best']):
        state.run['best'], state.run['best_epoch'] = float(match.group(2)), int(match.group(1))
    if 'Reading ' in line or 'million rows read' in line:
        return 'converting the CSVs'
    if state.run['best'] is not None:
        return 'epoch %d done, best NDCG@20 so far %.4f (epoch %d)' % (state.run['epoch'], state.run['best'], state.run['best_epoch'])
    if state.run['epoch']:
        return 'epoch %d done' % state.run['epoch']
    return None


def stage_lightgcn(args, term, state, settings):
    state.progress = 'choose the three CSVs in the windows that open'
    progress = {'done': 0, 'total': 3 if args.lightgcn_search == 'focused' else 20, 'left': '', 'best': None}

    def describe():
        text = '%d of %d combinations done' % (progress['done'], progress['total'])
        if progress['best']:   # taken from what the search prints; its result file is only read when it has ended
            text += ', best NDCG@20 so far %s' % progress['best']
        return text + progress['left']

    def on_line(line):
        match = re.match(r'\s+(train|validation|test):\s+(.+\.csv)\s*$', line, re.I)
        if match:
            state.files[match.group(1).lower()] = match.group(2)
        match = re.match(r'\s+users (\d+) \| titles (\d+)', line)
        if match:
            state.counts.update(users=int(match.group(1)), titles=int(match.group(2)))
        match = re.match(r'\s+train: \d+ rows, (\d+) likes', line)
        if match:
            state.counts['likes'] = int(match.group(1))
        if line.startswith('[3/4]'):
            state.progress = 'reading the CSVs'
        match = re.match(r'\[4/4\] Grid search: (\d+) combinations', line)
        if match:
            progress['total'] = int(match.group(1))
            describe_data(term, state)
            state.progress = describe()
        match = re.match(r'(\d+) combinations were already finished', line)
        if match:
            progress['done'] = int(match.group(1))
            state.progress = describe()
        if re.match(r'=== \d+ of \d+:', line):
            left = re.search(r'about ([\d.]+) hours left', line)
            progress['left'] = ', about %s h left' % left.group(1) if left else ''
            state.progress = describe()
        match = re.match(r'best so far: .* validation ndcg@20 ([\d.]+)', line)
        if match:
            progress['best'] = match.group(1)
            state.progress = describe()
        match = re.match(r'(\d+) of (\d+) combinations finished', line)
        if match:
            progress['done'] = int(match.group(1))
            state.progress = describe()

    command = [sys.executable, '-u', os.path.join(LIGHTGCN, 'grid_search.py'), '--device', args.device,
               '--search', args.lightgcn_search]
    for part in ('train', 'validation', 'test'):
        if getattr(args, part):
            command += ['--' + part, getattr(args, part)]
    if args.max_epochs:
        command += ['--max_epochs', str(args.max_epochs)]
    code = run(command, LIGHTGCN, term, state, on_line)
    result = read_json(LIGHTGCN_RESULT)
    if code != 0 or not result:
        return False
    state.lightgcn = result
    describe_data(term, state)
    best = result.get('best_hyperparameters', {})
    term.row(ROW % tuple(['1 LightGCN  grid search'] + metrics(result)
                         + ['lambda %g - %s layers - epoch %s' % (best.get('lambda', 0), best.get('layers', '?'),
                                                                 result.get('best_epoch', '?'))]))
    return True


def files_argument():
    return ['--files_json', LAST_FILES] if os.path.exists(LAST_FILES) else []


def read_search_table(search, column):
    """Fills the rows of a cut-off search from <column>_search_results.csv, in the order the runs finished."""
    table = {'sample': {}, 'sample_mean': {}, 'all': {}}
    candidates, best = [], None
    try:
        with open(search_csv(column), encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                percent = int(float(row['cutoff_percent'])) if row['cutoff_percent'] else None
                entry = {'values': [f4(row[name]) for name in ('validation_ndcg@20', 'validation_recall@20',
                                                               'test_ndcg@20', 'test_recall@20')],
                         'gain': row.get('validation_ndcg@20_minus_plain', ''),
                         'sd': row.get('validation_ndcg@20_minus_plain_sd') or '',
                         'value_sd': row.get('validation_ndcg@20_sd') or ''}     # no_plain columns: spread of ndcg itself
                if row['step'] == 'sample':
                    table['sample'][(int(row.get('sample') or 1), percent)] = entry
                elif row['step'] in table:
                    table[row['step']][percent] = entry
                if row.get('candidate') == 'yes':
                    candidates.append(percent)
                if row.get('best') == 'yes':
                    best = percent
    except (OSError, ValueError, KeyError):
        return
    search['sample'], search['sample_mean'], search['all'] = table['sample'], table['sample_mean'], table['all']
    if candidates:
        search['candidates'] = sorted(candidates)
    search['best'] = best


def cutoff_name(column, search, percent):
    """How a run of a column is called in the table: '+ recently_read 30%', '+ liked_author >40%', '+ favorite'."""
    if search['flag']:
        return '+ %s' % search['name']
    return '+ %s %s%d%s' % (search['name'], search['sign'], percent, search['unit'])


def print_search_rows(term, state, column, finished=False):
    """Adds the rows of a cut-off search that have finished since the last call."""
    search = state.searches[column]
    stage = search['stage']

    def header(key, text):
        if key not in search['headers'] and not search['flag']:
            search['headers'].add(key)
            term.row()
            term.row(text)

    def label(percent):
        return '        ' + ('likes only' if percent is None else cutoff_name(column, search, percent))

    def versus(gain):
        """The last column of a cut-off's row; empty for a column without plain BIPN (no_plain)."""
        return gain + ' vs likes only' if gain else ''

    # step 1: one block per sample, rows added as the runs finish
    for (repeat, percent), row in search['sample'].items():
        if ('sample', repeat, percent) in search['printed']:
            continue
        search['printed'].add(('sample', repeat, percent))
        if repeat == 1:
            header(('sample', 1), ' %d %s, step 1, sample 1 of %d: every cut-off on a %g%% USER SAMPLE '
                                  '(not comparable with the rows above)' % (stage, column, state.repeats, 100 * state.sample))
        else:
            header(('sample', repeat), ' %d %s, step 1, sample %d of %d: the same on other users'
                   % (stage, column, repeat, state.repeats))
        last = 'baseline (same users)' if percent is None else versus(row['gain'])
        term.row(ROW % tuple([label(percent)] + row['values'] + [last]))
    # step 1 decided: the mean over the samples, which the candidates are chosen by
    if search['two_steps'] and search['candidates']:
        if state.repeats > 1:
            for percent, row in search['sample_mean'].items():
                if ('mean', percent) in search['printed']:
                    continue
                search['printed'].add(('mean', percent))
                header('mean', ' %d %s, step 1: MEAN of the %d samples (sd = how much %s varied between them)'
                       % (stage, column, state.repeats, 'validation NDCG@20' if search['no_plain'] else 'the gain'))
                if percent is None:
                    last = 'baseline (mean)'
                elif search['no_plain']:
                    last = 'sd ' + row['value_sd'] if row['value_sd'] else ''
                else:
                    last = row['gain'] + (' sd ' + row['sd'] if row['sd'] else '') + ' vs likes only'
                if percent is not None and percent in search['candidates']:
                    last += '  <- candidate'
                term.row(ROW % tuple([label(percent)] + row['values'] + [last]))
        if not search['told_candidates']:
            search['told_candidates'] = True
            term.row('        -> the best %d by mean %s go on to all users: %s'
                     % (len(search['candidates']), 'validation NDCG@20' if search['no_plain'] else 'gain',
                        ', '.join('%d%s' % (p, search['unit']) for p in search['candidates'])))
    # step 2 (or the only step): all users
    for percent, row in search['all'].items():
        if ('all', percent) in search['printed']:
            continue
        search['printed'].add(('all', percent))
        if search['two_steps']:
            header('all', ' %d %s, step 2: the candidates on ALL USERS' % (stage, column))
        else:
            header('all', ' %d %s: every cut-off on ALL USERS' % (stage, column))
        if percent is None:
            term.row(ROW % tuple([label(None)] + row['values'] + ['baseline (same users)']))
        elif search['flag']:
            name = ('%d BIPN ' % stage).ljust(8) + cutoff_name(column, search, percent)
            term.row(ROW % tuple([name] + row['values'] + [versus(row['gain'])]))
        else:
            term.row(ROW % tuple([label(percent)] + row['values'] + [versus(row['gain'])]))
    if finished and search['no_plain'] and search['best'] is not None and search['best'] in search['all']:
        term.row('        -> best: %s (highest validation NDCG@20 on all users; no plain BIPN run to compare with)'
                 % cutoff_name(column, search, search['best']))
    elif finished and not search['flag'] and search['best'] is not None and search['best'] in search['all']:
        gain = search['all'][search['best']]['gain']
        verdict = '' if gain.startswith('+') and float(gain) > 0 else ', which does not beat likes only'
        term.row('        -> best: %s (%s vs likes only%s)' % (cutoff_name(column, search, search['best']), gain, verdict))


def search_stage(column):
    """The stage that searches the cut-off of one derived column."""
    def stage_search(args, term, state, settings):
        search = state.searches[column]
        current = {'name': 'likes only'}
        state.progress = 'starting'
        describe_data(term, state)     # the head of the table, when no LightGCN stage has printed it

        def on_line(line):
            match = re.match(r'=== (sample \d+/\d+|all users), run (\d+) of (\d+): (.*) ===', line)
            if match:
                current['name'] = '%s (%s, run %s of %s)' % (
                    match.group(4).replace('like  (plain BIPN)', 'likes only'), match.group(1), match.group(2), match.group(3))
                current['text'] = 'converting the CSVs'
                state.run = {'epoch': 0, 'best': None, 'best_epoch': 0}
            text = bipn_progress(state, line)
            if text:
                current['text'] = text
            elif 'Already converted' in line or 'written to' in line:
                current['text'] = 'loading the data'
            state.progress = '%s, %s' % (current['name'], current.get('text', 'starting'))
            if re.match(r'\d+ runs finished', line) or line.startswith('Candidates for step 2'):
                read_search_table(search, column)
                print_search_rows(term, state, column)

        command = [sys.executable, '-u', COLUMN_SEARCH, '--column', column, '--device', args.device,
                   '--lr', settings['LR'], '--log_reg', settings['BETA'], '--reg_weight', settings['GAMMA'],
                   '--batch_size', settings['BATCH_SIZE'], '--save_minutes', settings['SAVE_MINUTES'],
                   '--sample', str(state.sample), '--repeats', str(state.repeats),
                   '--top', str(state.n_candidates)]
        given = [(part, getattr(args, part)) for part in ('train', 'validation', 'test') if getattr(args, part)]
        if len(given) == 3:      # the CSVs given to this screen; otherwise the ones chosen for LightGCN or converted last
            for part, path in given:
                command += ['--' + part, path]
        else:
            command += files_argument()
        code = run(command, BIPN, term, state, on_line)
        read_search_table(search, column)
        print_search_rows(term, state, column, finished=code == 0)
        return code == 0
    return stage_search


def stages_of(state):
    """(title, function) for every stage that is run."""
    stages = [('LightGCN grid search', stage_lightgcn)] if state.with_lightgcn else []
    stages += [('BIPN + %s' % column, search_stage(column)) for column in state.columns]
    return stages if not state.with_lightgcn else stages[:state.n_stages]


def main():
    parser = argparse.ArgumentParser(description='Run the LightGCN grid search and the column searches '
                                                 'one after another and print their results as one table.')
    parser.add_argument('--device', default='auto', help='auto (default), cpu, or a CUDA device such as cuda:0')
    parser.add_argument('--lightgcn-search', choices=('focused', 'paper'), default='focused',
                        help='stage 1: focused (3 combinations, default) or paper (20 combinations)')
    parser.add_argument('--stages', type=int, default=1 + len(SEARCH_COLUMNS), choices=range(1, 2 + len(SEARCH_COLUMNS)),
                        help='how many of the stages to run')
    for part in ('train', 'validation', 'test'):
        parser.add_argument('--' + part, help='%s CSV; an Explorer window asks for it when left out' % part)
    parser.add_argument('--max_epochs', type=int, help='for a quick test: epoch limit of every LightGCN run')
    parser.add_argument('--sample', type=float, help='for a quick test: share of users of a sample step instead of SEARCH_SAMPLE')
    parser.add_argument('--repeats', type=int, help='for a quick test: number of samples of a sample step instead of SEARCH_REPEATS')
    parser.add_argument('--status', action='store_true', help='for testing: draw the status line although the output is not a window')
    parser.add_argument('--columns', nargs='+', metavar='COLUMN',
                        help='run only the cut-off searches of these columns (COLUMNS of BIPN/codes/column_search.py), '
                             'without the LightGCN stage; used by BIPN/scripts/search_silent_drop.bat and search_engaged_span.bat')
    args = parser.parse_args()
    configs = column_configs()
    if args.columns:
        unknown = [c for c in args.columns if c not in configs]
        if unknown:
            parser.error('unknown column(s): %s; known: %s' % (', '.join(unknown), ', '.join(sorted(configs))))
    # Child stages run in their own folders; resolve CSVs from the caller's folder first.
    for part in ('train', 'validation', 'test'):
        path = getattr(args, part)
        if path:
            path = os.path.abspath(os.path.expanduser(path))
            if not os.path.isfile(path):
                parser.error('--%s CSV was not found: %s' % (part, path))
            setattr(args, part, path)
    import torch
    if args.device == 'auto':
        args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        print('Device: %s' % args.device, flush=True)
    elif args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use --device cpu or fix the NVIDIA driver.')
    try:
        sys.stdout.reconfigure(errors='replace')   # a character the window cannot show must not stop the run
    except (AttributeError, ValueError):
        pass

    settings = bat_settings()
    sample = args.sample if args.sample else float(settings['SEARCH_SAMPLE'])
    repeats = args.repeats if args.repeats else int(settings['SEARCH_REPEATS'])
    state = State(args.stages, configs, sample, int(settings['SEARCH_TOP']), repeats, only_columns=args.columns)
    stages = stages_of(state)
    state.n_stages = len(stages)
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, time.strftime('start_%Y-%m-%d_%H-%M-%S.log'))
    term = Terminal(log_path, force_status=args.status)
    try:
        what = 'AniList baselines' if state.with_lightgcn else 'BIPN + ' + ', '.join(state.columns)
        term.row(' %s - %d stage(s) - started %s' % (what, len(stages), time.strftime('%Y-%m-%d %H:%M')))
        term.row(' This window shows the results and, on the last line, what is running.')
        term.row(' Everything the models print, and the details of an error, are in the log file:')
        term.row('   ' + log_path)
        for number, (title, function) in enumerate(stages, 1):
            state.stage, state.title, state.progress, state.stage_started = number, title, 'starting', time.time()
            state.tail.clear()
            term.log('\n######## stage %d of %d: %s ########' % (number, len(stages), title))
            show_status(term, state)
            if not function(args, term, state, settings):
                term.status('')
                term.row()
                term.row(' Stage %d of %d (%s) FAILED after %s.' % (number, len(stages), title, clock(time.time() - state.stage_started)))
                for text in list(state.tail)[-6:]:
                    term.row('   | ' + text)
                term.row(' The full messages are in the log file: ' + log_path)
                term.row(' Fix it and start this again: everything that has finished is skipped.')
                term.wait_for_key()
                return 3
        term.status('')
        term.row()
        term.row(' All %d stages finished in %s. The results are kept in:' % (len(stages), clock(time.time() - state.started)))
        if state.with_lightgcn:
            term.row('   LightGCN\\results\\best_result.json, best_model.pth, grid_results.csv')
        if state.columns:
            term.row('   BIPN\\<column>_search_results.csv and BIPN\\<column>_search_best.json for: ' + ', '.join(state.columns))
            if not all(state.searches[c]['no_plain'] for c in state.columns):
                term.row('   BIPN\\check_point\\anilist_likes_result.json (plain BIPN, likes only, all users)')
        term.wait_for_key()
        return 0
    finally:
        term.close()


if __name__ == '__main__':
    sys.exit(main())
