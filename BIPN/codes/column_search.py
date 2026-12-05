#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Does one more, derived behavior help BIPN, and which cut-off is best?

Started by search_recently_read.bat for the column recently_read, and by search_<column>.bat
for the other columns. A derived behavior is
not a column of the CSVs: the converter works it out from the train csv with one number,
the cut-off (data/AniList/data_process.py, DERIVED).

The procedure is the same for every column:

    step 1, on samples of the users (SEARCH_SAMPLE, about 3,500 users at 0.1)
        plain BIPN ("like" is the only behavior) and BIPN with the column + like at every
        cut-off of the column's list in COLUMNS, on SEARCH_REPEATS (3) different samples.
        On each sample a cut-off's gain is its validation ndcg@20 minus plain BIPN's on the
        same sample; the SEARCH_TOP cut-offs with the best mean gain are the candidates.
    step 2, on all users
        plain BIPN and BIPN with the column + like at each candidate. The best of them by
        validation ndcg@20 is the cut-off that is kept.

Step 1 is cheap and only narrows the list down, because neighboring cut-offs differ by
little and a run on all users takes hours; step 2 decides. One small run is noisy (which
users were drawn, how training happened to go), so step 1 averages over several samples
instead of trusting one; the spread of the three gains shows how much of a difference is
noise. A column marked all_users in
COLUMNS (liked_author, liked_genre) has no step 1: each of its cut-offs is run on all users. Every run uses the same
settings and the same train, validation and test csv, and is scored like the LightGCN
baseline (recall@20 and ndcg@20 on the validation / test rows with eval_like = 1). Test is
only reported, never used to choose.

To add a column:
    1. data/AniList/data_process.py: write its function and list it in DERIVED
    2. here: add the column and its cut-offs (in percent) to COLUMNS
    3. scripts: copy search_recently_read.bat and change SEARCH_COLUMN in the copy

Safe to stop and start again: finished runs are skipped, and the run that was going on
continues from its last save. What is kept, next to the codes folder:
    <column>_search_results.csv   every run of both steps
    <column>_search_best.json     the cut-off that was kept and its results
"""
import argparse
import csv
import json
import os
import subprocess
import sys

# column -> how its cut-off is searched
#   percents   the cut-offs to try, in percent (what a cut-off means is decided by the column's function)
#   sign       put before the percent in the tables ('>' for "share above ...")
#   all_users  True = no sample step, every cut-off is run on all users. For a column that marks few rows:
#              a run is then cheap, and the differences are too small to rank the cut-offs on a sample.
#   count      True = the cut-offs are whole numbers given to the converter as they are, not percents
#              (the tables and files still call them cutoff_percent, so the screen can read them)
#   derived    the behavior of data_process.py's DERIVED that is searched, when it is not the column's own name:
#              a second search of the same behavior with other cut-offs. Runs are named after the behavior,
#              so the two searches share the runs they have in common.
#   no_plain   True = no plain BIPN run; step 1 ranks the cut-offs by their mean validation ndcg@20 (the
#              same order as the mean gain, since all cut-offs run on the same samples) and shows its spread
COLUMNS = {
    # the latest N percent of each user's rows
    'recently_read': {'percents': [10, 20, 30, 40, 50, 60, 70, 80, 90]},
    # the user likes more than N percent of the other titles by the author. The share is nearly always a
    # simple fraction (1 of 2, 1 of 3, all), so these five cut-offs are the ones that select different rows.
    'liked_author': {'percents': [0, 20, 40, 50, 90], 'sign': '>', 'all_users': True},
    # unfinished titles of 20+ chapters of which the user has read at least N percent
    'deep_read': {'percents': [10, 20, 30, 40, 50, 60, 70, 80, 90]},
    # read titles (progress > 0) whose percentile rank by progress among the user's read titles is >= N percent
    'high_progress': {'percents': [10, 20, 30, 40, 50, 60, 70, 80, 90]},
    # titles the user has read again at least N times; only 4 cut-offs, so each is run on all users
    'reread': {'percents': [1, 2, 3, 4], 'count': True, 'all_users': True},
    # the user likes more than N percent of the other titles of the genre; every cut-off on all users,
    # because the effect is too small to rank on a sample. Each step roughly halves the rows it marks.
    'liked_genre': {'percents': [10, 20, 30, 40, 50, 60, 70, 80, 90], 'sign': '>', 'all_users': True},
    # yes / no behaviors: no cut-off, so one run on all users each (flag). favorite = the user's favourites;
    # the six statuses, one at a time on top of "like", show what each status adds by itself.
    'favorite': {'percents': [1], 'flag': True, 'all_users': True},
    'planning': {'percents': [1], 'flag': True, 'all_users': True},
    'current': {'percents': [1], 'flag': True, 'all_users': True},
    'paused': {'percents': [1], 'flag': True, 'all_users': True},
    'completed': {'percents': [1], 'flag': True, 'all_users': True},
    'repeating': {'percents': [1], 'flag': True, 'all_users': True},
    'dropped': {'percents': [1], 'flag': True, 'all_users': True},
    # a title still marked CURRENT that the user has left untouched for at least N days, counted back from the
    # user's latest update (count: N is in days). Only the kept cut-off, 180 days, one run on all users, no plain
    # BIPN run. It was chosen by a search of 8 cut-offs (180 ... 1710 days, equal-count bins, 3 samples, the best 3
    # on all users): see docs/silent_drop_and_engaged_span.md.
    'silent_drop': {'percents': [180], 'sign': '>=', 'count': True, 'all_users': True, 'no_plain': True},
    # a title (not PLANNING) the user kept editing for at least N days, from created_at to updated_at (count: N is
    # in days). Only the kept cut-off, 17 days, one run on all users, no plain BIPN run. It was chosen by a search
    # of 8 cut-offs (1 ... 1080 days, equal-count bins, 3 samples, the best 3 on all users): see
    # docs/silent_drop_and_engaged_span.md.
    'engaged_span': {'percents': [17], 'sign': '>=', 'count': True, 'all_users': True, 'no_plain': True},
}
SELECT = 'ndcg@20'    # what main.py chooses the best epoch by (args.select_metric); the cut-offs are compared by it
OTHER = 'recall@20'
SAMPLE_SEED = 2021    # the converter's default seed: sample 1 uses it (so earlier one-sample runs are reused), sample n uses 2021 + n - 1

CODES = os.path.dirname(os.path.abspath(__file__))
MAIN_PY = os.path.join(CODES, 'main.py')
ROOT = os.getcwd()   # the BIPN folder (holds data, check_point and log); the .bat file starts this script from there
DATA = os.path.join(ROOT, 'data')
DATA_PROCESS = os.path.join(DATA, 'AniList', 'data_process.py')
SOURCE_FILES = os.path.join(DATA, 'AniList', 'source_files.json')
CHECK_POINT = os.path.join(ROOT, 'check_point')
PARTS = ('train', 'validation', 'test')
KEYS = [(part, key) for part in ('validation', 'test') for key in (SELECT, OTHER)]


def read_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def csv_files(files_json, given=None):
    """The three CSVs every run must use: the ones given on the command line, else the ones chosen for
    LightGCN, else the ones of the last conversion."""
    if given and all(given.get(part) for part in PARTS):
        missing = [given[part] for part in PARTS if not os.path.isfile(given[part])]
        if missing:
            sys.exit('ERROR: not found: %s' % ', '.join(missing))
        return {part: os.path.abspath(given[part]) for part in PARTS}
    for path in (files_json, SOURCE_FILES):
        listed = read_json(path) if path else None
        if isinstance(listed, dict) and all(os.path.isfile(str(listed.get(part, ''))) for part in PARTS):
            return {part: listed[part] for part in PARTS}
    return None


def metric(result, part, key):
    return float((result.get(part) or {}).get(key, 0.0))


def mean(values):
    return sum(values) / len(values) if values else None


def spread(values):
    """Standard deviation of a few numbers (n - 1 in the divisor); None for fewer than two."""
    if len(values) < 2:
        return None
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5


class Search:
    def __init__(self, args):
        self.args, self.column = args, args.column
        self.derived = COLUMNS[args.column].get('derived', args.column)   # the behavior the converter makes
        self.sign = COLUMNS[args.column].get('sign', '')
        self.unit = '' if COLUMNS[args.column].get('count') else '%'
        self.flag = bool(COLUMNS[args.column].get('flag'))   # a yes / no behavior: one run, no cut-off
        self.no_plain = bool(COLUMNS[args.column].get('no_plain'))   # no plain BIPN run to compare with
        self.files = csv_files(args.files_json, {part: getattr(args, part) for part in PARTS})
        self.repeats = args.repeats    # how many samples step 1 is run on
        # one per finished run: {'step': 'sample' or 'all', 'repeat': sample number (1 on all users),
        #                        'percent': None (plain BIPN) or int, 'result': ...}
        self.rows = []
        self.candidates, self.best = [], None
        self.results_csv = os.path.join(ROOT, '%s_search_results.csv' % self.column)
        self.best_json = os.path.join(ROOT, '%s_search_best.json' % self.column)

    def label(self, percent):
        if percent is not None and self.flag:
            return '+ %s' % self.derived
        return 'like  (plain BIPN)' if percent is None else '+ %s %s%d%s' % (self.derived, self.sign, percent, self.unit)

    def convert(self, folder, percent, sample, seed):
        """Converts the CSVs into folder; the converter skips it if it is already done."""
        command = [sys.executable, DATA_PROCESS, '--behaviors', 'like', '--out', folder]
        if percent is not None:
            command += ['--extra', self.derived]
            if not self.flag:
                command += ['--cutoff', repr(percent / 100.0 if self.unit else percent)]
        if sample < 1.0:
            command += ['--sample', repr(sample), '--seed', str(seed)]
        for part in PARTS:
            if self.files:
                command += ['--' + part, self.files[part]]
        if subprocess.call(command, cwd=ROOT) != 0:
            sys.exit('ERROR: converting the CSVs failed, see the message above.')
        self.files = self.files or csv_files(None)   # the first conversion asks for the CSVs; the later ones reuse them

    def train(self, data_name, folder):
        """Trains BIPN on a converted folder and returns its result, or None if the run did not finish."""
        args = self.args
        with open(os.path.join(folder, 'data_key.txt')) as f:
            key = f.read().strip()
        # plain BIPN on all users keeps the name train_likes_only.bat uses; every other run is named after its data
        model_name = data_name if data_name == 'anilist_likes' else '%s_%s' % (data_name, key[:6])
        result_file = os.path.join(CHECK_POINT, model_name + '_result.json')
        result = read_json(result_file)
        if result and result.get('settings', {}).get('data_key') == key:
            return result
        code = subprocess.call([sys.executable, MAIN_PY, '--data_name', data_name, '--data_dir', folder,
                                '--device', args.device, '--lr', args.lr, '--log_reg', args.log_reg,
                                '--reg_weight', args.reg_weight, '--decay', '0', '--batch_size', args.batch_size,
                                '--model_name', model_name, '--resume', '--save_minutes', args.save_minutes], cwd=ROOT)
        result = read_json(result_file)
        if code != 0 or not result or result.get('settings', {}).get('data_key') != key:
            return None
        return result

    def run_step(self, step, sample, percents, repeat=1):
        """Plain BIPN and every cut-off of percents on the given share of users (on all users, or on
        sample number repeat). Returns the labels that failed."""
        if sample >= 1.0:
            tag, users, seed = '', 'all users', SAMPLE_SEED
        else:
            # every sample gets folders and names of its own; sample 1 keeps the names of the one-sample version
            tag = '_s%g' % (100 * sample) + ('' if repeat == 1 else '_r%d' % repeat)
            users, seed = 'sample %d/%d' % (repeat, self.repeats), SAMPLE_SEED + repeat - 1
        failed = []
        runs = ([] if self.no_plain else [None]) + list(percents)
        for number, percent in enumerate(runs, 1):
            print('\n=== %s, run %d of %d: %s ===' % (users, number, len(runs), self.label(percent)), flush=True)
            name = 'likes' if percent is None else '%s_%d' % (self.derived, percent)
            folder = os.path.join(DATA, 'AniList_%s%s' % (name, tag))
            self.convert(folder, percent, sample, seed)
            result = self.train('anilist_%s%s' % (name, tag), folder)
            if result is None:
                failed.append('%s, %s' % (self.label(percent), users))
                print('This run did not finish (see the error above). It is tried again the next time this is started.', flush=True)
                continue
            self.rows.append({'step': step, 'repeat': repeat, 'percent': percent, 'result': result})
            self.show()
        return failed

    def of_step(self, step, with_plain=True, repeat=None):
        return [r for r in self.rows if r['step'] == step and (with_plain or r['percent'] is not None)
                and (repeat is None or r['repeat'] == repeat)]

    def sample_means(self):
        """Step 1 over all samples: one entry per run kind (plain BIPN first, then the cut-offs) with the mean
        of every measure, and for a cut-off the mean and spread of its gain over plain BIPN on the same sample."""
        plains = {r['repeat']: r['result'] for r in self.of_step('sample') if r['percent'] is None}
        kinds = []
        for r in self.of_step('sample'):
            if r['percent'] not in kinds:
                kinds.append(r['percent'])
        kinds.sort(key=lambda p: (p is not None, p))
        out = []
        for percent in kinds:
            rows = [r for r in self.of_step('sample') if r['percent'] == percent]
            paired = [r for r in rows if r['repeat'] in plains] if percent is not None else []
            gains = [metric(r['result'], 'validation', SELECT) - metric(plains[r['repeat']], 'validation', SELECT) for r in paired]
            others = [metric(r['result'], 'validation', OTHER) - metric(plains[r['repeat']], 'validation', OTHER) for r in paired]
            selects = [metric(r['result'], 'validation', SELECT) for r in rows]
            out.append({'percent': percent, 'samples': len(rows),
                        'values': [mean([metric(r['result'], part, key) for r in rows]) for part, key in KEYS],
                        'gain': mean(gains), 'gain_sd': spread(gains), 'gains': gains, 'gain_other': mean(others),
                        'select_sd': spread(selects), 'per_sample': selects})
        return out

    def ranked(self, step):
        """The cut-offs of a step, best first. Step 1: by mean gain in validation SELECT over plain BIPN of the
        same sample (equal values by the other measure); without plain BIPN (no_plain) by the mean validation
        SELECT itself, which gives the same order. Step 2: by validation SELECT, then the other measure."""
        if step == 'sample':
            cutoffs = [m for m in self.sample_means() if m['percent'] is not None]
            if self.no_plain:
                return sorted(cutoffs, key=lambda m: (-m['values'][0], -m['values'][1]))
            return sorted(cutoffs, key=lambda m: (-(m['gain'] if m['gain'] is not None else -1.0),
                                                  -(m['gain_other'] if m['gain_other'] is not None else -1.0)))
        return sorted(self.of_step(step, with_plain=False),
                      key=lambda r: (-metric(r['result'], 'validation', SELECT), -metric(r['result'], 'validation', OTHER)))

    def show(self):
        """Prints both steps and writes them to <column>_search_results.csv.

        Rows of the file by step: 'sample' = one run on one sample (column sample = its number),
        'sample_mean' = the mean over the samples (step 1 is decided on these), 'all' = a run on all users."""
        head = ('%4s %-26s %6s | %-19s | %-19s | %s' % ('rank', 'behaviors', 'epoch', 'validation', 'test', 'validation ' + SELECT),
                '%4s %-26s %6s | %9s %9s | %9s %9s | %s' % ('', '', '', SELECT, OTHER, SELECT, OTHER, 'against plain BIPN'))
        line = '%4s %-26s %6s | %9.4f %9.4f | %9.4f %9.4f | %s'
        with open(self.results_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'sample', 'rank', 'behaviors', 'cutoff_percent', 'best_epoch'] + ['%s_%s' % k for k in KEYS]
                            + ['validation_%s_minus_plain' % SELECT, 'validation_%s_minus_plain_sd' % SELECT, 'candidate', 'best',
                               'validation_%s_sd' % SELECT])
            # step 1, one sample at a time
            for repeat in range(1, self.repeats + 1):
                rows = self.of_step('sample', repeat=repeat)
                if not rows:
                    continue
                plain = next((r for r in rows if r['percent'] is None), None)
                base = metric(plain['result'], 'validation', SELECT) if plain else None
                print('\nstep 1, sample %d of %d (seed %d)' % (repeat, self.repeats, SAMPLE_SEED + repeat - 1))
                print(head[0] + '\n' + head[1])
                for row in rows:
                    percent, result = row['percent'], row['result']
                    v = [metric(result, part, key) for part, key in KEYS]
                    gain = '' if base is None or percent is None else '%+.4f' % (v[0] - base)
                    print(line % ('', self.label(percent), result.get('best_epoch', '?'), v[0], v[1], v[2], v[3],
                                  '(baseline)' if percent is None else gain))
                    writer.writerow(['sample', repeat, '', self.label(percent), '' if percent is None else percent,
                                     result.get('best_epoch', '')] + ['%.4f' % x for x in v] + [gain, '', '', '', ''])
            # step 1, the mean over the samples
            means = self.sample_means()
            if means:
                rank = {m['percent']: n for n, m in enumerate(self.ranked('sample'), 1)}
                if self.no_plain:
                    print('\nstep 1, mean over the samples (the candidates are chosen by the mean validation %s; '
                          'sd = its spread over the samples)' % SELECT)
                else:
                    print('\nstep 1, mean over the samples (the candidates are chosen by the mean gain; sd = its spread over the samples)')
                print(head[0] + '\n' + head[1])
                for m in means:
                    percent, v = m['percent'], m['values']
                    gain = '' if m['gain'] is None else '%+.4f' % m['gain']
                    sd = '' if m['gain_sd'] is None else '%.4f' % m['gain_sd']
                    select_sd = '' if m['select_sd'] is None else '%.4f' % m['select_sd']
                    candidate = percent is not None and percent in self.candidates
                    if percent is None:
                        note = '(baseline)'
                    elif self.no_plain:
                        note = (('sd %s' % select_sd if select_sd else '') + ' on %d sample(s)' % m['samples']
                                + ('  <- candidate' if candidate else ''))
                    else:
                        note = (gain + (' sd %s' % sd if sd else '') + ' on %d sample(s)' % len(m['gains'])
                                + ('  <- candidate' if candidate else ''))
                    print(line % (rank.get(percent, ''), self.label(percent), '', v[0], v[1], v[2], v[3], note))
                    writer.writerow(['sample_mean', m['samples'], rank.get(percent, ''), self.label(percent),
                                     '' if percent is None else percent, ''] + ['%.4f' % x for x in v]
                                    + [gain, sd, 'yes' if candidate else '', '', select_sd])
            # step 2, all users
            rows = self.of_step('all')
            if rows:
                plain = next((r for r in rows if r['percent'] is None), None)
                base = metric(plain['result'], 'validation', SELECT) if plain else None
                rank = {id(r): n for n, r in enumerate(self.ranked('all'), 1)}
                print('\nstep 2: all users')
                print(head[0] + '\n' + head[1])
                for row in rows:
                    percent, result = row['percent'], row['result']
                    v = [metric(result, part, key) for part, key in KEYS]
                    gain = '' if base is None or percent is None else '%+.4f' % (v[0] - base)
                    best = percent is not None and percent == self.best
                    note = '(baseline)' if percent is None else gain + ('  <- best' if best else '')
                    print(line % (rank.get(id(row), ''), self.label(percent), result.get('best_epoch', '?'), v[0], v[1], v[2], v[3], note))
                    writer.writerow(['all', '', rank.get(id(row), ''), self.label(percent), '' if percent is None else percent,
                                     result.get('best_epoch', '')] + ['%.4f' % x for x in v]
                                    + [gain, '', '', 'yes' if best else '', ''])
        print('%d runs finished. Table: %s' % (len(self.rows), self.results_csv), flush=True)

    def summary(self, step):
        """What is kept in <column>_search_best.json for one step."""
        if step == 'sample':
            return {'samples': [{'seed': SAMPLE_SEED + n - 1,
                                 'plain_bipn': next((r['result'] for r in self.of_step('sample', repeat=n) if r['percent'] is None), None),
                                 'cutoffs': {str(r['percent']): {k: r['result'].get(k) for k in ('best_epoch', 'validation', 'test')}
                                             for r in self.of_step('sample', with_plain=False, repeat=n)}}
                                for n in range(1, self.repeats + 1)],
                    'mean': {('plain_bipn' if m['percent'] is None else str(m['percent'])):
                             {'validation': dict(zip((SELECT, OTHER), m['values'][:2])), 'test': dict(zip((SELECT, OTHER), m['values'][2:])),
                              'validation_%s_minus_plain' % SELECT: m['gain'], 'sd': m['gain_sd'], 'per_sample': m['gains'],
                              'validation_%s_sd' % SELECT: m['select_sd'], 'validation_%s_per_sample' % SELECT: m['per_sample']}
                             for m in self.sample_means()}}
        plain = next((r for r in self.of_step(step) if r['percent'] is None), None)
        return {'plain_bipn': plain['result'] if plain else None,
                'cutoffs': {str(r['percent']): {k: r['result'].get(k) for k in ('best_epoch', 'validation', 'test')}
                            for r in self.of_step(step, with_plain=False)}}


def main():
    parser = argparse.ArgumentParser(description='Search the cut-off of a derived behavior: sample first, then the best ones on all users.')
    parser.add_argument('--column', default='recently_read', choices=sorted(COLUMNS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--lr', default='0.001')
    parser.add_argument('--log_reg', default='0.3')
    parser.add_argument('--reg_weight', default='0.001')
    parser.add_argument('--batch_size', default='512')
    parser.add_argument('--save_minutes', default='30')
    parser.add_argument('--sample', type=float, default=0.1, help='share of users of step 1, e.g. 0.1; 1 = no step 1, every cut-off on all users')
    parser.add_argument('--top', type=int, default=3, help='how many cut-offs go on to step 2')
    parser.add_argument('--repeats', type=int, default=3, help='on how many different samples step 1 is run; the candidates are chosen by the mean')
    parser.add_argument('--files_json', help='json file listing the three CSVs (LightGCN/cache/last_files.json)')
    for part in PARTS:
        parser.add_argument('--' + part, help='%s CSV (all three or none; they come before --files_json)' % part)
    args = parser.parse_args()
    if not 0 < args.sample <= 1:
        sys.exit('ERROR: --sample must be above 0 and at most 1')
    if args.repeats < 1:
        sys.exit('ERROR: --repeats must be at least 1')
    if not os.path.exists(DATA_PROCESS):
        sys.exit('ERROR: %s is missing. Start this with search_recently_read.bat.' % DATA_PROCESS)
    os.makedirs(CHECK_POINT, exist_ok=True)

    search = Search(args)
    percents = COLUMNS[args.column]['percents']
    two_steps = args.sample < 1.0 and not COLUMNS[args.column].get('all_users')
    with_plain = '' if search.no_plain else 'plain BIPN and '
    chosen_by = ('mean validation %s over the samples' % SELECT if search.no_plain
                 else 'mean gain in validation %s over plain BIPN on the same sample' % SELECT)
    if search.no_plain:
        print('No plain BIPN run for %s: the cut-offs are compared with each other only.' % args.column)
    if two_steps:
        print('%s cut-off search, device %s' % (args.column, args.device))
        print('step 1: %s%d cut-offs on %g%% of the users, on %d different samples'
              % (with_plain, len(percents), 100 * args.sample, args.repeats))
        print('        -> the best %d by %s are the candidates' % (args.top, chosen_by))
        print('step 2: %sthe candidates on all users -> the best one is kept' % with_plain, flush=True)
        failed = []
        for repeat in range(1, args.repeats + 1):
            failed += search.run_step('sample', args.sample, percents, repeat)
        search.candidates = sorted(m['percent'] for m in search.ranked('sample')[:args.top])
        if not search.candidates:
            sys.exit('\nNo run with %s finished in step 1. Fix the error shown above and start this again.' % args.column)
        search.show()
        print('\nCandidates for step 2 (the best %d of step 1 by %s, %d samples): %s'
              % (len(search.candidates), chosen_by, args.repeats,
                 ', '.join('%d%s' % (p, search.unit) for p in search.candidates)), flush=True)
    else:
        print('%s cut-off search: %s%d cut-offs on all users, device %s'
              % (args.column, with_plain, len(percents), args.device), flush=True)
        failed = []
        search.candidates = list(percents)
    failed += search.run_step('all', 1.0, search.candidates)

    ranked = search.ranked('all')
    plain = next((r for r in search.of_step('all') if r['percent'] is None), None)
    if ranked:
        search.best = ranked[0]['percent']
    search.show()
    print('\n============================================================')
    if not ranked:
        print(' No run with %s finished on all users yet.' % args.column)
    else:
        best = ranked[0]['result']
        value = metric(best, 'validation', SELECT)
        if search.flag:
            print(' %s + like on all users (a yes / no behavior, so there is no cut-off)' % args.column)
        else:
            print(' Kept cut-off for %s: %s%d%s  (best on all users of the cut-offs %s)'
                  % (args.column, search.sign, search.best, search.unit,
                     ', '.join('%s%d%s' % (search.sign, p, search.unit) for p in search.candidates)))
        if plain:
            base = metric(plain['result'], 'validation', SELECT)
            print(' validation %s %.4f against %.4f for plain BIPN (%+.4f)' % (SELECT, value, base, value - base))
            if value <= base:
                print(' %s did not improve on plain BIPN at any candidate.' % args.column)
        elif search.no_plain:
            print(' validation %s %.4f (no plain BIPN run: compare with the likes-only result yourself)' % (SELECT, value))
        print(' test %s %.4f, %s %.4f' % (SELECT, metric(best, 'test', SELECT), OTHER, metric(best, 'test', OTHER)))
        if not failed:
            with open(search.best_json, 'w', encoding='utf-8') as f:
                json.dump({'column': args.column, 'kept_cutoff_percent': search.best, 'chosen_by': 'validation ' + SELECT,
                           'candidates_percent': search.candidates, 'tried_percent': percents,
                           'sample_share': args.sample if two_steps else None,
                           'samples': args.repeats if two_steps else None,
                           'candidates_chosen_by': chosen_by if two_steps else None,
                           'improves_on_plain_bipn': (None if search.no_plain else
                                                      bool(plain) and value > metric(plain['result'], 'validation', SELECT)),
                           'all_users': search.summary('all'), 'sample': search.summary('sample') if two_steps else None,
                           'files': search.files}, f, indent=1)
            print(' Remembered in %s' % search.best_json)
    print('============================================================')
    if failed:
        print('\n%d run(s) did not finish: %s' % (len(failed), '; '.join(failed)))
        sys.exit(1)


if __name__ == '__main__':
    main()
