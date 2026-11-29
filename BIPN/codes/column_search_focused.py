#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Optional reduced author/genre search; the original launchers keep their full lists.

By default runs liked_author and then liked_genre. Supports --column to run just one.
Other options, such as --lr and --batch_size, are forwarded to column_search.py.
See docs/BIPN_CUTOFF_SEARCH_RATIONALE.md for the selection evidence and limitations.
"""
import argparse
import copy
import os
from pathlib import Path
import sys

BIPN_ROOT = Path(__file__).resolve().parents[1]
FOCUSED_CUTOFFS = {'liked_author': [0, 40, 90], 'liked_genre': [30, 50, 70]}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Reduced BIPN cutoff search: author 0/40/90, then genre 30/50/70.',
        epilog='Additional column_search.py options (e.g. --lr, --batch_size) are forwarded.')
    parser.add_argument('--column', choices=('both', 'liked_author', 'liked_genre'), default='both')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--files_json', default=str(BIPN_ROOT.parent / 'LightGCN/cache/last_files.json'),
                        help='JSON listing the train, validation and test CSV paths')
    args, forwarded = parser.parse_known_args(argv)
    files_json = str(Path(args.files_json).expanduser().resolve())
    columns = list(FOCUSED_CUTOFFS) if args.column == 'both' else [args.column]
    previous_cwd, previous_argv = Path.cwd(), sys.argv
    try:
        # The shared engine expects the BIPN folder as its working directory at import time.
        os.chdir(BIPN_ROOT)
        import column_search as engine

        original_columns, original_search = engine.COLUMNS, engine.Search

        class FocusedSearch(original_search):
            def __init__(self, search_args):
                super().__init__(search_args)
                # Keep full-search summaries separate; identical model/data caches are reusable.
                self.results_csv = os.path.join(engine.ROOT, '%s_focused_search_results.csv' % self.column)
                self.best_json = os.path.join(engine.ROOT, '%s_focused_search_best.json' % self.column)

        try:
            engine.COLUMNS = copy.deepcopy(original_columns)
            for column, percents in FOCUSED_CUTOFFS.items():
                engine.COLUMNS[column].update(percents=list(percents), all_users=True)
            engine.Search = FocusedSearch
            for column in columns:
                print('\nFocused search: %s, cutoffs %s' % (column, FOCUSED_CUTOFFS[column]), flush=True)
                sys.argv = [str(Path(engine.__file__)), '--column', column, '--device', args.device,
                            '--files_json', files_json] + forwarded
                engine.main()  # A failure raises SystemExit, so the next column is not started.
        finally:
            engine.COLUMNS, engine.Search = original_columns, original_search
    finally:
        sys.argv = previous_argv
        os.chdir(previous_cwd)
    return 0


if __name__ == '__main__':
    sys.exit(main())
