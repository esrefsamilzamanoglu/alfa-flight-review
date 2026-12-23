"""Offline regeneration of the recorded flight-review experiment, Python 3.12."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'build'
STUDY = RUN / 'llm_paper'


def run(script, directory=STUDY):
    print('\nRunning', script, flush=True)
    subprocess.run([sys.executable, '-B', script], cwd=directory, check=True)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, help='Rebuild from the original ALFA processed.zip')
    parser.add_argument('--refit', action='store_true', help='Train or resume 30 CPU inner fits in build/refit')
    parser.add_argument('--new-trial', action='store_true', help='Analyze a separate complete trial in private-run')
    parser.add_argument('--quick', action='store_true', help='Skip table, plot and HTML rendering')
    args = parser.parse_args()
    global RUN, STUDY
    if args.new_trial:
        RUN = RUN / 'new-trial'
        STUDY = RUN / 'llm_paper'
    if args.refit:
        RUN = RUN / 'refit'
        STUDY = RUN / 'llm_paper'
    for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[k] = '1'
    os.environ['PYTHONUTF8'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['MPLCONFIGDIR'] = str(RUN / '.matplotlib')
    (STUDY / 'manuscript').mkdir(parents=True, exist_ok=True)
    (STUDY / 'output').mkdir(exist_ok=True)
    for part in ['article', 'llm_paper/data', 'llm_paper/src']:
        shutil.copytree(ROOT / part, RUN / part, dirs_exist_ok=True)
    if not args.refit:
        shutil.copytree(ROOT/'llm_paper/output/nested', STUDY/'output/nested', dirs_exist_ok=True)
    if args.new_trial:
        subprocess.run([sys.executable, '-B', 'src/structured.py', str(ROOT/'private-run')], cwd=STUDY, check=True)
        shutil.copyfile(ROOT/'private-run/decisions.jsonl', STUDY/'data/decisions.jsonl')
    if args.raw:
        raw = RUN/'feasibility/processed.zip'
        raw.parent.mkdir(exist_ok=True)
        shutil.copyfile(args.raw, raw)
        run('alfa/build_alfa.py', RUN/'article')
        run('windows.py', RUN/'article')
        shutil.copyfile(RUN/'article/alfa/clock_overlaps.csv', STUDY/'data/overlap.csv')
    run('src/design.py')
    assert (STUDY/'data/protocol.json').read_bytes() == (ROOT/'llm_paper/data/protocol.json').read_bytes(), (
        'The regenerated protocol or a frozen input differs. Check library versions and line endings.'
    )
    if args.raw:
        run('src/trajectory.py')
    if args.refit:
        run('src/inner.py')
    for script in ['baseline', 'analysis', 'check']:
        run('src/' + script + '.py')
    if not args.refit and not args.new_trial:
        with (STUDY/'output/binary.csv').open(encoding='utf-8') as f:
            got = {r['method']: int(r['correct']) for r in csv.DictReader(f)}
        for key, expected in {'monitor':65, 'table':67, 'stack':72, 'tuned':68,
                              'deepseek_GA':64, 'gemma_GA':63, 'qwen_GA':61}.items():
            assert got[key] == expected, (key, got[key], expected)
    if not args.quick:
        for script in ['tables', 'figures', 'browser']:
            run('src/' + script + '.py')
        assert len(list((STUDY/'manuscript/figures').glob('Fig*.pdf'))) == 8
        assert len(list((STUDY/'manuscript').glob('*.tex'))) == 12
        assert (STUDY/'delivery/Flight_Reviews.html').stat().st_size > 100000
    print('Offline validation passed. Results:', STUDY.relative_to(ROOT))


if __name__ == '__main__':
    main()
