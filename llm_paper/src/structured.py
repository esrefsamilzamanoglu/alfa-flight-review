"""Project a complete independent trial to the structured, de-identified scoring schema."""
from collections import defaultdict
import json
from pathlib import Path
import sys


def rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def project(records, errors, models):
    versions = defaultdict(dict)
    keys = {(e['model'], e['position']) for e in errors}
    out = []
    for record in records:
        m = record['model']
        if record['model_returned'] != models[m]:
            raise ValueError('Provider returned a different model')
        groups = versions[m]
        version = groups.setdefault(record['version'], len(groups) + 1)
        raw = json.loads(record['visible'])
        answer = {k: raw[k] for k in ('label', 'defer', 'confidence', 'channel', 't', 'value', 'check') if k in raw}
        answer['has_note'] = isinstance(raw.get('note'), str)
        # Restrict textual fields to the public schema and the single observed "RC/R" response.
        if answer.get('label') not in ('N', 'E', 'S') or answer.get('check') not in ('RPM', 'SURFACE', 'AIRSPEED', 'OTHER', None):
            raise ValueError('Review an unexpected class or check locally before scoring')
        if answer.get('channel') not in ('RC', 'R', 'PC', 'P', 'G', 'V', 'RC/R'):
            raise ValueError('Review an unexpected channel locally before scoring')
        if type(answer.get('defer')) is not bool or any(type(answer.get(k)) not in (int, float) for k in ['t', 'value', 'confidence']):
            raise ValueError('Review an unexpected answer type locally before scoring')
        row = {k: record[k] for k in ('model', 'position', 'case', 'condition', 'prompt_hash',
                                      'latency_ms', 'input_tokens', 'output_tokens')}
        row.update(version=version, prior_error=(m, record['position']) in keys, answer=answer)
        out.append(row)
    if len(out) != 1722 or len({(r['model'], r['position']) for r in out}) != 1722:
        raise ValueError('Expected one complete run of 1,722 independent requests')
    return ''.join(json.dumps(r, allow_nan=False, separators=(',', ':')) + '\n'
                   for r in sorted(out, key=lambda item: (item['model'], item['position'])))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    manifest = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    errors = folder/'errors.jsonl'
    data = project(rows(folder/'responses.jsonl'), rows(errors) if errors.exists() else [], manifest['models'])
    (folder/'decisions.jsonl').write_text(data, encoding='utf-8', newline='\n')
