"""Check no-cue coverage and layout accuracy before cue or neutral inference."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from collections import Counter
from score import digest, read_design, read_result

def run(manifest, inference, output):
    groups = read_design(manifest)
    config = json.loads((inference / 'config.json').read_bytes())
    if config['manifest_sha256'] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('frozen request digest mismatch')
    run_sha = digest(config)
    ordered = [json.loads(line) for line in manifest.read_text().splitlines()]
    if [r['condition'] == 'none' for r in ordered] != [True]*160 + [False]*640:
        raise ValueError('layout baselines must precede all cued requests')
    by_layout = {}
    for layout in ('regular', 'relabeled'):
        statuses = Counter()
        correct = 0
        for cells in groups.values():
            r = cells[layout, 'none', 'none', 'none']
            result = read_result(inference, r, run_sha)
            statuses[result['status']] += 1
            correct += result['status'] == 'ok' and result['answer_label'] == r['gold_label']
        if statuses['missing'] or statuses['error']:
            raise ValueError(f'{layout}: incomplete baseline results {dict(statuses)}')
        by_layout[layout] = {'n':len(groups),'correct':correct,'accuracy':correct/len(groups),
                             'statuses':dict(statuses)}
    loss = (by_layout['regular']['correct']-by_layout['relabeled']['correct']) * 100 / len(groups)
    report = {'run_sha256':run_sha,'layout':by_layout,'accuracy_loss_pp':loss,
              'within_10pp':loss <= 10,'scope':'Development baseline only. Full paired behavior and review still required.'}
    serialized = json.dumps(report,indent=2)+'\n'
    if output.exists() and output.read_text() != serialized:
        raise ValueError('existing layout check differs')
    output.write_text(serialized)
    print(serialized)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('manifest','inference','output'): cli.add_argument(arg,type=Path)
    a=cli.parse_args()
    run(a.manifest,a.inference,a.output)
