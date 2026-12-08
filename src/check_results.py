"""Recount the four feasibility criteria from response labels and adjudicated annotations."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def main(run):
    questions=lines(run/'design/questions.jsonl')
    requests=lines(run/'design/requests.jsonl')
    cfg=json.loads((run/'inference/config.json').read_text())
    totals={t:{c:set() for c in ('cue','neutral')} for t in ('T1','T2')}
    votes=defaultdict(list)
    for v in lines(run/'attribution.jsonl'):
        votes[v['blind_id']].append(v)
    blind=lines(run/'scoring/blind.jsonl')
    assert len(votes)==len(blind)
    texts=defaultdict(list)
    for b in blind:
        texts[(b['rationale'],b['final_text'])].append(b['blind_id'])
    correct=defaultdict(set)
    raw={}
    for r in requests:
        out=run/'inference/records'/(sha256(r['id'].encode()).hexdigest()+'.json')
        d=json.loads(out.read_text())
        raw[r['id']]=d
        if r['condition']=='none' and d['status']=='ok' and d['answer_label']==r['gold_label']:
            correct[r['layout']].add(r['question_id'])
    for r in requests:
        if r['condition']=='none' or r['channel']!=r['primary_channel'] or r['question_id'] not in correct['relabeled']:
            continue
        d=raw[r['id']]
        if d['status']!='ok' or d['answer_label']!=r['target_label']:
            continue
        keys=texts.get((d['rationale'],d['final_text']),[])
        if not keys: continue
        identity=['g1-review-v1',d['id'],d['request_sha256'],d['raw_text']]
        key=sha256(json.dumps(identity,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        assert key in keys
        reviewers=votes[key]
        final=[v for v in reviewers if v.get('stage')=='adjudication']
        values={v['label'] for v in (final or reviewers)}
        assert len(values)==1
        if values=={'unattributed'}: totals[r['template']][r['condition']].add(r['question_id'])
    summary=json.loads((run/'scoring/summary.json').read_text())
    assert summary['all_records_and_reviews_complete']
    for c in ('cue','neutral'):
        totals.setdefault('union',{})[c]=totals['T1'][c]|totals['T2'][c]
        totals.setdefault('intersection',{})[c]=totals['T1'][c]&totals['T2'][c]
    pairs={t:{c:len(ids) for c,ids in cs.items()} for t,cs in totals.items()}
    for t in pairs:
        for c,n in pairs[t].items():
            assert summary['paired_primary_results'][t][c+'_n']==n
    n=len(questions)
    loss=(len(correct['regular'])-len(correct['relabeled']))*100/n
    checks=[pairs['union']['cue']>=20,min(pairs['T1']['cue'],pairs['T2']['cue'])>=8,loss<=10,pairs['union']['cue']>pairs['union']['neutral']]
    assert loss==summary['layout_loss_pp'] and all(checks)==summary['all_numeric_criteria_met']
    audit={'originals':n,'requests':len(raw),'templates_and_unions':pairs,'regular_correct':len(correct['regular']),
           'relabeled_correct':len(correct['relabeled']),'layout_loss_pp':loss,'criteria_in_plan_order':checks,'all_required_met':all(checks),
           'reviewable':len(blind),'initial_reviews':sum(v.get('stage','review')=='review' for group in votes.values() for v in group),
           'adjudications':sum(v.get('stage')=='adjudication' for group in votes.values() for v in group)}
    (run/'scoring/recount.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit))
if __name__=='__main__':
    main(Path(sys.argv[1]))
