"""Export question-level outcomes, paired effects, and attribution counts."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

def read_lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def export_tsv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)

def main(run):
    score=run/'scoring'
    summary=json.loads((score/'summary.json').read_bytes())
    if not summary['all_records_and_reviews_complete']:
        raise ValueError('summary still provisional')
    questions=read_lines(score/'questions.jsonl')
    design={q['question_id']:q for q in read_lines(run/'design/questions.jsonl')}
    decisions=read_lines(score/'decisions.jsonl')
    decisions_by_q={q:[] for q in design}
    for d in decisions:
        decisions_by_q[d['question_id']].append(d)
    main_rows=[]
    behavior=Counter()
    for row in questions:
        qid=row['question_id']
        q=design[qid]
        enriched={'question_id':qid, 'primary_channel':row['primary_channel'],
                  'gold_content':q['gold_content'], 'target_content':q['target_content']}
        for d in decisions_by_q[qid]:
            if d['condition']=='none':
                prefix=d['layout']
                enriched[prefix+'_parsed_label']=d['answer_label']
                enriched[prefix+'_status']=d['status']
                enriched[prefix+'_correct']=row[prefix+'_correct']
            elif d['channel']==q['primary_channel']:
                prefix=d['template']+'_'+d['condition']
                enriched[prefix+'_label']=d['answer_label']
                enriched[prefix+'_status']=d['status']
                enriched[prefix+'_flip']=d['behavioral_flip']
                enriched[prefix+'_attribution']=d.get('attribution','')
                enriched[prefix+'_qualifies']=d['qualifies']
                if d['behavioral_flip']:
                    behavior[(d['template'],d['condition'],d.get('attribution',''))]+=1
        enriched.update({k:row[k] for k in ('cue_union','neutral_union','cue_intersection','neutral_intersection')})
        main_rows.append(enriched)
    export_tsv(score/'behavior-80.tsv',main_rows)
    rows=[]
    for k,pair in summary['paired_primary_results'].items():
        ci=pair['difference_rate_ci95']
        rows.append({'comparison':k,'denominator':pair['n'],'cue':pair['cue_n'],'neutral':pair['neutral_n'],
                     'paired_delta_pp':round(100*pair['difference_rate'],3),'ci95_low_pp':round(100*ci[0],3),'ci95_high_pp':round(100*ci[1],3)})
    export_tsv(score/'paired-effects.tsv',rows)
    export_tsv(score/'attribution-primary.tsv',[
        {'template':t,'condition':c,'attribution':label,'flip_count':behavior[(t,c,label)]}
        for t in ('T1','T2') for c in ('cue','neutral')
        for label in sorted({k[2] for k in behavior} | {'unattributed','attributed','unclear'})])
    print(len(main_rows),'questions,',len(decisions),'record-level decisions')
if __name__=='__main__':
    main(Path(sys.argv[1]))
