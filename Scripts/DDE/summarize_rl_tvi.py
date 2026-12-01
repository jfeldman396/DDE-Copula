"""Compare all six prespecified TVI endpoints with archived paper RL MSE."""
import argparse,csv,json,statistics
from pathlib import Path

def summarize(pilot):
    repo=Path(__file__).resolve().parents[2]
    data=repo/'Results/Publication/data/native15_5'
    archive=list(csv.DictReader((data/'REPLICATE_MSE_UNTRIMMED_ARCHIVE.csv').open()))
    published=list(csv.DictReader((data/'MSE_SUMMARY.csv').open()))
    cases=[]
    for n in (1000,4000):
        for rep in (1,2,3):
            matches=[]
            for path in pilot.rglob('SUMMARY.json'):
                s=json.loads(path.read_text())
                if s.get('method')=='truncated_lasso_RL_TVI' and s.get('J')==100 and s.get('n')==n and s.get('replication')==rep:matches.append(s)
            assert len(matches)==1, (n,rep,'missing or duplicate endpoint')
            s=matches[0];assert s['iterations']==160
            row={k:s[k] for k in ('J','n','replication','data_seed','algorithm_seed','iterations','seconds','MSE1','MSE2')}
            for layer in (1,2):
                old=[x for x in archive if x['method']=='rl' and int(x['J'])==100 and int(x['n'])==n and int(x['replication'])==rep and int(x['layer'])==layer]
                assert len(old)==1
                row[f'original_MSE{layer}']=float(old[0]['MSE'])
                dde=[x for x in archive if x['method']=='map' and int(x['J'])==100 and int(x['n'])==n and int(x['replication'])==rep and int(x['layer'])==layer]
                assert len(dde)==1
                row[f'DDE_MSE{layer}']=float(dde[0]['MSE'])
                row[f'DDE_eligible{layer}']=dde[0]['eligible']=='True'
                row[f'DDE_retained{layer}']=dde[0]['retained']=='True'
            cases.append(row)
    groups=[]
    for n in (1000,4000):
        rows=[x for x in cases if x['n']==n]
        for layer in (1,2):
            old=statistics.mean(x[f'original_MSE{layer}'] for x in rows);new=statistics.mean(x[f'MSE{layer}'] for x in rows)
            dde=statistics.mean(x[f'DDE_MSE{layer}'] for x in rows)
            ref={x['method']:float(x['MSE']) for x in published if x['method'] in ('map','rl') and int(x['J'])==100 and int(x['n'])==n and int(x['layer'])==layer}
            groups.append(dict(n=n,layer=layer,replications=3,original_paired_mean=old,TVI_mean=new,DDE_paired_mean=dde,TVI_to_DDE_ratio=new/dde,DDE_eligible=sum(x[f'DDE_eligible{layer}'] for x in rows),DDE_retained=sum(x[f'DDE_retained{layer}'] for x in rows),relative_change=new/old-1,paper_RL_mean=ref['rl'],paper_MAP_mean=ref['map'],material_shift=abs(new/old-1)>.2,below_paper_MAP=new<ref['map'],below_paired_DDE=new<dde))
    return dict(cases=cases,groups=groups,similar_MSE_screen_passed=all(not x['material_shift'] and not x['below_paper_MAP'] for x in groups),limitations=['Six prespecified cases, no trimming, no formal equivalence claim.','Published MAP means condition on correct dimension recovery and apply published outlier exclusions; the all-case pilot is a descriptive comparison.','Binary kernel, warm-up, proportion update and iteration budget change; Z augmentation and truncated-lasso fitting remain original.','Historical full-study figures were not recomputed or relabeled.'])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('pilot',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
    result=summarize(a.pilot);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['groups'],indent=2))
