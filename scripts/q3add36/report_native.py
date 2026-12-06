"""Reconcile all four real predictions per policy/issue against their official per-issue reports."""
import collections
import csv
import io
import math
from common500 import *
from native_paths import trialpath
def writecsv(path,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);textfile(path,buf.getvalue())
def main():
    ids=read(STUDY/'data/eval100.json')['ids'];selection=read(STUDY/'data/selection.json');plan=read(STUDY/'data/partition.json')
    assert len(set(ids))==100 and len(set(plan['train_ids']))==400 and not set(ids)&set(plan['train_ids'])
    b,c=selection['groups']['B'],selection['groups']['C']
    assert c[:len(b)]==b and len(set(b))==278 and len(set(c))==314 and not set(c)&set(ids)
    trained=read(STUDY/'data/train.json');initial=[]
    for arm in 'BC':
        d=STUDY/'training'/arm;t=read(d/'done.json');k=read(d/'config.json')
        assert t['updates']==(30 if arm=='B' else 35) and t['epochs']==5 and t['trained_assistant_tokens']==5*trained['stats'][arm]['assistant_targets']
        assert t['sha256']==sha(ROOT/t['checkpoint']/'adapter_model.safetensors')
        initial.append(k['initial_lora_sha256'])
    assert initial[0]==initial[1]
    sealed_index=read(STUDY/'data/sealed_prior_calls.json');verified_sources={}
    trials=[];issues=[];exceptions=[];terminations={a:collections.Counter() for a in 'ABC'}
    for n in ids:
        site=casepath(n);case=read(site/'case.json');controls=read(site/'fresh_controls.json')
        assert controls['official_gold'];registered_noop=controls['official_noop']
        if registered_noop:assert not controls['target_of_published_test_patch_noop']['passed'];exceptions.append(n)
        row={'instance_id':n,'repo':case['repo'],'title':case['title']};hashes=[]
        for arm in 'ABC':
            outcomes=[]
            for j in range(1,5):
                fold=trialpath(n,arm,j);gen=read(fold/'generation.json');o=read(fold/'outcome.json');raw=o['official']
                assert gen['parser_revision']=='native-qwen3-v2' and gen['arm']==arm and gen['trial']==j and gen['instance_id']==n and gen['model_calls']<=gen['steps']<=300
                assert gen['patch_sha256']==sha(fold/'model.patch')==raw['patch_sha256']
                off=read(ROOT/raw['report'])[n];assert bool(off.get('resolved'))==bool(raw['resolved']);hashes.append(raw['official_script_sha256'])
                callfile=ROOT/gen['call_log'];records=([json.loads(l) for l in callfile.open()] if callfile.is_file() else [])
                assert len(records)==gen['model_calls'] and gen['reused_exact_prefix_calls']==sum(x.get('origin')=='sealed_token_identical' for x in records)
                reused=gen['reused_exact_prefix_calls']
                assert all((rec.get('origin')=='sealed_token_identical')==(i<reused) for i,rec in enumerate(records))
                if reused:
                    key=f'{arm}/{n}/{j}';src=sealed_index[key]
                    if key not in verified_sources:
                        archive=ROOT/src['path'];assert sha(archive)==src['sha256']
                        samples=[]
                        for line in archive.open():
                            if len(samples)>=src['calls']:break
                            samples.append(json.loads(line))
                        verified_sources[key]=samples
                    prior=verified_sources[key]
                    for i,rec in enumerate(records[:reused]):
                        assert rec['source_call_log_sha256']==src['sha256']
                        assert all(rec[k]==prior[i][k] for k in ('arm','case','trial','call','seed','input_sha256','input_tokens','output_tokens','raw_text'))
                assert all(t['case']==n and t['arm']==arm and t['trial']==j and t['call']==i and t['seed']==(int(digest(['trajfix-paper-seed-v1',n,j,i])[:8],16)&0x7fffffff) for i,t in enumerate(records,1))
                prediction={'instance_id':n,'arm':arm,'trial':j,'official':int(raw['resolved']),'verified':int(o['verified']),'steps':gen['steps'],'model_calls':gen['model_calls'],'reused_exact_prefix_calls':gen['reused_exact_prefix_calls'],'reply_limit_hits':sum(z['finish']=='limit' for z in records),'tool_actions':gen['tool_actions'],'stop':gen['stop'],'nonempty':int(raw['nonempty']),'output_tokens':sum(q['output_tokens'] for q in records),'patch_sha256':gen['patch_sha256'],'report':raw['report']}
                trials.append(prediction);outcomes.append(prediction);terminations[arm][gen['stop']]+=1
            for metric in ('official','verified'):
                vals=[t[metric] for t in outcomes];row[f'{arm}_{metric}_solved']=sum(vals);row[f'{arm}_{metric}_pass4']=max(vals);row[f'{arm}_{metric}_trial1']=vals[0]
        assert len(set(hashes))==1;issues.append(row)
    totals={};diff={}
    for metric in ('official','verified'):
        totals[metric]={}
        for a in 'ABC':
            solved=sum(r[f'{a}_{metric}_solved'] for r in issues);any4=sum(r[f'{a}_{metric}_pass4'] for r in issues)
            totals[metric][a]={'solved_rollouts':solved,'total_rollouts':400,'avg_at_4_pct':100*solved/400,'solved_issues':any4,'total_issues':100,'pass_at_4_pct':any4,'trial1_pass_pct':sum(r[f'{a}_{metric}_trial1'] for r in issues)}
        gained=[r['instance_id'] for r in issues if r[f'C_{metric}_pass4'] and not r[f'B_{metric}_pass4']]
        lost=[r['instance_id'] for r in issues if r[f'B_{metric}_pass4'] and not r[f'C_{metric}_pass4']]
        discord=len(gained)+len(lost);pv=min(1.,2*sum(math.comb(discord,k) for k in range(min(len(gained),len(lost))+1))/2**discord) if discord else 1.
        diff[metric]={'C_only':gained,'B_only':lost,'net_pass4_pp':len(gained)-len(lost),'net_avg4_pp':totals[metric]['C']['avg_at_4_pct']-totals[metric]['B']['avg_at_4_pct'],'paired_exact_p_on_pass4':pv}
    assert len(trials)==1200
    writecsv(STUDY/'analysis/per_rollout.csv',trials);writecsv(STUDY/'analysis/per_issue.csv',issues)
    doc={'totals':totals,'C_vs_B':diff,'terminations':{a:dict(w) for a,w in terminations.items()},'official_noop_resolves':exceptions,'partition_sha256':sha(STUDY/'data/partition.json'),'training_sha256':sha(STUDY/'data/train.json'),'per_issue_sha256':sha(STUDY/'analysis/per_issue.csv'),'per_rollout_sha256':sha(STUDY/'analysis/per_rollout.csv')}
    import statistics
    doc['behavior']={}
    for arm in 'ABC':
        rs=[z for z in trials if z['arm']==arm]
        doc['behavior'][arm]={'nonempty_patches':sum(z['nonempty'] for z in rs),'native_finishes':sum(z['stop']=='finish' for z in rs),'reached_300':sum(z['stop']=='max_steps' for z in rs),'median_steps':statistics.median(z['steps'] for z in rs),'total_generated_tokens':sum(z['output_tokens'] for z in rs)}
    doc['parser_revision']='native-qwen3-v2';doc['preserved_identical_model_decisions']=sum(z['reused_exact_prefix_calls'] for z in trials)
    atomic(STUDY/'analysis/results.json',doc)
    lines=['# Qwen3-8B 追加 36 条 TrajFix 轨迹的实验','','同一份 SWE-bench Verified 400/100 划分。每题每组独立采样 4 次，每次最多 300 个 OpenHands 步骤。','','| 组别 | 训练轨迹 | 官方 AVG@4 | 官方 Pass@4 | 补充核验 AVG@4 | 补充核验 Pass@4 |','|---|---|---:|---:|---:|---:|']
    for a,descr in [('A','原始权重'),('B','278 条直接成功'),('C','相同 278 条直接成功，加 36 条修复成功')]:
        x,y=totals['official'][a],totals['verified'][a];lines.append(f"| {a} | {descr} | {x['avg_at_4_pct']:.2f}% ({x['solved_rollouts']}/400) | {x['solved_issues']}% | {y['avg_at_4_pct']:.2f}% | {y['solved_issues']}% |")
    for metric,title in [('official','官方评分'),('verified','补充核验')]:
        z=diff[metric];lines+=['','## '+title+'下的 C 与 B','',f"AVG@4 相差 {z['net_avg4_pp']:+.2f} 个百分点，Pass@4 相差 {z['net_pass4_pp']:+d} 个百分点。",'','C 单独通过的题目为 '+('、'.join(z['C_only']) or '无')+'。','','B 单独通过的题目为 '+('、'.join(z['B_only']) or '无')+'。']
    lines+=['','AVG@4 是 400 次解题中的通过比例。Pass@4 是 100 道题中四次至少通过一次的比例。补充核验要求非空补丁，沿用原先冻结的实际目标测试，并在候选修改测试时复核仅保留实现的补丁。']
    textfile(STUDY/'summary.md','\n'.join(lines)+'\n')
    atomic(STUDY/'runtime/complete.json',{'unix':time.time(),'completed_official_trials':1200,'results_sha256':sha(STUDY/'analysis/results.json')})
    print(json.dumps(totals,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
