"""Two-rank, target-token-weighted Qwen3 LoRA training on a prepared trajectory manifest."""
import contextlib
import math
import os
import time
import uuid
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from common500 import ROOT,read,atomic,sha,journal
from sft_manifest import epoch_batches, project_path, rank_lanes, training_input
from hardware import load_base

SEED=170717
GROUP=48
EPOCHS=5
LR=0.00005
TARGETS=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
def ce_block(head,h,y):
    return F.cross_entropy(head(h).float(),y,reduction='sum')
def batch_loss(causal,a,p):
    offload=torch.autograd.graph.save_on_cpu(pin_memory=False) if a.numel()>15000 else contextlib.nullcontext()
    with offload:
        h=causal.model(input_ids=a.view(1,-1),use_cache=False,return_dict=True).last_hidden_state[0]
    h=h.index_select(0,p-1);y=a.index_select(0,p)
    values=[checkpoint(ce_block,causal.lm_head,h[j:j+128],y[j:j+128],use_reentrant=False,preserve_rng_state=False) for j in range(0,len(y),128)]
    return torch.stack(values).sum()
def train(arm,rank,manifest=None):
    arm,source,n=training_input(arm,manifest)
    names=n['groups'][arm]
    input_hash=sha(source)
    folder=project_path(source.parent.parent/'training'/arm)
    folder.mkdir(parents=True,exist_ok=True)
    previous=folder/'resume.json'
    if manifest is not None:
        for fp in (previous, folder/'config.json', folder/'done.json'):
            if fp.is_file() and read(fp).get('input_sha256') != input_hash:
                raise ValueError(f'Checkpoint belongs to a different input manifest: {fp}')
    world=2;torch.cuda.set_device(rank);torch.set_num_threads(2);torch.manual_seed(SEED)
    slots={pair['unrepaired']:pair['recovered'] for pair in n.get('pairs',())}
    batches=[batch for epoch in range(EPOCHS) for batch in epoch_batches(names,epoch,SEED,GROUP,slots)]
    device=torch.device('cuda',rank)
    dist.init_process_group('gloo',init_method=os.environ['TRAIN_STORE'],rank=rank,world_size=world,timeout=timedelta(minutes=25))
    if rank==0:print('loading',arm,flush=True)
    causal=load_base(rank);causal.config.use_cache=False
    causal.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy=get_peft_model(causal,LoraConfig(r=16,lora_alpha=32,lora_dropout=0,bias='none',target_modules=TARGETS,task_type='CAUSAL_LM'))
    policy.train();params=[v for v in policy.parameters() if v.requires_grad]
    import hashlib
    init_digest=hashlib.sha256()
    for value in params:init_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    initial=init_digest.hexdigest()
    signatures=[None for _ in range(world)]
    dist.all_gather_object(signatures,initial);assert len(set(signatures))==1

    assert all(v.dtype==torch.float32 for v in params)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.0,betas=(.9,.999),foreach=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=200)
    step=0;tokens=0;start=time.time();total=len(batches);warmup=math.ceil(.05*total)
    if previous.is_file():
        state=read(previous);q=folder/state['checkpoint'];set_peft_model_state_dict(policy,load_file(str(q/'adapter_model.safetensors')))
        misc=torch.load(q/'training_state.pt',map_location='cpu',weights_only=False)
        opt.load_state_dict(misc['optimizer']);scaler.load_state_dict(misc['scaler']);step=misc['step'];tokens=misc['tokens']
    if rank==0:
        atomic(folder/'config.json',{'arm':arm,'base_revision':'b968826d9c46dd6066d109eabc6255188de91218','seed':SEED,'r':16,'alpha':32,'dropout':0,'target_modules':TARGETS,'trainable_parameters':sum(v.numel() for v in params),'initial_lora_sha256':initial,'epochs':EPOCHS,'warmup_ratio':.05,'warmup_updates':warmup,'trajectory_max_length':131072,'gradient_reduction':'Gloo all-reduce of FP32 gradients staged through CPU memory','optimizer':'AdamW, zero decay, token-weighted global mean, clip norm 1','learning_rate_peak':LR,'schedule':'5% warmup rounded to whole updates, then cosine decay','trajectories_per_update':GROUP,**({'global_issues_per_update':GROUP} if manifest is None else {}),'updates':total,'dtype':'fp16 frozen base and autocast, fp32 trainable adapter and optimizer','input_sha256':input_hash,'input_manifest':str(source.relative_to(ROOT))})
    while step<total:
        tick=time.time();picks=batches[step]
        lanes=rank_lanes(n['rows'],picks,world)
        global_labels=sum(j['targets'] for k in picks for j in n['rows'][k]['chunks'])
        lr=LR*min((step+1)/warmup,1)*(.5+.5*math.cos(math.pi*max(0,step-warmup+1)/(total-warmup+1)))
        for group in opt.param_groups:group['lr']=lr
        retry=0
        while True:
            local=torch.zeros(1,dtype=torch.float64,device=device)
            opt.zero_grad(set_to_none=True)
            # A final batch can contain just one trajectory. The idle rank must take part in the same reduction.
            if not lanes[rank]:
                scaler.scale(local)
                for v in params:
                    v.grad=torch.zeros_like(v)
            for k in lanes[rank]:
                for j in n['rows'][k]['chunks']:
                    with np.load(ROOT/j['path'],allow_pickle=False) as ds:
                        a=torch.as_tensor(ds['ids'].astype(np.int64),device=device);p=torch.as_tensor(ds['pos'].astype(np.int64),device=device)
                    with torch.autocast('cuda',dtype=torch.float16):loss=batch_loss(causal,a,p)
                    local+=loss.detach().double()
                    scaler.scale(loss/global_labels).backward()
                    if step==0 or step%6==0:
                        torch.cuda.synchronize()
                        print('rank',rank,'first-update segment',k,len(a),len(p),'peak MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
                    del loss,a,p
            gradients=[v.grad for v in params];assert all(g is not None for g in gradients)
            flat_device=torch._utils._flatten_dense_tensors(gradients)
            flat=flat_device.cpu();dist.all_reduce(flat);flat_device.copy_(flat);del flat
            flat=flat_device
            for dst,src in zip(gradients,torch._utils._unflatten_dense_tensors(flat,gradients)):dst.copy_(src)
            del flat,flat_device
            scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,1.0)
            good=bool(torch.isfinite(norm));oldscale=scaler.get_scale()
            if good:scaler.step(opt);scaler.update();break
            scaler.update(new_scale=oldscale/2);retry+=1
            if retry>=7:raise FloatingPointError('nonfinite LoRA gradients')
        cpu_loss=local.cpu();dist.all_reduce(cpu_loss);local=cpu_loss;tokens+=global_labels;step+=1
        if rank==0:
            val={'step':step,'total':total,'seconds':round(time.time()-tick,2),'trained_assistant_tokens':tokens,'target_tokens_this_update':global_labels,'nll':float(local.item()/global_labels),'grad_norm':float(norm.item()),'lr':lr,'scale':scaler.get_scale(),'peak_mib':torch.cuda.max_memory_allocated()//2**20,'wall_this_session':round(time.time()-start,2),'unix':time.time()}
            atomic(folder/'progress.json',val);journal(folder/'metrics.jsonl',val);print(val,flush=True)
            if step%math.ceil(len(names)/GROUP)==0 or step%4==0 or step==total:
                ck=folder/('checkpoint_'+str(step));tmp=folder/('saving_'+uuid.uuid4().hex[:10]);tmp.mkdir()
                policy.save_pretrained(str(tmp),safe_serialization=True,save_embedding_layers=False)
                torch.save({'step':step,'tokens':tokens,'optimizer':opt.state_dict(),'scaler':scaler.state_dict()},tmp/'training_state.pt')
                # A previous process may have published this step just before advancing the resume pointer.
                if ck.exists():
                    ck=folder/(ck.name+'_'+uuid.uuid4().hex[:10])
                tmp.rename(ck)
                atomic(previous,{'checkpoint':ck.name,'input_sha256':input_hash})
        dist.barrier()
    if rank==0:
        assert tokens==EPOCHS*n['stats'][arm]['assistant_targets']
        ck=folder/read(previous)['checkpoint']
        stats=n['stats'][arm]
        atomic(folder/'done.json',{'checkpoint':str(ck.relative_to(ROOT)),'sha256':sha(ck/'adapter_model.safetensors'),
                                   'updates':step,'trained_assistant_tokens':tokens,'unique_issues':stats['issues'],
                                   'trajectories':len(names),'epochs':EPOCHS,'input_sha256':input_hash})
    dist.destroy_process_group()
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('rank',type=int,choices=(0,1))
    ap.add_argument('--manifest',help='Prepared OpenHands data/train.json. Omit for the legacy B/C experiment.')
    a=ap.parse_args()
    train(a.arm,a.rank,a.manifest)
