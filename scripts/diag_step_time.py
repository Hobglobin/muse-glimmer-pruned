import sys, json, time, torch
sys.path.insert(0,'src')
import glimmer as g, sparse as sp
from torch.profiler import profile, ProfilerActivity
m,_=g.load(); ctl=sp.SparseCtl(); sp.patch(m,ctl,sp.load_routing(g.RESULTS/'routing_E32.pt',m)); sp.prepare_gather(m)
r=[json.loads(l) for l in open(g.RESULTS/'refs.jsonl')][1]
out=m(input_ids=torch.tensor([r['prompt_ids']],device='cuda'),use_cache=True,logits_to_keep=1); cache=out.past_key_values
x=torch.tensor([[r['ref_ids'][0]]],device='cuda')
def run(n):
    for _ in range(n):
        with torch.no_grad(): m(input_ids=x,past_key_values=cache,use_cache=True)
        cache.crop(-1)
for mode,top in (('dense',0),('gather',8),('gather',16)):
    ctl.mode,ctl.top_experts=mode,top
    run(3); torch.cuda.synchronize(); t0=time.perf_counter(); run(20); torch.cuda.synchronize(); wall=(time.perf_counter()-t0)/20*1000
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        run(5); torch.cuda.synchronize()
    ev=p.key_averages(); gpu=sum(e.device_time_total for e in ev)/5/1000
    ffn=sum(e.device_time_total for e in ev if 'kernel' in e.key and ('_down' in e.key or '_gate_up' in e.key))/5/1000
    print(f"{mode:6s} top{top:<2d}: wall {wall:5.1f} ms/step   GPU kernel time {gpu:5.1f} ms/step   triton FFN {ffn:4.1f} ms   launches/step {sum(e.count for e in ev)//5}")
