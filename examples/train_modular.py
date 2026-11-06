"""Train modular tasks and collect actual q/k, ETOCs and stable intervals.

Example: python examples/train_modular.py --modulus 97 --tasks addition multiplication
The training budget controls data collection, not the localization criterion.
"""
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
if __package__:
    from .demo_model import DemoConfig, OneLayerTransformer, build_data, fixed_probe_tokens
else:
    from demo_model import DemoConfig, OneLayerTransformer, build_data, fixed_probe_tokens
from grokking_etoc import ETOCMonitor, StabilityConfig, locate_stable_grokking
from grokking_etoc.change_points import sustained_accuracy_time


def jsonable(value):
    if isinstance(value,np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value,np.generic):
        return jsonable(value.item())
    if isinstance(value,dict):
        return {key:jsonable(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    path.write_text(json.dumps(jsonable(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


RESUME_FIELDS = ('task','p','model_seed','data_seed','probe_seed','probe_examples',
                 'train_fraction','d_model','n_heads','d_head','d_mlp',
                 'observation_interval','optimizer','dtype','torch','device')


def validate_resume_settings(previous,current):
    for name in RESUME_FIELDS:
        if name not in previous or name not in current or previous[name] != current[name]:
            raise ValueError(f'Resume configuration mismatch: {name}')
    # Early runs predate the source fingerprint; their stage manifests supply it.
    fingerprint = previous.get('model_source_sha256')
    if fingerprint is not None and fingerprint != current.get('model_source_sha256'):
        raise ValueError('Resume model source changed')
    return fingerprint is not None


def run(task, seed, args):
    folder = args.output/f'{task}_mod{args.modulus}_seed{seed}'
    if folder.exists():
        raise FileExistsError(f'Keep prior results; choose a new output directory: {folder}')
    folder.mkdir(parents=True)
    cfg = DemoConfig(task=task,p=args.modulus)
    data = build_data(cfg)
    probe = fixed_probe_tokens(cfg,data)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if args.device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(args.device)
    model = OneLayerTransformer(cfg).to(args.device)
    tensor = lambda values: torch.as_tensor(values,dtype=torch.long,device=args.device)
    train_x,train_y = tensor(data['train_tokens']),tensor(data['train_targets'])
    test_x,test_y = tensor(data['test_tokens']),tensor(data['test_targets'])
    probe_tensor = tensor(probe)
    monitor = ETOCMonitor(probe,lag=args.every,kk_mode='token_representatives')
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,betas=(.9,.98),eps=1e-8,
                                 weight_decay=1.,foreach=False,fused=False)
    np.savez_compressed(folder/'inputs.npz',**data,probe_tokens=probe)
    settings = {**asdict(cfg),'model_seed':seed,'training_steps':args.steps,'observation_interval':args.every,
                'd_model':cfg.d_model,'n_heads':cfg.n_heads,'d_head':cfg.d_head,'d_mlp':cfg.d_mlp,
                'train_fraction':cfg.train_fraction,'train_examples':len(train_x),'test_examples':len(test_x),
                'optimizer':{'name':'AdamW','lr':.001,'betas':[.9,.98],'eps':1e-8,'weight_decay':1.,
                             'foreach':False,'fused':False,'full_batch':True,'scheduler':None},
                'device':str(args.device),'dtype':'float32 parameters; float64 cross entropy',
                'torch':torch.__version__,'windows':args.windows,'tolerance_intervals':2,
                'model_source_sha256':digest(Path(__file__).with_name('demo_model.py')),
                'input_sha256':digest(folder/'inputs.npz')}
    dump(folder/'config.json',settings)
    history,q_history,k_history,diagnostics = [],[],[],[]
    start = time.perf_counter()
    measurement_seconds = 0.
    start_step = 0
    if args.resume_parent is not None:
        source = args.resume_parent/folder.name
        previous = json.loads((source/'summary.json').read_text())
        for name,expected in previous['sha256'].items():
            if digest(source/name) != expected:
                raise ValueError(f'Resume source hash mismatch: {source/name}')
        previous_config = json.loads((source/'config.json').read_text())
        source_identity_verified = validate_resume_settings(previous_config,settings)
        with np.load(source/'inputs.npz',allow_pickle=False) as saved:
            for name,values in {**data,'probe_tokens':probe}.items():
                np.testing.assert_array_equal(saved[name],values)
        with (source/'metrics.csv').open() as handle:
            for row in csv.DictReader(handle):
                history.append({name:(value if name.endswith('_status') else
                                      int(value) if name=='step' else float(value) if value else None)
                                for name,value in row.items()})
        with np.load(source/'qk_history.npz',allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['step'],[row['step'] for row in history])
            q_history,k_history = list(saved['q'].copy()),list(saved['k'].copy())
        diagnostics = json.loads((source/'diagnostics.json').read_text())
        # Rebuild the live tracker from the exact saved q/k and verify scalar ETOCs.
        for row,q,k in zip(history,q_history,k_history):
            monitor.observe(row['step'],q,k,metrics={
                'train_loss':row['train_ce'],'test_loss':row['test_ce'],
                'train_accuracy':row['train_accuracy'],'test_accuracy':row['test_accuracy']})
            current = monitor.records[-1]
            for family in ['kk','qk']:
                if row[family] is None:
                    if current[family] is not None:
                        raise ValueError('Resume missing-value mismatch')
                else:
                    np.testing.assert_allclose(current[family],row[family],rtol=1e-12,atol=1e-14)
                if current[family+'_status'] != row[family+'_status']:
                    raise ValueError('Resume numeric-status mismatch')
        # This checkpoint is produced locally by this script and hash-verified above.
        checkpoint = torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
        start_step = checkpoint['step']
        if start_step != history[-1]['step'] or args.steps <= start_step:
            raise ValueError('Resume requires a later endpoint than the complete checkpoint history')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        torch.set_rng_state(checkpoint['cpu_rng'])
        if args.device.type=='cuda':
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        model.eval()
        with torch.no_grad():
            logits,q,k = model(probe_tensor)
        np.testing.assert_array_equal(q.cpu().numpy(),q_history[-1])
        np.testing.assert_array_equal(k.cpu().numpy(),k_history[-1])
        settings['resume'] = {'source':str(source.resolve()),'step':start_step,
                              'source_summary_sha256':digest(source/'summary.json'),
                              'model_source_identity_verified':source_identity_verified,
                              'replayed_scalar_records':len(history),
                              'qk_boundary_equal':True,'inputs_equal':True,'rng_restored':True}
        dump(folder/'config.json',settings)
        print(json.dumps({'task':task,'seed':seed,'resumed_at':start_step,
                          'prefix_records_verified':len(history)}),flush=True)

    def observe(step):
        nonlocal measurement_seconds
        obs_start = time.perf_counter()
        model.eval()
        with torch.no_grad():
            train_logits,_,_ = model(train_x)
            test_logits,_,_ = model(test_x)
            _,q,k = model(probe_tensor)
            row = {'step':step,
                   'train_ce':float(F.cross_entropy(train_logits.double(),train_y).cpu()),
                   'test_ce':float(F.cross_entropy(test_logits.double(),test_y).cpu()),
                   'train_accuracy':float((train_logits.argmax(-1)==train_y).double().mean().cpu()),
                   'test_accuracy':float((test_logits.argmax(-1)==test_y).double().mean().cpu())}
            q,k = q.cpu().numpy(),k.cpu().numpy()
        if not all(np.isfinite(value) for value in row.values()):
            raise FloatingPointError('Nonfinite training/evaluation metric')
        q_history.append(q.copy()); k_history.append(k.copy())
        monitor.observe(step,q,k,metrics={
            'train_loss':row['train_ce'],'test_loss':row['test_ce'],
            'train_accuracy':row['train_accuracy'],'test_accuracy':row['test_accuracy']})
        row.update({name:monitor.records[-1][name] for name in ['kk','qk','kk_status','qk_status']})
        history.append(row)
        diagnostics.append(monitor.last_diagnostics)
        with (folder/'metrics.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader();writer.writerows(history)
        measurement_seconds += time.perf_counter()-obs_start
        if step % 1000 == 0 or step == args.steps:
            print(json.dumps({'task':task,'modulus':args.modulus,'seed':seed,'step':step,
                              'train_accuracy':row['train_accuracy'],'test_accuracy':row['test_accuracy'],
                              'elapsed_seconds':round(time.perf_counter()-start,2)}),flush=True)
            np.savez_compressed(folder/'qk_history.npz',step=np.array([r['step'] for r in history]),
                                q=np.stack(q_history),k=np.stack(k_history))
            torch.save({'step':step,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                        'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                        'config':settings},folder/'checkpoint.pt')
            monitor.save(folder/'monitor.json')

    if start_step == 0:
        observe(0)
    for step in range(start_step+1,args.steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits,_,_ = model(train_x)
        loss = F.cross_entropy(logits.double(),train_y)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'Nonfinite loss at {step}')
        loss.backward()
        optimizer.step()
        if step % args.every == 0:
            observe(step)
    times = np.array([r['step'] for r in history])
    kk = np.array([np.nan if r['kk'] is None else r['kk'] for r in history])
    qk = np.array([np.nan if r['qk'] is None else r['qk'] for r in history])
    train_acc = np.array([r['train_accuracy'] for r in history])
    test_acc = np.array([r['test_accuracy'] for r in history])
    reports = {str(w):locate_stable_grokking(times,kk,qk,config=StabilityConfig(window=w),
                     test_accuracy=test_acc,accuracy_cadence=args.every) for w in args.windows}
    train_ref = sustained_accuracy_time(times,train_acc,cadence=args.every)
    test_ref = sustained_accuracy_time(times,test_acc,cadence=args.every)
    dump(folder/'localization.json',reports)
    dump(folder/'diagnostics.json',diagnostics)
    runtime = time.perf_counter()-start
    summary = {'task':task,'modulus':args.modulus,'seed':seed,'optimizer_steps':args.steps,
               'additional_optimizer_steps':args.steps-start_step,'resumed_from_step':start_step,
               'observations':len(history),'elapsed_seconds':runtime,'measurement_seconds':measurement_seconds,
               'train_reference':train_ref,'test_reference':test_ref,
               'missing_qk_steps':[r['step'] for r in history if r['qk'] is None],
               'missing_kk_steps':[r['step'] for r in history if r['kk'] is None],
               'last_train_accuracy':history[-1]['train_accuracy'],'last_test_accuracy':history[-1]['test_accuracy'],
               'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated() if args.device.type=='cuda' else None,
               'sha256':{p.name:digest(p) for p in folder.iterdir() if p.is_file()},
               'windows':{str(w):{'first':reports[str(w)]['first'],'current':reports[str(w)]['current'],
                                 'episode_count':len(reports[str(w)]['episodes']),
                                 'any_inside':any(e['status']=='inside' for e in reports[str(w)]['episodes'])}
                          for w in args.windows}}
    dump(folder/'summary.json',summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modulus',type=int,default=97)
    parser.add_argument('--tasks',nargs='+',choices=['addition','multiplication','copy'],default=['addition','multiplication'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1])
    parser.add_argument('--steps',type=int,default=20000)
    parser.add_argument('--every',type=int,default=100)
    parser.add_argument('--windows',nargs='+',type=int,default=[10,20,30])
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--output',type=Path,default=Path('artifacts/modular'))
    parser.add_argument('--resume-parent',type=Path,help='Read completed runs/checkpoints from this directory')
    args = parser.parse_args(argv)
    if args.steps < 0 or args.every < 1 or args.steps % args.every:
        parser.error('steps must be nonnegative and divisible by positive every')
    if len(set(args.tasks))!=len(args.tasks) or len(set(args.seeds))!=len(args.seeds):
        parser.error('tasks and seeds must be unique')
    for task in args.tasks:
        DemoConfig(task=task,p=args.modulus).validate()
    for window in args.windows:
        StabilityConfig(window=window)
    args.device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for task in args.tasks:
        for seed in args.seeds:
            results.append(run(task,seed,args))
            dump(args.output/'completion.json',{'runs':results,'requested_runs':len(args.tasks)*len(args.seeds)})
    print(json.dumps({'completed':len(results),'output':str(args.output)}),flush=True)
    return results


if __name__=='__main__':
    main()
