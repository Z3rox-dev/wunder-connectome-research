"""Export, CPU parity and paired timing for equal-architecture research weights.
Reads Train input prefixes only; no labels, masks, V2 data or GPU operations.
Uses unchanged production exporter/kernel source, without creating a submission.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
os.environ['CX_FASTSCAN']='0'
import argparse,hashlib,json,time,sys,shutil,subprocess,platform
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'cmg'))
from common import Net
from pack import pack16x,CMinGRU16X

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def error(actual,reference):
    d=np.asarray(actual,np.float64)-np.asarray(reference,np.float64)
    return {'max_abs':float(np.max(np.abs(d))),'mean_abs':float(np.mean(np.abs(d))),
            'rmse':float(np.sqrt(np.mean(d*d))),
            'relative_l2':float(np.linalg.norm(d.ravel())/max(np.linalg.norm(np.asarray(reference).ravel()),1e-12)),
            'finite':bool(np.isfinite(actual).all())}

@torch.inference_mode()
def torch_stream(model,x):
    out=[]
    for seq in x:
        st=None;seqout=[]
        for row in seq:
            p,st=model(torch.from_numpy(row[None,None]),st);seqout.append(p[0,0,:2].numpy().copy())
        out.append(np.stack(seqout))
    return np.stack(out)

def c_stream(engine,x):
    out=[]
    for seq in x:
        engine.reset();out.append(np.stack([engine.step(row) for row in seq]))
    return np.stack(out)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--candidate',default=str(ROOT/'research_round3/global_correlation/alpha_0.001_anchor0.01_s81103_LE8TM_s700_last/epoch3.pt'))
    ap.add_argument('--tag',default='combo_s81103_epoch3');args=ap.parse_args()
    out=HERE/args.tag;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    aff=sorted(os.sched_getaffinity(0));cpu=aff[-1];os.sched_setaffinity(0,{cpu})
    paths={'source':ROOT/'runs/LE8TM_s700_last.pt','candidate':Path(args.candidate)}
    checkpoints={k:torch.load(p,map_location='cpu',weights_only=False) for k,p in paths.items()}
    src,can=checkpoints.values();assert src['cfg']==can['cfg'];assert set(src['sd'])==set(can['sd']);assert all(src['sd'][k].shape==can['sd'][k].shape for k in src['sd'])
    protocol={'paths':{k:str(p) for k,p in paths.items()},'checkpoint_sha256':{k:sha(p) for k,p in paths.items()},
        'source_exporter':str(ROOT/'cmg/pack.py'),'exporter_sha256':sha(ROOT/'cmg/pack.py'),
        'kernel_source':str(ROOT/'cmg/mgu16x.c'),'kernel_source_sha256':sha(ROOT/'cmg/mgu16x.c'),
        'inputs':'Train sequence0,1,2,3; first1000rows; no target or mask loaded',
        'cpu_affinity':cpu,'threads':1,'same_cfg_and_tensor_shapes':True,
        'tolerances_declared_before_run':{'c_fp16_vs_torch_max_abs':.01,'c_fp16_vs_torch_relative_l2':.005,'torch_chunk_vs_stream_max_abs':.001,'reset_abs':0.},
        'benchmark':'9 paired interleaved passes, reversing order everypass;4000rows/pass with reset eachsequence; Python ctypes wrapper included; no warmup routing or ensemble overhead',
        'scope':'Research model export only, not submission or server60min certification.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    shutil.copyfile(ROOT/'cmg/mgu16x.c',out/'mgu16x.c')
    command=['gcc','-O3','-mavx2','-mfma','-mf16c','-ffast-math','-shared','-fPIC','-o',str(out/'mgu16x_avx2.so'),str(out/'mgu16x.c'),'-lm']
    cp=subprocess.run(command,capture_output=True,text=True);assert cp.returncode==0,cp.stderr
    x=np.asarray(np.load(ROOT/'data/train_x.npy',mmap_mode='r')[:4,:1000],np.float32)
    engines={};models={};parity={};predictions={};packed={}
    for name,path in paths.items():
        pack=pack16x(str(path));(f,h),dims=pack;packed[name]={'header':dims,'float_vector_elements':len(f),'half_matrix_elements':len(h),'weight_bytes':f.nbytes+h.nbytes}
        np.savez(out/f'{name}_weights.npz',F=f,H=h,header=np.array(dims,np.int32))
        engines[name]=CMinGRU16X(str(out/'mgu16x_avx2.so'),[pack])
        ck=checkpoints[name];m=Net(ck['dscale'],**ck['cfg']).cpu().eval();m.load_state_dict(ck['sd']);models[name]=m
        t=time.perf_counter();stream=torch_stream(m,x)
        with torch.inference_mode():
            batch=m(torch.from_numpy(x),None)[0][...,:2].numpy()
            state=None;chunks=[]
            for lo in range(0,1000,127):
                p,state=m(torch.from_numpy(x[:,lo:lo+127]),state);chunks.append(p[...,:2].numpy())
            chunk=np.concatenate(chunks,axis=1)
        c=c_stream(engines[name],x);replay=c_stream(engines[name],x[:1])[0]
        creset=float(np.max(np.abs(replay-c[0])));treplay=torch_stream(m,x[:1,:100])[0];treset=float(np.max(np.abs(treplay-stream[0,:100])))
        par={'c_vs_torch_stream_all':error(c,stream),'c_vs_torch_stream_postwarmup':error(c[:,99:],stream[:,99:]),
             'torch_batch_vs_stream':error(batch,stream),'torch_chunk127_vs_stream':error(chunk,stream),
             'c_reset_error':creset,'torch_reset_error':treset,'seconds':time.perf_counter()-t}
        par['passed']=bool(par['c_vs_torch_stream_all']['finite'] and par['c_vs_torch_stream_all']['max_abs']<.01 and par['c_vs_torch_stream_all']['relative_l2']<.005 and par['torch_batch_vs_stream']['max_abs']<.001 and par['torch_chunk127_vs_stream']['max_abs']<.001 and creset==0 and treset==0)
        parity[name]=par;predictions[name+'_torch']=stream;predictions[name+'_c']=c
        print('PARITY',name,json.dumps(par),flush=True)
    # Warm both engines, then interleave timing so shared-host drift affects both.
    for engine in engines.values():c_stream(engine,x[:1,:128])
    timings={name:[] for name in engines};pairs=[]
    for repeat in range(9):
        order=['source','candidate'] if repeat%2==0 else ['candidate','source'];row={}
        for name in order:
            engine=engines[name];t=time.perf_counter()
            for seq in x:
                engine.reset()
                for xx in seq:engine.step(xx)
            us=(time.perf_counter()-t)*1e6/x.shape[0]/x.shape[1];timings[name].append(us);row[name]=us
        pairs.append(row['candidate']/row['source'])
    deltas=error(predictions['candidate_c']-predictions['source_c'],predictions['candidate_torch']-predictions['source_torch'])
    result={'protocol':protocol,'cfg':src['cfg'],'packed':packed,'parity':parity,
            'same_export_layout':packed['source']==packed['candidate'],
            'training_update_delta_export_error':deltas,
            'timing_us_per_row':{k:{'median':float(np.median(v)),'min':min(v),'max':max(v),'passes':v} for k,v in timings.items()},
            'paired_candidate_over_source_ratio_median':float(np.median(pairs)),'paired_ratios':pairs,
            'cpu':{'machine':platform.machine(),'affinity_cpu':cpu,'processor':platform.processor()},
            'binary_sha256':sha(out/'mgu16x_avx2.so'),'build_command':command,
            'training_only_change_adds_inference_operations':False,
            'targets_read':False,'v2_read':False,'gpu_used':False}
    np.savez_compressed(out/'parity_predictions.npz',**predictions,seq=np.arange(4),row=np.arange(1000))
    (out/'results.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)
    assert all(p['passed'] for p in parity.values())

if __name__=='__main__':main()
