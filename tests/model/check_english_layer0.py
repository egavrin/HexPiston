"""Check the token-264 HC regression in the real ten-token OPPO layer workflow."""
import argparse
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('trace',type=Path)
p.add_argument('reference',type=Path)
a=p.parse_args()

def load(root,stem,suffix='f32'):
    return np.fromfile(root/f'{stem}.{suffix}',{'f32':'<f4','u32':'<u4','i64':'<i8'}[suffix])

def actual(k): return load(a.trace,'pos0.layer0.'+k)
def expected(k): return load(a.reference,'step0.layer0.'+k)
def report(k,x,y):
    n=1 if 'states.' in k else 10
    x=x.reshape(n,-1).astype('f8');y=y.reshape(n,-1).astype('f8')
    err=np.linalg.norm(x-y,axis=1)/np.maximum(np.linalg.norm(y,axis=1),1e-30)
    print(k,'row_relative_l2',np.array2string(err,precision=7,max_line_width=200),'max_abs',np.max(abs(x-y)))
    return bool(np.max(err)<0.002)

raw=expected('attn_hyper_connection.input_mix_weight_down').reshape(10,256)/4
activated=(raw.astype('f8')/(1+np.exp(-raw.astype('f8')))).astype('f4')
actual_raw=actual('hc_down').reshape(10,256)
actual_activated=actual('hc_activated').reshape(10,256)
print('token264 lane45 actual raw_down and SiLU',actual_raw[1,45],actual_activated[1,45],
      'expected',raw[1,45]*4,activated[1,45], 'FP16 actual/expected',
      actual_activated[1,45].astype('f2').view('u2'),activated[1,45].astype('f2').view('u2'))
passed=abs(actual_activated[1,45])<1e-30
for k,v in [('hc_norm',expected('attn_hyper_connection.hc_norm')),('hc_down',4*raw),('hc_activated',activated),('hc_up',expected('attn_hyper_connection.input_mix_weight_up'))]:
    passed=report(k,actual(k),v) and passed
def stored(x,width): return x.reshape(10,16,2,width).transpose(0,2,1,3).reshape(10,-1)
qkv=expected('linear_attn.in_proj_qkv').reshape(10,8192)
qkvz=np.concatenate([qkv[:,:4096],stored(qkv[:,4096:],128),stored(expected('linear_attn.in_proj_z'),128)],axis=1)
ba=np.concatenate([stored(expected('linear_attn.in_proj_b'),1),stored(expected('linear_attn.in_proj_a'),1)],axis=1)
for k,v in [('gdn_qkv_z',qkvz),('gdn_beta_alpha',ba),('gdn_core',stored(expected('linear_attn.norm'),128))]:
    passed=report(k,actual(k),v) and passed
for k in ('input','attn_hyper_connection.0','attn_hyper_connection.2','linear_attn.0','mlp_hyper_connection.0','mlp.gate.1','mlp.0','output','recurrent_states.0','conv_states.0'):
    passed=report(k,actual(k),expected(k)) and passed
routes=load(a.trace,'pos0.layer0.mlp.gate.2','u32').reshape(10,8)
ref=load(a.reference,'step0.layer0.mlp.gate.2','i64').reshape(10,8)
print('exact route IDs in order',np.array_equal(routes,ref))
passed=passed and np.array_equal(routes,ref)
raise SystemExit(0 if passed else 1)
