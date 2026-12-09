"""Compare released GGUF rows with original Qwen BF16 checkpoint rows."""
import functools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys
import threading

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'reference'))
from shards import BASE, FORMATS, TRUNK, descriptors
from decode import decode

HF = 'https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8'
LOCAL = Path(sys.argv[1]) if len(sys.argv) > 1 else None

def byte_range(url, offset, length):
    end = offset + length - 1
    r = requests.get(f'{url}?qxrow={offset}-{end}', headers={'Range': f'bytes={offset}-{end}'}, timeout=90)
    r.raise_for_status()
    if r.status_code != 206 or len(r.content) != length or not r.headers['Content-Range'].startswith(f'bytes {offset}-{end}/'):
        raise ValueError(f'wrong HTTP range at {offset}')
    return r.content

index = requests.get(HF + '/model.safetensors.index.json', timeout=60).json()['weight_map']
shapes = descriptors(LOCAL.read_bytes() if LOCAL else byte_range(f'{BASE}/{TRUNK[0]}', 0, 16 << 20))

@functools.lru_cache(None)
def header(shard):
    url = f'{HF}/{shard}'
    n, = struct.unpack('<Q', byte_range(url, 0, 8))
    return json.loads(byte_range(url, 8, n)), 8+n

# (GGUF name, stored row, HF name, original row). Rows exercise both staggered value head groups.
cases = [
 (0,'attn_qkv_gate',0,'linear_attn.in_proj_qkv',0),
 (0,'attn_qkv_gate',2048,'linear_attn.in_proj_qkv',2048),
 (0,'attn_qkv_gate',4096+128,'linear_attn.in_proj_qkv',4096+256),
 (0,'attn_qkv_gate',8192+128,'linear_attn.in_proj_z',256),
 (0,'ssm_beta_alpha',1,'linear_attn.in_proj_b',2),
 (0,'ssm_beta_alpha',33,'linear_attn.in_proj_a',2),
 (0,'hc_attn_down_inject',0,'attn_hyper_connection.input_mix_weight_down',0),
 (0,'hc_attn_down_inject',256,'attn_hyper_connection.block_inject_weight',0),
 (3,'attn_q',1,'self_attn.q_proj',1),
 (3,'attn_q',256,'self_attn.q_proj',256),
 (3,'attn_k',1,'self_attn.k_proj',1),
 (3,'indexer.q_proj',1,'self_attn.indexer.index_qk_proj',1),
 (3,'indexer.k_proj',0,'self_attn.indexer.index_qk_proj',512),
]
for shard in set(index[f'model.language_model.layers.{i}.{n}.weight'] for i,_,_,n,_ in cases): header(shard)

def check(case):
    layer, tensor, row, name, orig = case
    shape, kind, start = shapes[f'blk.{layer}.{tensor}.weight']
    _, el, size = FORMATS[kind]
    stride = shape[-1] // el * size
    a = decode(byte_range(f'{BASE}/{TRUNK[0]}', start+stride*row, stride),kind).astype('float64')
    key=f'model.language_model.layers.{layer}.{name}.weight'
    shard=index[key]
    fields, data=header(shard)
    field=fields[key]
    assert field['dtype']=='BF16'
    b=decode(byte_range(HF+'/'+shard,data+field['data_offsets'][0]+orig*len(a)*2,len(a)*2),30).astype('float64')
    cosine = float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    ratio=float(a@b/(b@b))
    print(f'{tensor}[{row}] {name}[{orig}] cosine={cosine:.6f} scale={ratio:.5f}',flush=True)
    return cosine > 0.85 and 0.85 < ratio < 1.15

with ThreadPoolExecutor(5) as pool:
    raise SystemExit(0 if all(list(pool.map(check,cases))) else 1)
