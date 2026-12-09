"""Replay the isolated GDN recurrence with captured projection outputs from the eager oracle."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'reference'))
from shards import descriptors

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('trunk', type=Path)
p.add_argument('layer0_trace', type=Path)
p.add_argument('--device-trace', type=Path)
a = p.parse_args()


def data(name):
    return np.fromfile(a.layer0_trace / f'step0.layer0.{name}.f32', '<f4')


def stored(rows, width):
    return rows.reshape(-1, 16, 2, width).transpose(0, 2, 1, 3).reshape(len(rows), -1)


qkv = data('linear_attn.in_proj_qkv').reshape(-1, 8192)
m = len(qkv)
z = data('linear_attn.in_proj_z').reshape(m, -1)
fused = np.concatenate([qkv[:, :4096], stored(qkv[:, 4096:], 128), stored(z, 128)], axis=1)
ba = np.concatenate([stored(data('linear_attn.in_proj_'+n).reshape(m, -1), 1) for n in ('b', 'a')], axis=1)
if a.device_trace:
    def device(name): return np.fromfile(a.device_trace/f'pos0.layer0.{name}.f32', '<f4')
    fused = device('gdn_qkv_z').reshape(m, 12288)
    ba = device('gdn_beta_alpha').reshape(m, 64)

params = bytearray()
with a.trunk.open('rb') as f:
    tensors = descriptors(f.read(16 << 20))
    for suffix in ('ssm_conv1d.weight', 'ssm_a', 'ssm_dt.bias', 'ssm_norm.weight'):
        shape, kind, offset = tensors['blk.0.'+suffix]
        assert kind == 0
        f.seek(offset)
        params.extend(f.read(4*int(np.prod(shape))))

with tempfile.TemporaryDirectory() as work:
    source = Path(work)/'replay.c'
    executable = Path(work)/'replay'
    source.write_text('''#include "graph_dsp.c"
#include <stdio.h>
/* This fixture has no mapped weights. */
int qx_bank_release(qx_bank_lease *lease) { (void)lease; abort(); }
int main(void) {
    graph *g=calloc(1,sizeof(*g));
    if (!g || fread(&g->count,4,1,stdin)!=1 || !g->count || g->count>QG_CHUNK) return 1;
    g->rows=calloc(g->count,sizeof(token_row));
    float *weights=malloc((8192*4+32+32+128)*4);
    if (!g->rows || !weights) return 1;
    for (unsigned j=0;j<g->count;++j) if (fread(g->rows[j].qkv,4,12288,stdin)!=12288) return 1;
    for (unsigned j=0;j<g->count;++j) if (fread(g->rows[j].ba,4,64,stdin)!=64) return 1;
    unsigned n=8192*4+32+32+128;
    if (fread(weights,4,n,stdin)!=n || gdn(g,0,weights)) return 1;
    for (unsigned j=0;j<g->count;++j) if (fwrite(g->rows[j].core,4,4096,stdout)!=4096) return 1;
    if (fwrite(g->delta[0]->memory,1,sizeof(g->delta[0]->memory),stdout)!=sizeof(g->delta[0]->memory)) return 1;
    qx_dsp_graph_close(g); free(weights); return 0;
}''')
    discard = '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections'
    subprocess.run(['clang', '-O2', '-ffunction-sections', discard, '-Imodel', '-Iinclude', '-Ihx',
                    str(source), '-lm', '-o', str(executable)], cwd=root, check=True)
    raw = subprocess.check_output([str(executable)], input=m.to_bytes(4, 'little')+fused.tobytes()+ba.tobytes()+params)
values = np.frombuffer(raw, '<f4')
actual = values[:m*4096].reshape(m, -1)
expect = stored(data('linear_attn.norm').reshape(m, -1), 128)
state = values[m*4096:].reshape(2, 16, 128, 128)
expect_state = data('recurrent_states.0').reshape(16, 2, 128, 128).transpose(1, 0, 2, 3)
if a.device_trace:
    expect=device('gdn_core').reshape(m, -1)
    expect_state=device('recurrent_states.0').reshape(16, 2, 128, 128).transpose(1, 0, 2, 3)
row_error = np.linalg.norm(actual-expect, axis=1)/np.linalg.norm(expect, axis=1)
state_error = np.linalg.norm(state-expect_state)/np.linalg.norm(expect_state)
print('GDN gated output relative L2 by token:', row_error)
print('Recurrent state relative L2:', state_error)
assert np.max(row_error) < 1e-4 and state_error < 1e-4
