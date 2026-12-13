/* The QSA heads that run on workers give the same bits as the former loop over 8 heads at a time.
   cc -std=gnu11 -O2 -Iinclude -Ihx -Imodel tests/model/qsa-reduce.c -lm -Wl,-undefined,dynamic_lookup -o qsa-reduce
   (macOS: the DSP symbols that this test does not call stay unresolved.) Then run ./qsa-reduce. */
#include "../../model/graph_dsp.c"
#include <stdio.h>

enum { POSITIONS=70 };

/* The former qsa_reduce: 8 heads of one kv head at a time, one score slot for each lane. */
static void reference_reduce(const attention_cache *c,const qsa_query *queries,unsigned rows,const float *w) {
    unsigned total=queries[rows-1].pos+1;
    for (unsigned base=0;base<16;base+=8) {
        unsigned offset=(base/8)*256;
        float maxima[2][8], denominators[2][8]={0}, decoded[256];
        for (unsigned j=0;j<rows;++j) for (unsigned lane=0;lane<8;++lane) {
            unsigned h=base+lane;
            token_row *r=queries[j].row;
            float *q=r->qkv+h*512;
            rms(q,q,w,256); rotate(q,&queries[j].rotation);
            maxima[j][lane]=-INFINITY;
            memset(r->core+h*256,0,256*sizeof(float));
        }
        for (unsigned t=0;t<total;) {
            unsigned active=qsa_visible(queries,t)+2*(rows==2 && qsa_visible(queries+1,t));
            if (!active) { t=(t/4+1)*4; continue; }
            qsa_decode_kv(decoded,c->kv+t*1024+offset,256);
            for (unsigned j=0;j<rows;++j) {
                if (!(active & (1u<<j))) continue;
                float *scores=queries[j].scores+t*8;
                for (unsigned lane=0;lane<8;++lane) {
                    const float *q=queries[j].row->qkv+(base+lane)*512;
                    float sum=0;
                    for (unsigned d=0;d<256;++d) sum+=q[d]*decoded[d];
                    scores[lane]=sum*(1.0f/16);
                    maxima[j][lane]=fmaxf(maxima[j][lane],scores[lane]);
                }
            }
            ++t;
        }
        for (unsigned t=0;t<total;) {
            unsigned active=qsa_visible(queries,t)+2*(rows==2 && qsa_visible(queries+1,t));
            if (!active) { t=(t/4+1)*4; continue; }
            qsa_decode_kv(decoded,c->kv+t*1024+512+offset,256);
            for (unsigned j=0;j<rows;++j) {
                if (!(active & (1u<<j))) continue;
                const float *scores=queries[j].scores+t*8;
                for (unsigned lane=0;lane<8;++lane) {
                    float score=scores[lane];
                    if (score==-INFINITY) continue;
                    float probability=expf(score-maxima[j][lane]);
                    denominators[j][lane]+=probability;
                    float *out=queries[j].row->core+(base+lane)*256;
                    for (unsigned d=0;d<256;++d) out[d]+=probability*decoded[d];
                }
            }
            ++t;
        }
        for (unsigned j=0;j<rows;++j) for (unsigned lane=0;lane<8;++lane) {
            unsigned h=base+lane;
            token_row *r=queries[j].row;
            float *out=r->core+h*256,*gate=r->qkv+h*512+256;
            for (unsigned d=0;d<256;++d) out[d]=out[d]/denominators[j][lane]*qx_sigmoid(gate[d]);
        }
    }
}

static float noise(uint32_t *state) { *state=*state*1664525u+1013904223u; return ((int)(*state>>8)-(1<<23))/(float)(1<<23); }

int main(void) {
    uint32_t state=5;
    attention_cache c={0};
    c.kv=calloc(POSITIONS*1024,sizeof(uint16_t));
    float w[256];
    for (unsigned i=0;i<256;++i) w[i]=1+0.1f*noise(&state);
    for (unsigned i=0;i<POSITIONS*1024;++i) { __fp16 h=(__fp16)(2*noise(&state)); memcpy(c.kv+i,&h,2); }
    token_row *rows=calloc(4,sizeof(token_row));
    for (unsigned j=0;j<2;++j) for (unsigned i=0;i<16*512;++i) rows[j].qkv[i]=rows[j+2].qkv[i]=noise(&state);
    uint8_t keep[POSITIONS/4+1];
    memset(keep,1,sizeof(keep));
    keep[3]=0;  /* A dropped group of complete positions. */
    unsigned failures=0;
    for (unsigned count=1;count<=2;++count) {
        float *scores[4];
        for (unsigned i=0;i<4;++i) scores[i]=calloc(16*POSITIONS,sizeof(float));
        qsa_query fresh[2],former[2];
        for (unsigned j=0;j<count;++j) {
            unsigned pos=POSITIONS-count+j;
            fresh[j]=(qsa_query){.row=rows+j,.pos=pos,.keep=keep,.scores=scores[j]};
            former[j]=(qsa_query){.row=rows+2+j,.pos=pos,.keep=keep,.scores=scores[2+j]};
            qsa_rotation_at(&fresh[j].rotation,pos);
            former[j].rotation=fresh[j].rotation;
        }
        qsa_reduce(NULL,&c,fresh,count,w);
        reference_reduce(&c,former,count,w);
        for (unsigned j=0;j<count;++j) {
            int same=!memcmp(rows[j].core,rows[2+j].core,16*256*sizeof(float)) && !memcmp(rows[j].qkv,rows[2+j].qkv,16*512*sizeof(float));
            printf("qsa_reduce rows=%u row=%u bit_equal=%d\n",count,j,same);
            failures+=!same;
        }
        /* Restore the inputs for the next count. */
        for (unsigned i=0;i<4;++i) free(scores[i]);
        state=5;
        for (unsigned i=0;i<256;++i) noise(&state);
        for (unsigned i=0;i<POSITIONS*1024;++i) noise(&state);
        for (unsigned j=0;j<2;++j) for (unsigned i=0;i<16*512;++i) rows[j].qkv[i]=rows[j+2].qkv[i]=noise(&state);
    }
    free(rows);
    free(c.kv);
    printf("%s qsa_reduce bit-equal to the former head loop\n",failures?"FAIL":"PASS");
    return failures!=0;
}
