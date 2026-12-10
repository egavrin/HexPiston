#include "qx_hmx.h"
#include "graph_wire.h"
#include "cli_close.h"
#include "qx_weights.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int integer(const char *text, int high) {
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    return errno || !*text || *end || value < 0 || value > high ? -1 : (int)value;
}

static int read_expert(qx_weights *file, int layer, int expert, const char *part,
                       unsigned rows, unsigned cols, uint16_t *out) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%d.ffn_%s_exps.weight", layer, part);
    const qx_tensor *t = qx_weights_find(file, name);
    if (!t || t->rank != 3 || t->dims[0] != cols || t->dims[1] != rows || t->dims[2] != 256) return -1;
    return qx_weights_f16(file, t, expert, 0, rows, out, (size_t)rows * cols);
}

static int trace_expert(qx_hmx *hmx,const char *dir,unsigned m,const uint16_t *x,const uint16_t *w) {
    size_t n=m*512, bytes=sizeof(qg_request)+n*8;
    uint8_t *input=malloc(bytes);
    float *swiglu=malloc(n*4);
    int rc=1;
    if (!input || !swiglu) goto done;
    qg_request p={.rows=m};
    memcpy(input,&p,sizeof(p));
    float *gate=(float *)(input+sizeof(p));
    if ((rc=qx_hmx_matmul(hmx,m,512,2048,x,w,gate)) ||
        (rc=qx_hmx_matmul(hmx,m,512,2048,x,w+512*2048,gate+n)) ||
        (rc=qx_hmx_command(hmx,QG_EXPERT_ACTIVATION,input,bytes,swiglu,n*4))) goto done;
    const char *names[]={"gate.f32","up.f32","swiglu.f32"};
    const float *arrays[]={gate,gate+n,swiglu};
    for (unsigned i=0; i<3; ++i) {
        char path[4096]; int k=snprintf(path,sizeof(path),"%s/%s",dir,names[i]);
        if (k<0 || (size_t)k>=sizeof(path)) { rc=1; break; }
        FILE *f=fopen(path,"wb");
        if (!f) { rc=1; break; }
        if (fwrite(arrays[i],4,n,f)!=n) rc=1;
        if (fclose(f)) rc=1;
        if (rc) break;
    }
done:
    free(input); free(swiglu); return rc;
}

int main(int argc, char **argv) {
    if (argc != 7 && argc != 8) {
        fprintf(stderr, "usage: qx-expert TRUNK LAYER EXPERT M INPUT.f16 OUTPUT.f32 [TRACE_DIR]\n");
        return 2;
    }
    int layer = integer(argv[2], 39), expert = integer(argv[3], 255), m = integer(argv[4], 32);
    if (layer < 0 || expert < 0 || m < 1) return 2;
    const size_t count = (size_t)m * 2048, weights = 2048 * 512;
    uint16_t *x = malloc(count * 2), *w = malloc(3 * weights * 2);
    float *y = malloc(count * 4);
    qx_weights *file = NULL;
    qx_hmx *hmx = NULL;
    char error[256] = "";
    int rc = 1;
    FILE *f = fopen(argv[5], "rb");
    if (!f || !x || !w || !y || fread(x, 2, count, f) != count || fgetc(f) != EOF || ferror(f)) goto done;
    fclose(f); f = NULL;
    if (qx_weights_open(argv[1], &file, error, sizeof(error)) ||
        read_expert(file, layer, expert, "gate", 512, 2048, w) ||
        read_expert(file, layer, expert, "up", 512, 2048, w + weights) ||
        read_expert(file, layer, expert, "down", 2048, 512, w + 2 * weights) || qx_hmx_open(&hmx)) goto done;
    rc = qx_hmx_expert(hmx, m, 2048, 512, x, w, w + weights, w + 2 * weights, y);
    if (rc) goto done;
    if (argc==8 && (rc=trace_expert(hmx,argv[7],m,x,w))) {
        fprintf(stderr,"expert trace requires the matching expert DSP module and a writable TRACE_DIR, rc=%d\n",rc);
        goto done;
    }
    rc = 1;
    f = fopen(argv[6], "wb");
    if (!f || fwrite(y, 4, count, f) != count) goto done;
    rc = fclose(f) != 0; f = NULL;
    qx_hmx_stats stats;
    if (!rc && !qx_hmx_get_stats(hmx, &stats))
        fprintf(stderr, "expert layer=%d id=%d rows=%d hmx_tiles=%llu\n", layer, expert, m, (unsigned long long)stats.hmx_tiles);
done:
    if (rc) fprintf(stderr, "expert failed rc=%d %s\n", rc, error);
    if (f) fclose(f);
    if (close_session(&hmx)) rc = 1;
    if (file) qx_weights_close(file);
    free(x); free(w); free(y);
    return rc ? 1 : 0;
}
