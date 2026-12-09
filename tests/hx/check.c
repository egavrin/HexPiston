#include "qx_hmx.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int check_close_retry(qx_hmx **session);
int check_partial_open(void);

static int reject_oversized_expert(qx_hmx *session) {
    const uint32_t dims[] = {2048, 65536, 1};
    size_t bytes = sizeof(dims) + 2 * (2048 + 3 * 65536);
    uint8_t *input = calloc(1,bytes);
    float output[2048];
    if (!input) return 1;
    memcpy(input,dims,sizeof(dims));
    int rc=qx_hmx_command(session,2,input,bytes,output,sizeof(output));
    free(input);
    printf("oversized DSP expert scratch rejected rc=0x%x\n",rc);
    return (uint32_t)rc != 0x8000040eu; /* DSP AEE_EBADPARM includes the Hexagon error offset. */
}

static uint32_t seed = 0x9a3df101;
static uint16_t sample(void) {
    seed = seed * 1664525u + 1013904223u;
    _Float16 f = (_Float16)(((int)(seed >> 22) - 511) / 383.0f);
    uint16_t bits;
    memcpy(&bits, &f, 2);
    return bits;
}
static float unpack(uint16_t bits) {
    _Float16 f;
    memcpy(&f, &bits, 2);
    return (float)f;
}
static int matrix(qx_hmx *session, unsigned m, unsigned n, unsigned k) {
    uint16_t *a = malloc(2ull*m*k), *b = malloc(2ull*n*k);
    float *out = malloc(4ull*m*n);
    if (!a || !b || !out) exit(2);
    for (size_t i = 0; i < (size_t)m*k; ++i) a[i] = sample();
    for (size_t i = 0; i < (size_t)n*k; ++i) b[i] = sample();
    if (k >= 65) { /* Exact cancellation across two K tiles, with a nonzero tail. */
        for (unsigned j = 0; j < n; ++j)
            for (unsigned t = 0; t < 32; ++t) b[j*k+32+t] = b[j*k+t] ^ 0x8000;
        for (unsigned i = 0; i < m; ++i) memcpy(a+i*k+32, a+i*k, 64);
    }
    int rc = qx_hmx_matmul(session, m, n, k, a, b, out);
    if (!rc) {
        double err = 0, norm = 0;
        for (unsigned i = 0; i < m; ++i) for (unsigned j = 0; j < n; ++j) {
            double dot = 0;
            for (unsigned t = 0; t < k; ++t) dot += (double)unpack(a[i*k+t])*unpack(b[j*k+t]);
            double delta = (double)out[i*n+j]-dot;
            err += delta*delta;
            norm += dot*dot;
        }
        double rel = sqrt(err/norm);
        printf("matmul m=%u n=%u k=%u rel_l2=%.9g\n", m,n,k,rel);
        rc = !(rel < 0.002);
    }
    free(a); free(b); free(out);
    return rc;
}
/* Exact selector columns cover repeated tiles, a signed K tail and a partial M panel. */
static int panel_reuse(qx_hmx *session) {
    enum { m=35,n=67,k=97 };
    uint16_t a[m*k],b[n*k];
    float out[m*n];
    memset(b,0,sizeof(b));
    for (unsigned i=0;i<m*k;++i) a[i]=sample();
    for (unsigned j=0;j<n;++j) b[j*k+(j*31)%k]=(j&1) ? 0xbc00 : 0x3c00;
    int rc=qx_hmx_matmul(session,m,n,k,a,b,out);
    if (rc) return rc;
    for (unsigned i=0;i<m;++i) for (unsigned j=0;j<n;++j) {
        float expected=unpack(a[i*k+(j*31)%k])*((j&1) ? -1 : 1);
        if (out[i*n+j]!=expected) return 1;
    }
    puts("activation panel tiles and tails exact");
    return 0;
}
static int load(const char *path, void *data, size_t bytes) {
    FILE *f = fopen(path,"rb");
    if (!f) return 1;
    int bad = fread(data,1,bytes,f) != bytes || fgetc(f) != EOF || ferror(f);
    return fclose(f) != 0 || bad;
}
/* Real expert files contain x, gate, up, down (binary16) and expected output (float32). */
static int expert(qx_hmx *session, char **paths) {
    const unsigned h = 2048, f = 512;
    struct stat input;
    if (stat(paths[0],&input) || input.st_size <= 0 || input.st_size % (2*h) ||
        input.st_size > 32*2*h) return 1;
    unsigned m = (unsigned)input.st_size/(2*h);
    uint16_t *x = malloc(2*m*h), *gate = malloc(2*h*f), *up = malloc(2*h*f), *down = malloc(2*h*f);
    float *out = malloc(4*m*h), *ref = malloc(4*m*h);
    if (!x || !gate || !up || !down || !out || !ref) exit(2);
    int rc = load(paths[0],x,2*m*h) || load(paths[1],gate,2*h*f) || load(paths[2],up,2*h*f) ||
             load(paths[3],down,2*h*f) || load(paths[4],ref,4*m*h);
    if (!rc) rc = qx_hmx_expert(session,m,h,f,x,gate,up,down,out);
    if (!rc) {
        double err = 0, norm = 0;
        for (unsigned j=0; j<m*h; ++j) {
            double delta = out[j]-ref[j];
            err += delta*delta;
            norm += (double)ref[j]*ref[j];
        }
        double rel = sqrt(err/norm);
        printf("expert m=%u hidden=%u intermediate=%u rel_l2=%.9g\n", m, h, f, rel);
        rc = !(rel < 0.002);
    }
    free(x); free(gate); free(up); free(down); free(out); free(ref);
    return rc;
}
int main(int argc, char **argv) {
    if (argc != 1 && argc != 6) return 2;
    qx_hmx *session = NULL;
    int rc = qx_hmx_open(&session);
    if (rc) return fprintf(stderr,"open cDSP failed 0x%x\n", rc), 1;
    if (argc == 6) rc = expert(session,argv+1);
    else {
        unsigned char invalid = 0;
        if (!qx_hmx_open(&session)) rc = 1;
        if (!qx_hmx_command(session,0,&invalid,QX_HMX_SLOT_BYTES+1,&invalid,1)) rc = 1;
        if (!qx_hmx_command(session,1,&invalid,1,&invalid,1)) rc = 1;
        if (!qx_hmx_command(session,0xdead,&invalid,1,&invalid,1)) rc = 1;
        if (!rc) rc = reject_oversized_expert(session);
        if (!rc) rc = qx_hmx_reset(session);
        if (!rc) rc = qx_hmx_reset(session);
        if (!rc) rc = panel_reuse(session);
        if (!rc) rc = matrix(session,32,32,32);
        if (!rc) rc = matrix(session,1,65,65);
        if (!rc) rc = matrix(session,35,47,83);
        if (!rc) rc = matrix(session,1,2050,2048);
        for (unsigned i=0; !rc && i<24; ++i) rc = matrix(session,1,19,45);
    }
    qx_hmx_stats stats;
    if (!rc) rc = qx_hmx_get_stats(session,&stats);
    if (!rc) {
        printf("commands=%llu hmx_tiles=%llu input_bytes=%llu output_bytes=%llu dsp_time_us=%llu slots=2 slot_bytes=%u mapped_slots=%u\n",
               (unsigned long long)stats.commands,(unsigned long long)stats.hmx_tiles,
               (unsigned long long)stats.input_bytes,(unsigned long long)stats.output_bytes,
               (unsigned long long)stats.dsp_time_us,stats.slot_bytes,stats.mapped_slots);
        if (!stats.hmx_tiles || !stats.dsp_time_us) rc = 1;
    }
    if (!rc) rc = qx_hmx_reset(session);
    if (!rc) rc = qx_hmx_get_stats(session,&stats);
    if (!rc && (stats.commands || stats.hmx_tiles || stats.input_bytes || stats.output_bytes || stats.dsp_time_us)) rc = 1;
    int close_rc = argc==1 ? check_close_retry(&session) : qx_hmx_close(&session);
    if (!rc && !close_rc && argc==1) rc=check_partial_open();
    if (qx_hmx_close(&session)) return 1;
    if (rc || close_rc) return fprintf(stderr,"hardware check failed 0x%x close 0x%x\n",rc,close_rc), 1;
    puts("QX_HMX_PASS");
    return 0;
}
