/* Exercise the group selection used by the production QSA operation. */
#include "../../model/graph_dsp.c"
#include <stdio.h>

static int selection(unsigned full) {
    float query[512]={0};
    float index[514*128]={0};
    ranked_group groups[514];
    uint8_t keep[514];
    for (unsigned h=0;h<4;++h) query[h*128+100]=1;
    for (unsigned b=0;b<full;++b) index[b*128+100]=(float)(b+1)/1024;
    qsa_keep_groups(query,index,full,groups,keep);
    for (unsigned b=0;b<full;++b) {
        unsigned expected=full<=512 || b>=full-512;
        if (keep[b]!=expected) {
            fprintf(stderr,"full=%u group=%u expected=%u got=%u\n",full,b,expected,keep[b]);
            return 1;
        }
    }
    return 0;
}
int main(void) {
    if (selection(0) || selection(512) || selection(513) || selection(514)) return 1;
    puts("PASS exact QSA selection at 0, 512, 513, and 514 complete groups");
    return 0;
}
