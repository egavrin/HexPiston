/* Full resident driver, scripted device. A draft can never commit its
   mismatching suffix, and the clock and state advance only by verified IDs. */
#define qx_weights_raw target_embedding_read
#define main decode_calls_main
#include "../model/decode-calls.c"
#undef main
#undef qx_weights_raw

static unsigned requested,trim,width,expected_used,commit_count,rewind_count,replay_count,primed,rounds;
static unsigned history,conflict;
static int prefix,eos,inject_error,decline,full_head,short_reply;
static uint32_t expected_mask;
static uint32_t input[25],answer[25];
static const qx_tensor embedding={.type=8,.dims={QG_H,QG_VOCAB},.rank=2,.row_bytes=2176};
int target_embedding_read(const qx_weights *file,const qx_tensor *tensor,uint64_t off,void *out,size_t size) {
    assert(!file && tensor==&embedding && size==2176 && !(off%2176));
    memset(out,0,size);return 0;
}
int qx_df_select(const qx_df_pack *pack,uint32_t anchor,const qx_df_candidates *rows,unsigned n,uint32_t *path,unsigned *verify) {
    assert(pack && anchor==input[0] && n+1==requested);
    assert(verify); *verify=trim?trim:width;
    for (unsigned j=0;j<n;++j) { assert(rows[j].ids[0]==input[j+1]);path[j]=rows[j].ids[0]; }
    if (history && !conflict) path[n-1]=777;  // Check the verifier gets the copied suffix.
    return 0;
}
static int step(uint32_t op,const void *in,size_t ni,void *out,size_t no) {
    const qg_request *p=in;
    const uint32_t *data=(const uint32_t *)(p+1);
    size_t bytes=ni-sizeof(*p);
    if (op==QG_DF_PROJECT) {
        assert(!bytes && !no && p->start==primed && p->rows && p->rows<=256);
        primed+=p->rows;
        assert(primed<=current->position);
        return 0;
    }
    if (op==QG_DF_DRAFT) {
        assert(p->start==current->position && primed==p->start && p->rows==requested);
        assert(p->flag==expected_mask && p->rows<=6);
        assert(no==sizeof(qg_df_reply) && bytes==2*QG_EMBED_BYTES);
        qg_df_reply *reply=out;memset(reply,0,sizeof(*reply));
        if (!decline) {
            reply->count=requested-1;
            for (unsigned i=0;i<requested-1;++i) reply->row[i].ids[0]=input[i+1];
        }
        ++rounds;return 0;
    }
    if (op==QG_VERIFY_MARK) { assert(width>1 && p->rows==width && !no && !bytes);return 0; }
    if (op==QG_DECODE_START || op==QG_VERIFY_START || op==QG_REPLAY_START) {
        assert(p->start==current->position && p->layer==1 && no==sizeof(qg_reply));
        unsigned rows=op==QG_DECODE_START?1:op==QG_REPLAY_START?expected_used:width;
        if (op==QG_DECODE_START) { assert((width==1 || decline) && !bytes && p->id==input[0]); }
        else {
            assert(p->rows==rows && bytes==rows*(4+QG_EMBED_BYTES));
            assert(!memcmp(data,input,rows*4));
        }
        if (inject_error) return -41;
        qg_reply *r=out;
        *r=(qg_reply){.kind=QG_DONE,.count=op==QG_REPLAY_START?0:rows};
        if (op==QG_VERIFY_START && short_reply) {
            /* A partial reply is safe only when its last scored row
               explicitly disproves the next proposal. */
            r->count=short_reply==1?expected_used:short_reply==2?0:expected_used-1;
        }
        if (op==QG_REPLAY_START) ++replay_count;
        memcpy(r->value,answer,4*r->count);
        r->value[r->count+2*QG_TIME_COUNT]=40*9;
        if (prefix) r->value[QG_VERIFY_CAPABILITIES]=QG_VERIFY_CAN_COMMIT_PREFIX;
        return 0;
    }
    assert(!bytes && !no);
    if (op==QG_VERIFY_COMMIT) { assert(expected_used==width); ++commit_count; }
    else if (op==QG_VERIFY_PREFIX_COMMIT) {
        assert(prefix && expected_used<width && p->rows==expected_used && p->start==current->position);
        assert(!p->flag);
        ++commit_count;
    } else { assert(op==QG_VERIFY_REWIND && !prefix);++rewind_count; }
    return 0;
}
static void check(unsigned n,unsigned accepted,unsigned remaining,unsigned position) {
    requested=n; width=trim && (!history || conflict)?trim:n; expected_used=accepted;
    commit_count=rewind_count=replay_count=rounds=primed=0;
    qx_model *m=open_model();
    m->context=QG_CONTEXT;m->position=position;m->df=(void *)m;m->embedding=&embedding;
    for (unsigned i=0;i<25;++i) { input[i]=100+i;answer[i]=101+i; }
    // Include the anchor and last 95 inputs. Do not feed rejected suffix IDs
    // to the next draft. Always retain low token IDs and the short final band.
    input[0]=27*8192+3;
    expected_mask=0x400000ffu|(1u<<27)|(1u<<13);
    m->draft_ids[position-1]=13*8192;
    if (position>=96) {
        m->draft_ids[position-95]=18*8192+8191;
        m->draft_ids[position-96]=11*8192;
        expected_mask|=1u<<18;
    }
    if (full_head) {
        /* Visiting every band is a full draft scan, even with a shortlist. */
        for (unsigned i=0;i<QG_DF_BANDS;++i) m->draft_ids[position-1-i]=i*QG_DF_BAND;
        expected_mask=(1u<<QG_DF_BANDS)-1;
        assert(qg_df_head_rows(expected_mask)==QG_VOCAB && qg_df_head_rows(0)==QG_VOCAB);
    }
    answer[accepted-1]=eos?QG_EOS:701;
    if (eos) input[accepted]=QG_EOS;
    if (history) {
        memcpy(m->draft_ids,m->draft_ids+position-history+1,(history-1)*4);
        memcpy(m->draft_ids+history-1,input,n*4);
        if (conflict) ++m->draft_ids[history-1+conflict];
    }
    unsigned got=0;uint32_t result[QX_DF_VERIFY+1]={0}; result[QX_DF_VERIFY]=0xbabefa11;
    int rc=qx_model_dflash_step(m,input[0],remaining,eos,result,&got);
    assert(result[QX_DF_VERIFY]==0xbabefa11);
    if (inject_error || short_reply>1) assert(rc && m->failed && !got && m->position==position);
    else {
        assert(!rc && got==accepted && !memcmp(answer,result,4*got));
        assert(m->position==position+accepted);
        assert(!memcmp(m->draft_ids+position,input,accepted*sizeof(*input)));
        if (position+accepted<QG_CONTEXT) assert(!m->draft_ids[position+accepted]);
        assert(rounds==(n>1 && history<12));
        if (history) assert(primed==position);
        assert(commit_count==(width>1 && !decline && (accepted==width || prefix)));
        assert(rewind_count==(n>1 && !decline && accepted<width && !prefix));
        assert(replay_count==rewind_count);
    }
    close_model(m);
}
int main(void) {
    command_script=step;
    assert(QX_DF_VERIFY==24);
    assert(QG_VERIFY_LOGITS>QX_DF_VERIFY+2*QG_TIME_COUNT);
    assert(QG_VERIFY_CAPABILITIES>QG_VERIFY_LOGITS && QG_VERIFY_CAPABILITIES<QG_REPLY_WORDS);
    assert(QG_PREDICT_MAX==36 && QG_RESUME_REFS==44);
    for (prefix=0;prefix<=1;++prefix)
        for (unsigned width=2;width<=6;++width)
            for (unsigned used=1;used<=width;++used) check(width,used,width,617);
    // Shortening a six-row draft must shrink MARK, VERIFY, and the full
    // commit threshold. Cover a mismatch at every retained position.
    for (prefix=0;prefix<=1;++prefix)
        for (trim=2;trim<6;++trim)
            for (unsigned used=1;used<=trim;++used) check(6,used,6,617);
    // A low-confidence first draft still went through PROJECT and DRAFT.
    // Only the anchor enters the normal target, even on the last two slots.
    trim=1;
    for (unsigned n=2;n<=6;++n) check(n,1,n,617);
    check(2,1,8,QG_CONTEXT-2);
    eos=1;check(6,1,8,120);eos=0;
    inject_error=1;check(6,1,8,120);inject_error=0;
    trim=0;
    short_reply=1;
    for (prefix=0;prefix<=1;++prefix)
        for (unsigned used=1;used<=6;++used) check(6,used,6,617);
    short_reply=2;check(6,3,6,617);
    short_reply=3;check(6,3,6,617);
    short_reply=0;
    prefix=1;eos=1;check(6,2,9,10);eos=0;
    check(1,1,1,500); check(2,1,20,4094); check(1,1,20,4095);
    full_head=1;check(6,2,10,2048);full_head=0;
    decline=1;check(6,1,22,15);decline=0;
    // The earliest possible match is far outside the draft head's last 96 IDs.
    for (unsigned left=7;left<=18;++left) check(6,6,left,617);
    history=12;
    check(6,4,24,617);
    history=24;
    for (prefix=0;prefix<=1;++prefix) for (unsigned n=7;n<=24;++n) {
        for (unsigned used=1;used<=n;++used) check(n,used,n,617);
        check(n,n,31,QG_CONTEXT-n);
    }
    check(24,24,63,617);
    eos=1;check(24,4,28,617);eos=0;
    history=12;
    check(6,6,6,617); check(2,2,9,QG_CONTEXT-2);
    prefix=0;check(6,3,6,617);
    prefix=1;eos=1;check(6,2,6,617);eos=0;
    history=6;trim=1;check(6,5,6,617);
    conflict=1;check(6,1,6,617);
    trim=3;conflict=2;check(6,3,6,617);
    conflict=0;check(6,4,6,617);
    history=trim=0;
    inject_error=1;check(6,3,6,57);
    puts("PASS strict target verification: all prefixes, replay, EOS, budgets, missing head, failed target");
}
