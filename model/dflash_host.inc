/* No block-40 weights, catch-up cells or anchors. */
static int model_stop(uint32_t token) { return token==QG_EOS || token==248046; }
static unsigned verified_prefix(const uint32_t *inputs,const uint32_t *target,unsigned n,int stop) {
    unsigned used=1;
    while (used<n && (!stop || !model_stop(target[used-1])) && target[used-1]==inputs[used]) ++used;
    return used;
}
static int df_map(qx_model *m,const qx_df_pack *pack) {
    for (unsigned i=0;i<QX_DF_SECTIONS;++i) {
        const uint8_t *data=qx_df_section(pack,i);
        unsigned bytes=i?qx_df_layer_bytes(pack):QX_DF_GLOBAL_BYTES;
        if (!data) return -1;
        qx_hmx_bank **w=m->df_windows+i;
        TRY(qx_hmx_bank_open(m->hmx,bytes+QG_WINDOW_TAIL,w));
        void *dst=NULL;
        TRY(qx_hmx_bank_begin(*w,&dst));
        memcpy(dst,data,bytes);
        TRY(qx_hmx_bank_publish(*w,bytes));
        qx_bank_span span;
        TRY(qx_hmx_bank_slice(*w,0,bytes,&span));
        memcpy(payload(m),&span,sizeof(span));
        TRY(rpc(m,QG_DF_WINDOW,(qg_request){.id=i},sizeof(span),NULL,0));
        ++m->stats.weight_maps_live;
        m->stats.compact_mapped_bytes+=bytes;
        m->stats.mapped_live_bytes+=4096+((bytes+QG_WINDOW_TAIL+4095)&~4095u);
        if (m->stats.weight_maps_live>m->stats.weight_maps_peak) m->stats.weight_maps_peak=m->stats.weight_maps_live;
        if (m->stats.mapped_live_bytes>m->stats.mapped_peak_bytes) m->stats.mapped_peak_bytes=m->stats.mapped_live_bytes;
    }
    return 0;
}
int qx_model_dflash_enable(qx_model *m,const qx_df_pack *pack) {
    if (!m || !pack || m->failed || m->df || m->fixed_prepared || m->position || m->epoch) return -1;
    int rc=df_map(m,pack);
    if (rc) m->failed=1;
    else m->df=pack;
    return rc;
}
static int df_project_committed(qx_model *m) {
    while (m->df_pos<m->position) {
        unsigned n=m->position-m->df_pos;
        if (n>256) n=256;
        qg_request p={.layer=m->epoch,.start=m->df_pos,.rows=n};
        TRY(rpc(m,QG_DF_PROJECT,p,0,NULL,0));
        m->df_pos+=n;
    }
    return 0;
}
static int df_one(qx_model *m,uint32_t anchor,uint32_t *out,unsigned *emitted) {
    TRY(qx_model_predict(m,&anchor,1,NULL,out));
    *emitted=1;
    return 0;
}
/* The lower 64K cover many frequent tokens. Add every 8K range touched
   by the last 96 inputs, including the anchor, plus the special tokens.
   This only changes proposed IDs. Verification still scores all 248320. */
static uint32_t df_head_mask(const qx_model *m,uint32_t anchor) {
    uint32_t mask=0xffu|(1u<<(QG_DF_BANDS-1))|(1u<<(anchor/QG_DF_BAND));
    unsigned first=m->position>95?m->position-95:0;
    for (unsigned i=first;i<m->position;++i) mask|=1u<<(m->draft_ids[i]/QG_DF_BAND);
    return mask;
}
/* Match the anchor plus preceding tokens against committed history. The
   continuation must fit before the cursor and agree with every known ID. */
static int df_complete(const qx_model *m,uint32_t *path,unsigned n,unsigned known,unsigned span) {
    const uint32_t *ids=m->draft_ids;
    unsigned past=span-1;
    if (m->position<past+n) return 0;
    for (unsigned i=m->position-n;i>=past;--i) {
        if (ids[i]!=path[0] || memcmp(ids+i,path,known*sizeof(*ids)) ||
            memcmp(ids+i-past,ids+m->position-past,past*sizeof(*ids))) continue;
        memcpy(path+known,ids+i+known,(n-known)*sizeof(*ids));
        return 1;
    }
    return 0;
}
static int df_propose(qx_model *m,uint32_t *inputs,unsigned n,unsigned *width,unsigned *vocab) {
    uint32_t anchor=inputs[0];
    TRY(read_embedding(m,anchor,payload(m)));
    TRY(read_embedding(m,QX_DF_MASK,(uint8_t *)payload(m)+QG_EMBED_BYTES));
    qg_df_reply draft;
    qg_request p={.layer=m->epoch,.start=m->position,.rows=n,.flag=df_head_mask(m,anchor)};
    TRY(rpc(m,QG_DF_DRAFT,p,2*QG_EMBED_BYTES,&draft,sizeof(draft)));
    if (!draft.count) {
        fprintf(stderr,"dflash_unavailable reason=head_not_resident pos=%u\n",m->position);
        m->df_disabled=1;
        return 0;
    }
    if (draft.count!=n-1) return -1;
    *vocab=qg_df_head_rows(p.flag);
    return qx_df_select(m->df,anchor,draft.row,n-1,inputs+1,width);
}
static int df_round(qx_model *m,uint32_t anchor,unsigned n,int stop,uint32_t *out,unsigned *emitted) {
    if (n==1 || m->df_disabled) return df_one(m,anchor,out,emitted);
    double start=now();
    unsigned base=m->position;
    TRY(df_project_committed(m));
    uint32_t inputs[QX_DF_VERIFY]={anchor},picks[QX_DF_VERIFY];
    /* A 24-token match permits a wide pass. With 12 matching tokens
       propose up to six. With six, require agreement with the draft. */
    int lookup=n>QX_DF_PROPOSE && df_complete(m,inputs,n,1,QX_DF_VERIFY);
    if (!lookup) {
        if (n>QX_DF_PROPOSE) n=QX_DF_PROPOSE;
        lookup=df_complete(m,inputs,n,1,2*QX_DF_PROPOSE);
    }
    unsigned width=n,vocab=0;
    if (!lookup) {
        TRY(df_propose(m,inputs,n,&width,&vocab));
        if (m->df_disabled) return df_one(m,anchor,out,emitted);
        if (!width || width>n) return -1;
        if (width<n && df_complete(m,inputs,n,width<2?2:width,QX_DF_PROPOSE)) {
            lookup=1;
            width=n;
        }
    }
    if (width==1) {
        /* DRAFT committed no KV or target state. A normal decode captures
           the anchor's features and leaves them ready for the next PROJECT. */
        double single=now();
        TRY(df_one(m,anchor,out,emitted));
        fprintf(stderr,"dflash_round base=%u proposed=0 verified=1 accepted_draft=0 emitted=1"
                " prefix_commit=0 replay_rows=0 draft_us=%.0f verify_us=%.0f commit_us=0"
                " draft_rows=%u draft_vocab=%u target_logits=%u anchor_only=1\n",
                base,1e6*(single-start),1e6*(now()-single),n,vocab,QG_VOCAB);
        return 0;
    }
    unsigned drafted=vocab?n:0;
    n=width;
    double verify=now();
    TRY(rpc(m,QG_VERIFY_MARK,(qg_request){.rows=n},0,NULL,0));
    int prefix=0;
    TRY(resident_plan(m,QG_VERIFY_START,inputs,n,picks,&prefix));
    unsigned used=verified_prefix(inputs,picks,n,stop);
    double commit=now();
    if (used==n) TRY(rpc(m,QG_VERIFY_COMMIT,(qg_request){0},0,NULL,0));
    else if (prefix) {
        qg_request p={.layer=m->epoch,.start=base,.rows=used};
        TRY(rpc(m,QG_VERIFY_PREFIX_COMMIT,p,0,NULL,0));
    } else {
        TRY(rpc(m,QG_VERIFY_REWIND,(qg_request){0},0,NULL,0));
        TRY(resident_plan(m,QG_REPLAY_START,inputs,used,NULL,NULL));
    }
    memcpy(m->draft_ids+base,inputs,used*sizeof(*inputs));
    m->position=base+used;
    memcpy(out,picks,used*sizeof(*out));
    *emitted=used;
    fprintf(stderr,"dflash_round base=%u proposed=%u verified=%u accepted_draft=%u emitted=%u"
            " prefix_commit=%u replay_rows=%u draft_us=%.0f verify_us=%.0f commit_us=%.0f draft_rows=%u draft_vocab=%u target_logits=%u lookup=%d\n",
            base,n-1,n,used-1,used,(unsigned)(used<n && prefix),used<n && !prefix?used:0,
            1e6*(verify-start),1e6*(commit-verify),1e6*(now()-commit),drafted,vocab,m->df_target_logits,lookup);
    return 0;
}
int qx_model_dflash_step(qx_model *m,uint32_t anchor,unsigned remaining,int stop_at_eos,
                         uint32_t out[QX_DF_VERIFY],unsigned *emitted) {
    if (!m || m->failed || !m->df || !m->epoch || !m->position || m->position>=m->context ||
        !remaining || anchor>=QG_VOCAB || !out || !emitted) return -1;
    *emitted=0;
    unsigned n=m->context-m->position;
    if (n>remaining) n=remaining;
    if (n>QX_DF_VERIFY) n=QX_DF_VERIFY;
    int rc=df_round(m,anchor,n,stop_at_eos,out,emitted);
    if (rc) m->failed=1;
    return rc;
}
