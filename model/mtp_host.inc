int qx_model_mtp_enable(qx_model *m) {
    if (!m || m->failed || m->mtp || m->position || !compact_enabled(m) || m->first || m->last!=39) return -1;
    int rc=rpc(m,QG_MTP_ENABLE,(qg_request){0},0,NULL,0);
    if (rc) m->failed=1; else m->mtp=1;
    return rc;
}
static int draft_cell(qx_model *m,uint32_t token,unsigned cell,int chain,uint32_t *pick) {
    const qx_tensor *emb=m->embedding;
#ifndef QX_OPPO_PRODUCTION
    if (!emb || emb->type!=30 || emb->row_bytes!=2*QG_H) return -1;
#endif
    if (token>=emb->dims[1]) return -1;
    TRY(compact_read(m,m->trunk,emb,(uint64_t)token*emb->row_bytes,0,payload(m),emb->row_bytes));
    m->layer=40;m->count=1;
    TRY(rpc(m,QG_MTP_CELL,(qg_request){.id=token,.start=cell,.flag=chain},emb->row_bytes,NULL,0));
    const part norms[]={{"nextn.enorm.weight",1,QG_H},{"nextn.hnorm.weight",1,QG_X}};
    TRY(parameters(m,QG_MTP_NORM,norms,2,0,NULL,0));
    TRY(projection(m,"nextn.eh_proj.weight",0,QKV,RESULT,QG_H,2*QG_H,NULL));
    TRY(rpc(m,QG_MTP_MERGE,(qg_request){0},0,NULL,0));
    TRY(mixer(m,"hc_attn",0));
    TRY(sparse_attention(m));
    if (pick) {
        TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
        TRY(mixer(m,"hc_ffn",0));
        TRY(mixture(m));
        TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
        TRY(mixer(m,"nextn.hc_head",1));
        m->next=pick;
        int rc=projection(m,"output.weight",1,MIXED,RESULT,QG_VOCAB,QG_H,NULL);
        m->next=NULL;if (rc) return rc;
        TRY(rpc(m,QG_ARGMAX,(qg_request){0},0,pick,sizeof(*pick)));
    }
    return rpc(m,QG_MTP_END,(qg_request){.flag=pick && !chain},0,NULL,0);
}
static int model_stop(uint32_t token) { return token==QG_EOS || token==248046; }
static unsigned verified_prefix(const uint32_t *inputs,const uint32_t *target,unsigned n,int stop) {
    unsigned used=1;
    while (used<n && (!stop || !model_stop(target[used-1])) && target[used-1]==inputs[used]) ++used;
    return used;
}
static int mtp_round(qx_model *m,uint32_t anchor,unsigned drafts,int stop,uint32_t out[5],unsigned *emitted) {
    unsigned base=m->position;
    while (m->draft_pos+1<base) {
        TRY(draft_cell(m,m->mtp_ids[m->draft_pos+1],m->draft_pos,0,NULL));
        ++m->draft_pos;
    }
    TRY(rpc(m,QG_MTP_MARK,(qg_request){0},0,NULL,0));
    uint32_t inputs[5]={anchor};
    unsigned n=1;
    while (n<=drafts) {
        TRY(draft_cell(m,inputs[n-1],m->draft_pos+n-1,n>1,inputs+n));
        ++n;
        if (stop && model_stop(inputs[n-1])) break;
    }
    TRY(rpc(m,QG_MTP_REWIND,(qg_request){0},0,NULL,0));
    ++m->draft_pos;
    TRY(rpc(m,QG_VERIFY_MARK,(qg_request){.rows=n},0,NULL,0));
    m->verifying=1;m->next=out;
    int rc=qx_model_forward(m,inputs,n,NULL,NULL,NULL);
    m->next=NULL;m->verifying=0;if (rc) return rc;
    unsigned used=verified_prefix(inputs,out,n,stop);
    TRY(rpc(m,used==n?QG_VERIFY_COMMIT:QG_VERIFY_REWIND,(qg_request){0},0,NULL,0));
    if (used<n) {
        m->position=base;
        TRY(qx_model_forward(m,inputs,used,NULL,NULL,NULL));
    }
    fprintf(stderr,"mtp_round base=%u draft=%u verified=%u accepted_draft=%u emitted=%u replay_rows=%u\n",
            base,n-1,n,(used<n && inputs[used]==out[used-1])?used:used-1,used,used<n?used:0);
    *emitted=used;return 0;
}
int qx_model_mtp_step(qx_model *m,uint32_t anchor,unsigned width,unsigned remaining,int stop_at_eos,
                      uint32_t out[5],unsigned *emitted) {
#ifdef QX_OPPO_PRODUCTION
    if (width!=QX_OPPO_MTP_WIDTH) return -1;
#else
    if (width<2 || width>4) return -1;
#endif
    if (!m || m->failed || !m->mtp || !m->position || m->position>=m->context ||
        !remaining || anchor>=QG_VOCAB || !out || !emitted || tracing(m)) return -1;
    *emitted=0;
    unsigned n=m->context-m->position;
    if (n>remaining) n=remaining;
    if (n>width+1) n=width+1;
    if (n==1) {
        TRY(qx_model_predict(m,&anchor,1,NULL,out));
        *emitted=1;return 0;
    }
    int rc=mtp_round(m,anchor,n-1,stop_at_eos,out,emitted);
    if (rc) m->failed=1;
    return rc;
}
