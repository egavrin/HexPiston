int qx_model_mtp_enable(qx_model *m) {
    if (!m || m->failed || m->mtp || m->position) return -1;
    int rc=rpc(m,QG_MTP_ENABLE,(qg_request){0},0,NULL,0);
    if (rc) m->failed=1; else m->mtp=1;
    return rc;
}
static int draft_cell(qx_model *m,uint32_t token,unsigned cell,int chain,uint32_t *pick) {
    const qx_tensor *emb=m->embedding;
    if (token>=emb->dims[1]) return -1;
    TRY(compact_read(m,m->trunk,emb,(uint64_t)token*emb->row_bytes,0,payload(m),emb->row_bytes));
    m->layer=40;m->count=1;
    TRY(rpc(m,QG_MTP_CELL,(qg_request){.id=token,.start=cell,.flag=chain},emb->row_bytes,NULL,0));
    const part norms[]={{"nextn.enorm.weight",1,QG_H},{"nextn.hnorm.weight",1,QG_X}};
    TRY(parameters(m,QG_MTP_NORM,norms,2,0,NULL,0));
    TRY(projection(m,"nextn.eh_proj.weight",0,QKV,RESULT,QG_H,2*QG_H));
    TRY(rpc(m,QG_MTP_MERGE,(qg_request){0},0,NULL,0));
    TRY(mixer(m,"hc_attn",0));
    TRY(sparse_attention(m,!pick));
    if (pick) {
        TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
        TRY(mixer(m,"hc_ffn",0));
        TRY(mixture(m));
        TRY(rpc(m,QG_INJECT,(qg_request){0},0,NULL,0));
        TRY(mixer(m,"nextn.hc_head",1));
        const qx_tensor *head=tensor(m,"output.weight",1);
        if (!head || head->rank!=2 || head->dims[0]!=QG_H || head->dims[1]!=QG_VOCAB) return -1;
        TRY(compact_matrix(m,head,MIXED,RESULT,QG_VOCAB,QG_H,1,1));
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
static unsigned lookup_drafts(const uint32_t *ids,unsigned base,unsigned drafts,int stop,uint32_t *inputs) {
    enum { NGRAM=4, LOOKBACK=256 };
    if (base<NGRAM+drafts) return 0;
    /* shortcut: Search the last 256 committed IDs. Increase only if device traces show missed matches. */
    unsigned first=base>LOOKBACK?base-LOOKBACK:0;
    for (unsigned end=base-drafts;end>=first+NGRAM;--end) {
        if (ids[end-1]!=inputs[0] || memcmp(ids+end-NGRAM,ids+base-(NGRAM-1),(NGRAM-1)*sizeof(*ids))) continue;
        for (unsigned i=0;i<drafts;++i) {
            inputs[i+1]=ids[end+i];
            if (stop && model_stop(inputs[i+1])) return i+1;
        }
        return drafts;
    }
    return 0;
}

static int mtp_round(qx_model *m,uint32_t anchor,unsigned drafts,int stop,uint32_t out[5],unsigned *emitted) {
    uint64_t round_start=m->rpc_count,round_matrix_start=m->matrix_rpc_count;
    unsigned base=m->position,catchup_start=m->draft_pos;
    int resident=m->epoch!=0;
    uint32_t inputs[5]={anchor};
    unsigned copied=resident?lookup_drafts(m->mtp_ids,base,drafts,stop,inputs):0;
    unsigned n=1+copied;
    uint64_t draft_start=round_start,catchup_matrix_rpc=0;
    double catchup_seconds=0;
    if (!copied) {
        double catchup_start_time=now();
        while (m->draft_pos+1<base) {
            TRY(draft_cell(m,m->mtp_ids[m->draft_pos+1],m->draft_pos,0,NULL));
            ++m->draft_pos;
        }
        catchup_seconds=now()-catchup_start_time;
        draft_start=m->rpc_count;
        catchup_matrix_rpc=m->matrix_rpc_count-round_matrix_start;
        TRY(rpc(m,QG_MTP_MARK,(qg_request){0},0,NULL,0));
        while (n<=drafts) {
            TRY(draft_cell(m,inputs[n-1],m->draft_pos+n-1,n>1,inputs+n));
            ++n;
            if (stop && model_stop(inputs[n-1])) break;
        }
        TRY(rpc(m,QG_MTP_REWIND,(qg_request){0},0,NULL,0));
        ++m->draft_pos;
    }
    unsigned catchup_cells=m->draft_pos-catchup_start-(copied?0:1);
    uint64_t verify_start=m->rpc_count,verify_matrix_start=m->matrix_rpc_count;
    TRY(rpc(m,QG_VERIFY_MARK,(qg_request){.rows=n},0,NULL,0));
    uint32_t picks[5];
    int can_commit_prefix=0;
    if (resident) TRY(resident_plan(m,QG_VERIFY_START,inputs,n,picks,&can_commit_prefix));
    else {
        m->verifying=1;m->next=picks;
        int rc=qx_model_forward(m,inputs,n,NULL,NULL,NULL);
        m->next=NULL;m->verifying=0;if (rc) return rc;
    }
    unsigned used=verified_prefix(inputs,picks,n,stop);
    if (used==n) TRY(rpc(m,QG_VERIFY_COMMIT,(qg_request){0},0,NULL,0));
    uint64_t replay_start=m->rpc_count,replay_matrix_start=m->matrix_rpc_count;
    double prefix_seconds=0;
    unsigned prefix_rows=0,replay_rows=0;
    if (used<n && can_commit_prefix) {
        double start=now();
        qg_request p={.layer=m->epoch,.start=base,.rows=used};
        TRY(rpc(m,QG_VERIFY_PREFIX_COMMIT,p,0,NULL,0));
        prefix_seconds=now()-start;
        prefix_rows=used;
    } else if (used<n) {
        replay_rows=used;
        TRY(rpc(m,QG_VERIFY_REWIND,(qg_request){0},0,NULL,0));
        if (resident) TRY(resident_plan(m,QG_REPLAY_START,inputs,used,NULL,NULL));
        else {
            m->position=base;
            TRY(qx_model_forward(m,inputs,used,NULL,NULL,NULL));
        }
    }
    if (resident) {
        memcpy(m->mtp_ids+base,inputs,used*sizeof(*inputs));
        m->position=base+used;
        if (n==QX_OPPO_MTP_WIDTH+1 && used==1 && (!stop || !model_stop(picks[0])))
            m->mtp_target_only_at=m->position;
    }
    memcpy(out,picks,used*sizeof(*out));
    fprintf(stderr,"mtp_round base=%u draft=%u verified=%u accepted_draft=%u emitted=%u replay_rows=%u"
            " resident_verify=%d catchup_rpc=%llu draft_rpc=%llu verify_rpc=%llu replay_rpc=%llu"
            " verify_target_matrix_rpc=%llu replay_target_matrix_rpc=%llu"
            " rejected_rows=%u prefix_commit_rows=%u prefix_commit_rpc=%d prefix_commit_us=%.0f"
            " draft_source=%s catchup_cells=%u catchup_matrix_rpc=%llu catchup_us=%.0f\n",
            base,n-1,n,(used<n && inputs[used]==picks[used-1])?used:used-1,used,replay_rows,resident,
            (unsigned long long)(draft_start-round_start),(unsigned long long)(verify_start-draft_start),
            (unsigned long long)(replay_start-verify_start),(unsigned long long)(replay_rows?m->rpc_count-replay_start:0),
            (unsigned long long)(replay_matrix_start-verify_matrix_start),
            (unsigned long long)(m->matrix_rpc_count-replay_matrix_start),n-used,prefix_rows,prefix_rows!=0,1e6*prefix_seconds,
            copied?"copy":"embedded",catchup_cells,(unsigned long long)catchup_matrix_rpc,
            catchup_cells?1e6*catchup_seconds:0);
    *emitted=used;return 0;
}
int qx_model_mtp_step(qx_model *m,uint32_t anchor,unsigned width,unsigned remaining,int stop_at_eos,
                      uint32_t out[5],unsigned *emitted) {
    if (width!=QX_OPPO_MTP_WIDTH) return -1;
    if (!m || m->failed || !m->mtp || !m->position || m->position>=m->context ||
        !remaining || anchor>=QG_VOCAB || !out || !emitted) return -1;
    *emitted=0;
    unsigned n=m->context-m->position;
    if (n>remaining) n=remaining;
    if (n>width+1) n=width+1;
    unsigned base=m->position;
    // shortcut: always one target row. On the OPPO a 3-row verify costs 2.6 single rows and a round
    // yields 2.1 tokens, so the draft loses (0.46 against 0.65 tok/s). Restore
    // `&& m->mtp_target_only_at==base` when extra verify rows are nearly free.
    int target_only=n>1;
    if (n==1 || target_only) {
        TRY(qx_model_predict(m,&anchor,1,NULL,out));
        if (target_only) fprintf(stderr,"mtp_adaptive target_only base=%u\n",base);
        *emitted=1;return 0;
    }
    int rc=mtp_round(m,anchor,n-1,stop_at_eos,out,emitted);
    if (rc) m->failed=1;
    return rc;
}
