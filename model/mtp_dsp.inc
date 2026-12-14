static int mtp_save_anchor(graph *g,unsigned pos,const float *residual) {
    if (pos>=g->limit) return -1;
    if (g->df) return 0; /* Only the five mixed features are consumed. */
    unsigned page=pos/QG_CHUNK;
    if (!g->mtp->anchor[page]) {
        g->mtp->anchor[page]=graph_malloc(g,QG_CHUNK*QG_X*sizeof(float));
        if (!g->mtp->anchor[page]) return -2;
        ++g->mtp->anchor_pages; record_peak(g,0);
    }
    memcpy(g->mtp->anchor[page]+(pos%QG_CHUNK)*QG_X,residual,QG_X*4); return 0;
}

static int mtp_draft_attention(qx_dsp_context *ctx,graph *g,const qg_request *p,const float *w,size_t bytes,size_t no) {
    mtp_state *s=g->mtp;
    unsigned cell=g->indexed[40];
    if (!s || s->drafting!=3 || g->count!=1 || no || bytes!=768*4 || cell>=g->limit) return -1;
    if (p->flag==QG_QSA_APPEND) {
        if (s->marked || p->rows!=cell || cell+1>=g->pos) return -1;
        if (prepare_cache(g,40)) return -2;
        qsa_rotation rotation;
        qsa_angles(g,&rotation,cell);
        qsa_write_cache(g,g->attn+40,g->rows,cell,w,&rotation);
    } else {
        if (p->flag || p->rows) return -1;
        int rc=qsa(ctx,g,40,w);
        if (rc) return rc;
    }
    ++g->indexed[40];
    s->drafting=4;
    return 0;
}

static int mtp_prefix_available(const graph *g) {
    const mtp_prefix *prefix=g->mtp->prefix;
    return prefix && prefix->layers==(UINT64_C(1)<<40)-1;
}

/* Both buffers stay allocated for the life of the verifier. Mark makes
   the committed state read-only. Verification writes the other buffer
   directly, so a full commit needs no copy and a rewind just swaps back. */
static void mtp_swap_gdn(graph *g,unsigned layer) {
    delta_cache *tmp=g->delta[layer];
    g->delta[layer]=g->mtp->saved[layer];
    g->mtp->saved[layer]=tmp;
}

typedef struct { graph *g; unsigned used; } mtp_commit_job;

/* Replay just the accepted rank-one updates in token order. Accumulate
   a state row in registers across the whole prefix. The operand order
   matches gdn_recurrence_from_hvx, including the two separate products. */
static void mtp_commit_states(void *arg,unsigned index,unsigned workers) {
    const mtp_commit_job *job=arg;
    graph *g=job->g;
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
        const gdn_transition *step=g->mtp->prefix->gdn[mtp_gdn_index(l)].step;
        for (unsigned h=index;h<32;h+=workers) for (unsigned i=0;i<128;++i) {
            float *row=g->delta[l]->memory[h][i];
#ifdef QG_GDN_HVX
            HVX_Vector x[4];
            for (unsigned d=0;d<4;++d) x[d]=((HVX_Vector *)row)[d];
            for (unsigned j=0;j<job->used;++j) {
                HVX_Vector decay=gdn_float(step[j].decay[h]),key=gdn_float(step[j].key[h%16][i]);
                const HVX_UVector *v=(const HVX_UVector *)step[j].delta[h];
#pragma clang loop unroll(full)
                for (unsigned d=0;d<4;++d)
                    x[d]=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x[d],decay),Q6_Vsf_vmpy_VsfVsf(v[d],key));
            }
            for (unsigned d=0;d<4;++d) ((HVX_Vector *)row)[d]=x[d];
#else
            for (unsigned j=0;j<job->used;++j) {
                float decay=step[j].decay[h],key=step[j].key[h%16][i];
                for (unsigned d=0;d<128;++d) {
                    row[d]*=decay;
                    row[d]+=key*step[j].delta[h][d];
                }
            }
#endif
        }
    }
}

static void mtp_prefix_commit(qx_dsp_context *ctx,graph *g,unsigned used) {
    mtp_state *s=g->mtp;
    unsigned base=s->mark_pos;
    for (unsigned l=0;l<40;++l) {
        if (l%4==3) {
            /* The cursor hides rejected KV and completed index entries. */
            memcpy(g->attn[l].tail,s->prefix->qsa_tail[l/4][used-1],sizeof(g->attn[l].tail));
        } else {
            const mtp_gdn_prefix *saved=&s->prefix->gdn[mtp_gdn_index(l)];
            mtp_swap_gdn(g,l);
            for (unsigned j=used>4?used-4:0;j<used;++j) {
                unsigned slot=(base+j)%4;
                const float *src=j+4<s->verifying?saved->overwritten[j]:s->saved[l]->conv[slot];
                qx_copy_bytes(g->delta[l]->conv[slot],src,sizeof(g->delta[l]->conv[slot]));
            }
        }
        g->indexed[l]=base+used;
    }
    mtp_commit_job job={g,used};
#ifdef __hexagon__
    if (ctx) qx_workers_run(ctx,mtp_commit_states,&job);
    else mtp_commit_states(&job,0,1);
#else
    (void)ctx;
    mtp_commit_states(&job,0,1);
#endif
    for (unsigned j=used;j<s->verifying && j<used+9;++j) {
        unsigned p=(base+j)%9;
        const float *src=j<9?s->ple[p]:s->prefix->overwritten_ple[j-9];
        qx_copy_bytes(g->ple_history[p],src,sizeof(s->ple[p]));
    }
    memcpy(g->previous,s->previous,sizeof(g->previous));
    for (unsigned j=0;j<used;++j) advance_previous(g->previous,g->rows[j].token);
    /* QG_END saved the accepted residuals. The position hides rejected anchors. */
    g->pos=base+used;
    g->count=used;
    g->logit_rows=0;
}

static int mtp_command(qx_dsp_context *ctx,graph *g,unsigned op,const qg_request *p,const uint8_t *raw,size_t bytes,size_t no) {
    if (g->running || g->slab || no || (op!=QG_MTP_CELL && bytes)) return -1;
    mtp_state *s=g->mtp;
    if (op==QG_MTP_ENABLE) {
        if (s || g->active || g->pos || g->first || g->last!=39) return -1;
        s=g->mtp=calloc(1,sizeof(*s)); if (!s) return -2;
        if (!g->df && prepare_cache(g,40)) return -2;
        if (!g->ple_history) return -1;
        for (unsigned l=0;l<40;++l) if (l%4!=3) {
            if (!g->delta[l]) return -1;
            s->saved[l]=new_delta_cache(0); if (!s->saved[l]) return -2;
        }
        record_peak(g,0);return 0;
    }
    if (!s) return -1;
    if (op==QG_MTP_CELL) {
        unsigned cell=g->indexed[40];
        if (g->active || s->verifying || cell>=g->limit || p->start!=cell || p->flag>1 ||
            p->id>=QG_VOCAB || bytes!=2*QG_H ||
            (p->flag ? (!s->marked || cell<g->pos) : cell>=g->pos)) return -1;
        if (prepare_rows(g,4)) return -2;
        if (qx_dsp_decode_f32(30,raw,QG_H,g->rows[0].mixed)) return -1;
        if (!p->flag && !s->anchor[cell/QG_CHUNK]) return -1;
        memcpy(g->rows[0].hyper,p->flag?s->chain:s->anchor[cell/QG_CHUNK]+(cell%QG_CHUNK)*QG_X,QG_X*4);
        g->count=1;g->active=1;s->drafting=1;g->logit_rows=0;return 0;
    }
    if (op==QG_MTP_MERGE) {
        if (s->drafting!=2 || g->count!=4) return -1;
        for (unsigned c=0;c<4;++c) memcpy(g->rows[0].hyper+c*QG_H,g->rows[c].result,QG_H*4);
        g->count=1;s->drafting=3;return 0;
    }
    if (op==QG_MTP_END) {
        if (s->drafting!=4 || (s->marked && g->logit_rows!=QG_VOCAB)) return -1;
        if (p->flag) {
            /* The first draft cell consumes the committed anchor, even after rejection. */
            if (p->flag!=1 || !s->marked || g->indexed[40]!=g->pos || s->draft_mark+1!=g->pos) return -1;
            s->draft_mark=g->indexed[40];
            memcpy(s->draft_tail,g->attn[40].tail,sizeof(s->draft_tail));
        }
        if (s->marked) memcpy(s->chain,g->rows[0].hyper,QG_X*4);
        s->drafting=0;g->active=0;return 0;
    }
    if (g->active || s->drafting) return -1;
    if (op==QG_MTP_MARK) {
        if (s->marked || s->verifying || g->indexed[40]+1!=g->pos) return -1;
        s->draft_mark=g->indexed[40];memcpy(s->draft_tail,g->attn[40].tail,sizeof(s->draft_tail));s->marked=1;return 0;
    }
    if (op==QG_MTP_REWIND) {
        if (!s->marked) return -1;
        g->indexed[40]=s->draft_mark;memcpy(g->attn[40].tail,s->draft_tail,sizeof(s->draft_tail));s->marked=0;return 0;
    }
    if (op==QG_VERIFY_MARK) {
        const unsigned max_rows=g->df?QX_DF_VERIFY:QX_OPPO_MTP_WIDTH+1;
        if (s->marked || s->verifying || !p->rows || p->rows>max_rows || p->rows>g->limit-g->pos) return -1;
        s->head_rows=s->head_logits=0;
        s->mark_pos=g->pos;memcpy(s->previous,g->previous,sizeof(s->previous));
        for (unsigned l=0;l<40;++l) {
            if (l%4==3) memcpy(s->tails[l],g->attn[l].tail,sizeof(s->tails[l]));
            else {
                mtp_swap_gdn(g,l);
                /* The convolution ring is updated in place, unlike the
                   recurrent matrix which is fully produced by row zero. */
                qx_copy_bytes(g->delta[l]->conv,s->saved[l]->conv,sizeof(g->delta[l]->conv));
            }
        }
        qx_copy_bytes(s->ple,g->ple_history,sizeof(s->ple));s->verifying=p->rows;return 0;
    }
    if (!s->verifying || g->pos!=s->mark_pos+s->verifying) return -1;
    if (s->head_rows && s->head_rows<s->verifying &&
        (op==QG_VERIFY_COMMIT || (op==QG_VERIFY_PREFIX_COMMIT && p->rows>s->head_rows))) return -1;
    if (op==QG_VERIFY_PREFIX_COMMIT) {
        if (!s->resident_verified || !s->prefix || p->layer!=g->epoch ||
            p->start!=s->mark_pos || !p->rows || p->rows>=s->verifying) return -1;
        for (unsigned j=1;j<p->rows;++j)
            if (g->rows[j].token!=s->picks[j-1]) return -1;
        mtp_prefix_commit(ctx,g,p->rows);
    } else if (op==QG_VERIFY_REWIND) {
        if (s->resident_verified) s->replay_limit=s->verifying-1;
        g->pos=s->mark_pos;memcpy(g->previous,s->previous,sizeof(g->previous));
        for (unsigned l=0;l<40;++l) {
            g->indexed[l]=g->pos;
            if (l%4==3) memcpy(g->attn[l].tail,s->tails[l],sizeof(s->tails[l]));
            else mtp_swap_gdn(g,l);
        }
        qx_copy_bytes(g->ple_history,s->ple,sizeof(s->ple));
    } else if (op!=QG_VERIFY_COMMIT) return -1;
    mtp_release_prefix(g);
    s->verifying=s->resident_verified=0;return 0;
}

static int draft_head_batch(qx_dsp_context *ctx,graph *g,const qg_request *p,const uint8_t *data,size_t bytes,size_t no) {
    if (!g->mtp || g->mtp->drafting!=4 || !g->mtp->marked || g->mtp->verifying || g->count!=1 ||
        g->stage_lease.held || no || p->src || p->dst || p->cols || p->id || p->flag ||
        !p->rows || p->rows>QG_DRAFT_HEAD_WINDOWS || bytes!=p->rows*sizeof(uint32_t) ||
        p->start!=g->logit_rows || p->start>=QG_VOCAB || p->start%QG_HEAD_ROWS ||
        p->rows>(QG_VOCAB-1-p->start)/QG_HEAD_ROWS+1 ||
        p->layer>=QG_DENSE_KEYS || p->layer%256!=p->start/QG_HEAD_ROWS) return -1;

    uint32_t slots[QG_DRAFT_HEAD_WINDOWS];
    memcpy(slots,data,bytes);
    for (unsigned i=0;i<p->rows;++i) {
        unsigned start=p->start+i*QG_HEAD_ROWS, rows=QG_VOCAB-start;
        if (rows>QG_HEAD_ROWS) rows=QG_HEAD_ROWS;
        if (slots[i]>=g->window_records) return -1;
        const compact_bank *b=&g->bank[slots[i]];
        if (!b->data || b->spec.kind!=QG_BANK_HEAD || b->spec.type[0]!=13 ||
            b->spec.key!=p->layer+i || b->spec.rows!=rows || b->spec.cols!=QG_H ||
            b->bytes!=rows*QX_Q5_HEAD_ROW_BYTES) return -1;
    }
    for (unsigned i=0;i<p->rows;++i) {
        compact_bank *b=&g->bank[slots[i]];
        qg_request tile={.src=MIXED,.dst=RESULT,.start=g->logit_rows,.rows=b->spec.rows,.cols=QG_H,.flag=2};
        b->used=++g->bank_clock;
        int rc=matrix(ctx,g,&tile,b->data,b->bytes,13,b->head.version?&b->head:NULL,0,NULL);
        if (rc) { g->poisoned=1;return rc; }
    }
    return 0;
}
