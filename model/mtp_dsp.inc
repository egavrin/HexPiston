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

/* DFlash2 reuses this target verifier. A failed enable leaves no verifier. */
static int mtp_enable(graph *g) {
    if (g->mtp || g->active || g->pos || g->first || g->last!=39 || !g->ple_history) return -1;
    for (unsigned l=0;l<40;++l) if (l%4!=3 && !g->delta[l]) return -1;
    mtp_state *s=calloc(1,sizeof(*s));
    if (!s) return -2;
    for (unsigned l=0;l<40;++l) if (l%4!=3 && !(s->saved[l]=new_delta_cache(0))) {
        for (unsigned i=0;i<l;++i) free(s->saved[i]);
        free(s);
        return -2;
    }
    g->mtp=s;
    record_peak(g,0);
    return 0;
}

static int mtp_command(qx_dsp_context *ctx,graph *g,unsigned op,const qg_request *p,size_t bytes,size_t no) {
    mtp_state *s=g->mtp;
    if (!s || g->running || g->slab || g->active || no || bytes) return -1;
    if (op==QG_VERIFY_MARK) {
        if (s->verifying || !p->rows || p->rows>QX_DF_VERIFY || p->rows>g->limit-g->pos) return -1;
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
