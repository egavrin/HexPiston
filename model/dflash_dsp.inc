/* The draft and target share only embeddings, the resident vocabulary head,
   and the five explicitly tagged reads of the mixed attention input. */
static unsigned resident_slot(const graph *g,unsigned key,unsigned hint);
_Static_assert(QG_H==QX_DF_H && QG_VOCAB==QX_DF_VOCAB && QG_CHUNK==DF_N,"draft geometry");
_Static_assert(QX_DF_LAYER_BYTES+QG_WINDOW_TAIL<=QX_HMX_BANK_MAX_PAYLOAD,"draft window size");
_Static_assert(QG_DF_BANDS<=32,"draft head selection mask");
_Static_assert(QX_DF_VERIFY<=QX_INT_VERIFY_ROWS,"preserve the target integer decode path");

static int df_window(graph *g,unsigned i,const uint8_t *data,size_t bytes) {
    if (i>=QX_DF_SECTIONS || g->pos || g->plan || bytes!=sizeof(qx_bank_span) ||
        i!=(g->df?g->df->windows:0) || (!g->df && g->mtp)) return -1;
    qx_bank_span span;
    memcpy(&span,data,sizeof(span));
    if (span.offset) return -1;
    /* The first layer selects one of two fixed DMA strides. Require
       uniform layers even if a caller bypasses host pack validation. */
    unsigned q4=span.length==QX_DF_Q4_LAYER_BYTES;
    if (i) {
        if ((!q4 && span.length!=QX_DF_LAYER_BYTES) || (i>1 && g->df->state.q4!=q4)) return -1;
    } else if (span.length!=QX_DF_GLOBAL_BYTES) return -1;
    if (!g->df) {
        /* All or nothing: a failure leaves neither a session nor a verifier. */
        df_session *df=calloc(1,sizeof(*df));
        int rc=df?0:-2;
        if (df) {
            qx_df_state *s=&df->state;
            s->limit=g->limit;
            s->work=malloc(sizeof(*s->work));
            if (!s->work) rc=-2;
            for (unsigned l=0;l<QX_DF_LAYERS && !rc;++l)
                if (!(s->kv[l]=malloc(g->limit*2*QX_DF_KV*sizeof(uint16_t)))) rc=-2;
            /* Reuse target marking/rewind without block-40 state. */
            if (!rc) {
                g->df=df;
                rc=mtp_enable(g);
            }
            if (rc) {
                for (unsigned l=0;l<QX_DF_LAYERS;++l) free(s->kv[l]);
                free(s->work);
                free(df);
                g->df=NULL;
            }
        }
        if (rc) return rc;
    }
    qx_bank_lease *lease=g->df->lease+i;
    if (lease->held) return -1;
    int rc=qx_bank_acquire(&span,lease);
    if (rc) return rc;
    if (i==1) g->df->state.q4=q4;
    g->df->state.section[i]=lease->data;
    ++g->df->windows;
    return 0;
}

static int df_capture(graph *g,unsigned layer,unsigned tap) {
    df_session *df=g->df;
    if (!df || df->windows!=QX_DF_SECTIONS || tap>=QX_DF_LAYERS || layer!=20+4*tap) return -1;
    if (df->disabled) return 0;
    unsigned first=g->pos;
    /* Row-local operations share the group cursor. Taps use absolute positions. */
    if (g->slab && g->slab->phase==SLAB_PREFIX) first+=g->slab->panel*QG_CHUNK;
    if (first<df->state.projected || first>g->limit || g->count>g->limit-first) return -1;
    for (unsigned j=0;j<g->count;++j) {
        unsigned pos=first+j,page=pos/QG_CHUNK,row=pos%QG_CHUNK;
        if (g->slab && pos+QX_DF_WINDOW<=g->slab->base+g->slab->count) continue;
        uint16_t **slot=&df->tap[tap][page];
        if (!*slot) {
            *slot=graph_malloc(g,QG_CHUNK*QG_H*2);
            if (!*slot) return -2;
            ++df->pages;record_peak(g,0);
        }
        qx_half_rows(g->rows[j].mixed,QG_H,*slot+row*QG_H);
        df->valid[tap][page]|=UINT32_C(1)<<row;
    }
    return 0;
}
static int df_project(qx_dsp_context *ctx,graph *g,unsigned start,unsigned rows) {
    df_session *df=g->df;
    if (start!=df->state.projected || !rows || rows>256 || start>g->pos || rows>g->pos-start) return -1;
    unsigned end=start+rows,earliest=g->pos>=QX_DF_WINDOW?g->pos-QX_DF_WINDOW+1:0;
    while (start<end) {
        unsigned page=start/QG_CHUNK,off=start%QG_CHUNK,next=(page+1)*QG_CHUNK;
        if (next>end) next=end;
        if (start<earliest) {
            if (next>earliest) next=earliest;
            df->state.projected=next;
        } else {
            unsigned n=next-start;
            const uint16_t *input[QX_DF_LAYERS];
            uint32_t mask=(UINT32_MAX>>(32-n))<<off;
            for (unsigned l=0;l<QX_DF_LAYERS;++l) {
                if ((df->valid[l][page]&mask)!=mask || !df->tap[l][page]) return -1;
                input[l]=df->tap[l][page]+off*QG_H;
            }
            int rc=qx_df_append(ctx,&df->state,start,n,input);
            if (rc) return rc;
        }
        if (!(next%QG_CHUNK)) for (unsigned l=0;l<QX_DF_LAYERS;++l) {
            if (df->tap[l][page]) { free(df->tap[l][page]);df->tap[l][page]=NULL;--df->pages; }
            df->valid[l][page]=0;
        }
        start=next;
    }
    return 0;
}

static int df_draft(qx_dsp_context *ctx,graph *g,unsigned m,uint32_t mask,const uint8_t *embeddings,qg_df_reply *reply) {
    *reply=(qg_df_reply){0};
    qx_df_state *s=&g->df->state;
    qx_df_work *w=s->work;
    if (mask && !(mask&1u)) return -1; /* df_top initializes at window zero. */
    if (!g->plan || m<2 || m>QX_DF_PROPOSE || s->projected!=g->pos || m>g->limit-g->pos) return -1;
    /* A fragmented PD may not have mapped the entire head. In that case
       decline before running the draft. The target can refill those banks. */
    for (unsigned i=g->trunk_count;i<g->plan_count;++i) {
        const qg_instruction *ins=g->plan+i;
        const qg_request *p=&ins->p;
        if (ins->op!=QG_COMPACT_MATRIX || !p->flag) continue;
        unsigned slot=resident_slot(g,p->layer,p->id);
        if (slot==QG_BANKS) { g->df->disabled=1; return 0; }
        const compact_bank *b=g->bank+slot;
        if (b->spec.kind!=QG_BANK_HEAD || b->spec.cols!=QG_H || b->spec.rows!=p->rows ||
            !p->rows || p->rows>QG_HEAD_ROWS || (b->head.version && b->head.first_row!=p->start)) return -1;
    }
    int rc=qx_dsp_decode_f32(30,embeddings,2*QG_H,w->proj);
    if (!rc) rc=qx_df_forward(ctx,s,g->pos,m,w->proj,w->tmp,w->coeff);
    if (rc) return rc;
    unsigned n=m-1;
    for (unsigned j=0;j<n;++j)
        memcpy(reply->row[j].feature,w->coeff+j*QX_DF_RANK,sizeof(reply->row[j].feature));
    /* The selector projection left the normalized hidden rows in input.
       Reuse the target head and the same Q8 activation cache as decode. */
    unsigned done=0;
    for (unsigned i=g->trunk_count;i<g->plan_count;++i) {
        const qg_instruction *ins=g->plan+i;
        const qg_request *p=&ins->p;
        if (ins->op!=QG_COMPACT_MATRIX || !p->flag) continue;
        if (p->start!=done || done>=QG_VOCAB || p->rows>QG_VOCAB-done) return -1;
        if (mask) {
            if (done%QG_HEAD_ROWS || (p->rows!=QG_HEAD_ROWS && done+p->rows!=QG_VOCAB)) return -1;
            if (!qg_df_head_selected(mask,done)) { done+=p->rows; continue; }
        }
        const compact_bank *b=g->bank+resident_slot(g,p->layer,p->id);
        unsigned rows=p->rows;
        if (b->head.version) {
            unsigned limit=sizeof(w->tmp)/sizeof(float)/(n*QG_HEAD_ROWS);
            unsigned run=head_run(g,i,limit,mask);
            rows*=run;
            qx_q5_head_window span={QX_DSP_Q5_RUN,done,rows};
            rc=qx_dsp_q5_head_matmul(ctx,run>1?&span:&b->head,n,w->input,b->data,b->bytes*run,w->tmp,n*rows,NULL,NULL);
            i+=run-1;
        } else if (b->dense_version)
            rc=qx_dsp_dense_matmul(ctx,b->dense_version,b->spec.type[0],n,p->rows,QG_H,w->input,b->data,b->bytes,w->tmp);
        else rc=qx_dsp_compact_matmul(ctx,b->spec.type[0],n,p->rows,QG_H,w->input,b->data,w->tmp);
        if (rc) return rc;
        for (unsigned j=0;j<n;++j)
            if (df_top(reply->row+j,done,w->tmp+j*rows,rows)) return -1;
        done+=rows;
    }
    if (done!=QG_VOCAB) return -1;
    reply->count=n;
    return 0;
}

static int df_command(qx_dsp_context *ctx,graph *g,unsigned op,qg_request p,const uint8_t *data,
                      size_t bytes,void *out,size_t no) {
    if (g->running || g->active || g->slab || (g->mtp && g->mtp->verifying)) return -1;
    if (op==QG_DF_WINDOW) return no?-1:df_window(g,p.id,data,bytes);
    if (!g->df || g->df->windows!=QX_DF_SECTIONS || !g->epoch || p.layer!=g->epoch) return -1;
    if (op==QG_DF_PROJECT) return bytes || no?-1:df_project(ctx,g,p.start,p.rows);
    if (op!=QG_DF_DRAFT || p.start!=g->pos || bytes!=2*QG_EMBED_BYTES || no!=sizeof(qg_df_reply)) return -1;
    return df_draft(ctx,g,p.rows,p.flag,data,out);
}
