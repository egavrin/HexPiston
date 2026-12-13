_Static_assert(QG_SLAB_MAX<=UINT16_MAX,"slab count overflow");
static slab_row *slab_at(prefill_slab *s,unsigned row) { return s->pages[row/QG_CHUNK]+row%QG_CHUNK; }

enum { PARTIAL_WORDS=(QG_TOP+1)*QG_H, PARTIAL_BYTES=PARTIAL_WORDS*sizeof(uint16_t) };
static uint16_t *slab_partials(prefill_slab *s,unsigned i) {
    if (!s->partial_rows) return NULL;
    if (i<s->partial_rows) return (uint16_t *)s->extra_rows+i*PARTIAL_WORDS;
    return s->wide+(i-s->partial_rows)*PARTIAL_WORDS;
}

static int slab_open(graph *g,const qg_request *p,uint64_t *allocated) {
    if ((g->mtp && (g->mtp->verifying || g->mtp->marked)) || g->active || g->slab || g->first || g->last!=39 || p->start!=g->pos ||
        !p->rows || p->rows>QG_SLAB_MAX || p->rows>g->limit-g->pos) return -1;
    prefill_slab *s=calloc(1,sizeof(*s));
    if (!s) goto no_memory;
    s->count=p->rows; s->base=g->pos; s->bytes=sizeof(*s);
    memcpy(s->previous,g->previous,sizeof(s->previous));
    for (unsigned offset=0;offset<s->count;offset+=QG_CHUNK) {
        unsigned n=s->count-offset<QG_CHUNK?s->count-offset:QG_CHUNK;
#ifdef __hexagon__
        _Static_assert(!(sizeof(slab_row)%128 || offsetof(slab_row,input)%128 ||
                         offsetof(slab_row,result)%128),"unaligned expert slab");
        /* Fill writes hyper and token. Each layer saves every routing
           field and input and clears the accumulator before grouping. */
        s->pages[offset/QG_CHUNK]=memalign(128,n*sizeof(slab_row));
#else
        s->pages[offset/QG_CHUNK]=calloc(n,sizeof(slab_row));
#endif
        if (!s->pages[offset/QG_CHUNK]) goto no_memory;
        s->bytes+=(uint64_t)n*sizeof(slab_row);
    }
    unsigned rows=s->count<QX_PREFILL_MAX_ROWS?s->count:QX_PREFILL_MAX_ROWS;
#ifdef QG_WIDE_PREFILL
    /* Try the largest even number of complete panels first. A failed
       optional allocation preserves the smaller schedule. */
    unsigned group=s->count<QX_GRAPH_MAX_ROWS?s->count:QX_GRAPH_MAX_ROWS;
    for (unsigned n=group/(2*QG_CHUNK)*2;n>=2;n-=2) {
        size_t bytes=(n-1)*QG_CHUNK*sizeof(token_row);
#ifdef __hexagon__
        s->extra_rows=memalign(_Alignof(token_row),bytes);
#else
        s->extra_rows=malloc(bytes);
#endif
        if (!s->extra_rows) continue;
#ifdef QG_GDN_CHUNK
        s->gdn_scratch=malloc(sizeof(gdn_chunk_scratch));
        if (!s->gdn_scratch) {
            free(s->extra_rows); s->extra_rows=NULL;
            continue;
        }
        s->bytes+=sizeof(gdn_chunk_scratch);
#endif
        s->bytes+=bytes;
        s->group_capacity=n;
#ifdef __hexagon__
        s->partial_rows=bytes/PARTIAL_BYTES;
#endif
        break;
    }
    if (s->group_capacity) {
        /* QKV has the largest combined input and output. The expert
           phase reuses this buffer after the last panel is routed. */
        unsigned size=s->group_capacity*QG_CHUNK*(2*QG_H+sizeof(((token_row *)0)->qkv));
#ifdef __hexagon__
        /* After routing, both dense buffers are idle. Extend just the
           shortfall for nine HMX output rows per token on a full slab. */
        unsigned tail=s->count>s->partial_rows?s->count-s->partial_rows:0;
        unsigned need=tail*PARTIAL_BYTES;
        if (need>size && s->group_capacity==QX_GRAPH_MAX_ROWS/QG_CHUNK) {
            s->wide=memalign(128,need);
            if (s->wide) size=need;
        }
        if (!s->wide) s->wide=memalign(128,size);
        if (tail && (!s->wide || size<need)) s->partial_rows=0;
#else
        s->wide=malloc(size);
#endif
        if (s->wide) s->wide_bytes=size;
    }
#endif
    if (!s->wide && rows>SLAB_EXPERT_ROWS) {
        unsigned size=rows*QG_H*(sizeof(uint16_t)+sizeof(float));
        s->wide=malloc(size);
        if (s->wide) s->wide_bytes=size;
    }
    s->bytes+=s->wide_bytes;
    g->slab=s; g->active=1; g->logit_rows=0; *allocated=s->bytes; record_peak(g,0); return 0;
no_memory:
    free_slab(s);
    if (p->rows<=QG_SLAB_FALLBACK) return -2;
    *allocated=0;
    return 0;
}
static void slab_position(graph *g,unsigned offset) {
    prefill_slab *s=g->slab; g->pos=s->base+offset;
    if (!offset) { memcpy(g->previous,s->previous,sizeof(g->previous)); return; }
    g->previous[0]=slab_at(s,offset-1)->token;
    g->previous[1]=g->previous[0]==QG_EOS?QG_EOS:offset==1?s->previous[0]:slab_at(s,offset-2)->token;
}
static int slab_fill(graph *g,const qg_request *p,const uint8_t *data,size_t bytes) {
    prefill_slab *s=g->slab;
    if (s->stage!=SLAB_FILL || p->start!=s->cursor || !p->rows || p->rows>QG_CHUNK ||
        p->rows>s->count-s->cursor || bytes!=p->rows*(4+2*QG_H)) return -1;
    for (unsigned j=0;j<p->rows;++j) {
        slab_row *r=slab_at(s,s->cursor+j); memcpy(&r->token,data+4*j,4);
        const uint8_t *raw=data+4*p->rows+2*j*QG_H;
        if (r->token>=QG_VOCAB || qx_dsp_decode_f32(30,raw,QG_H,r->hyper)) { g->poisoned=1;return -1; }
        remember_token(g,r->token,raw);
        for (unsigned h=1;h<4;++h) memcpy(r->hyper+h*QG_H,r->hyper,QG_H*4);
    }
    s->cursor+=p->rows;
    if (s->cursor==s->count) { s->cursor=0; s->stage=SLAB_PANELS; }
    return 0;
}
/* Check once per layer that every temporary read is dominated by a
   complete write. Track only contiguous, initialized prefixes. Unsupported
   plans, procedural calls and HYPER matrix operands retain cleared rows
   with private residuals. The resident plan only changes slot IDs. */
static int slab_direct_rows(const graph *g) {
    if (g->running!=QG_SLAB_START) return 0;
    unsigned ready[REGISTER_COUNT]={0};
    for (unsigned pc=g->pc;pc<g->plan_count;++pc) {
        const qg_instruction *ins=g->plan+pc;
        const qg_request *p=&ins->p;
        if (ins->op==QG_COMPACT_MATRIX) {
            if (p->flag || !p->cols || !p->rows || p->src>=REGISTER_COUNT || p->dst>=REGISTER_COUNT ||
                p->src==HYPER || p->dst==HYPER || ready[p->src]<p->cols || p->start>ready[p->dst] ||
                p->rows>reg_width(p->dst)-p->start) return 0;
            if (p->start+p->rows>ready[p->dst]) ready[p->dst]=p->start+p->rows;
            continue;
        }
        switch (ins->op==QG_COMPACT_PARAM?p->src:ins->op) {
        case QG_PLE_ROWS: ready[MIXED]=QG_H; break;
        case QG_PLE:
            if (ready[MIX_UP]<QG_X || ready[VALUE]<QG_H) return 0;
            break;
        case QG_HC_NORM: ready[NORMAL]=QG_X; break;
        case QG_HC_DOWN:
            if (ready[DOWN]<260) return 0;
            break;
        case QG_HC_MIX:
            if (ready[NORMAL]<QG_X || ready[MIX_UP]<QG_X) return 0;
            ready[MIXED]=QG_H;
            break;
        case QG_GDN:
            if (ready[QKV]<12288 || ready[BETA_ALPHA]<64) return 0;
            ready[CORE]=4096;
            break;
        case QG_QSA:
            if (ready[QKV]<8192 || ready[KEY]<512 || ready[VALUE]<512 ||
                ready[INDEX_Q]<512 || ready[INDEX_K]<128) return 0;
            ready[CORE]=4096;
            break;
        case QG_INJECT:
            if (ready[RESULT]<QG_H || ready[DOWN]<260) return 0;
            break;
        case QG_ROUTER: return ready[MIXED]>=QG_H && ready[DOWN]>=260;
        default: return 0;
        }
    }
    return 0;
}

static void slab_load_rows(prefill_slab *s,unsigned offset,unsigned count,token_row *rows) {
    for (unsigned i=0;i<count;++i) {
        slab_row *r=slab_at(s,offset+i);
        /* The entire hyper prefix is replaced below. */
        memset((uint8_t *)(rows+i)+sizeof(r->hyper),0,sizeof(*rows)-sizeof(r->hyper));
        graph_copy(rows[i].hyper,r->hyper,sizeof(r->hyper)); rows[i].token=r->token;
    }
}
typedef struct { prefill_slab *slab; unsigned offset,count; token_row *rows; } slab_io;
static void slab_load_job(void *arg,unsigned index,unsigned workers) {
    const slab_io *j=arg;
    unsigned first=j->count*index/workers,end=j->count*(index+1)/workers;
    if (end>first) slab_load_rows(j->slab,j->offset+first,end-first,j->rows+first);
}
static void slab_load(qx_dsp_context *ctx,prefill_slab *s,unsigned offset,unsigned count,token_row *rows) {
    if (s->direct_rows) {
        for (unsigned i=0;i<count;++i) {
            rows[i].token=slab_at(s,offset+i)->token;
            /* Router insertion shifts the old IDs. The index query
               projection can be skipped while every key is visible. */
            memset(rows[i].experts,0,sizeof(rows[i].experts));
            if (s->layer%4==3) memset(rows[i].iq,0,sizeof(rows[i].iq));
        }
        return;
    }
    slab_io job={s,offset,count,rows};
    graph_rows_run(ctx,count,slab_load_job,&job);
}
static void slab_save_job(void *arg,unsigned index,unsigned workers) {
    const slab_io *j=arg;
    for (unsigned i=index;i<j->count;i+=workers) {
        slab_row *r=slab_at(j->slab,j->offset+i);
        const token_row *src=j->rows+i;
        if (!j->slab->direct_rows) graph_copy(r->hyper,src->hyper,sizeof(r->hyper));
        qx_half_rows(src->mixed,QG_H,r->input);
        if (!j->slab->partial_rows) memset(r->result,0,sizeof(r->result));
    }
}
#ifdef __HVX__
/* The down projection already rounds to FP16. Visit the nine rows
   in expert order, then apply the FP32 sum to all four residuals. */
static void inject_partials(slab_row *r,const uint16_t *values) {
    const HVX_Vector *in=(const HVX_Vector *)values;
    HVX_Vector *out=(HVX_Vector *)r->hyper;
    HVX_Vector scales[QG_TOP+1],gates[4];
    for (unsigned i=0;i<QG_TOP;++i) scales[i]=qx_hvx_float(r->route[i]);
    scales[QG_TOP]=qx_hvx_float(r->shared);
    for (unsigned i=0;i<4;++i) gates[i]=qx_hvx_float(r->inject[i]);
    for (unsigned c=0;c<QG_H/64;c+=4) {
        HVX_Vector lo[4],hi[4];
        for (unsigned j=0;j<4;++j) lo[j]=hi[j]=Q6_V_vzero();
        for (unsigned k=0;k<=QG_TOP;++k) {
            HVX_Vector w=scales[k];
            for (unsigned j=0;j<4;++j) {
                HVX_VectorPair x=Q6_Wsf_vcvt_Vhf(in[QG_H/64*k+c+j]);
                lo[j]=Q6_Vsf_vadd_VsfVsf(lo[j],Q6_Vsf_vmpy_VsfVsf(w,Q6_V_lo_W(x)));
                hi[j]=Q6_Vsf_vadd_VsfVsf(hi[j],Q6_Vsf_vmpy_VsfVsf(w,Q6_V_hi_W(x)));
            }
        }
        for (unsigned j=0;j<4;++j) {
            HVX_VectorPair v=Q6_W_vshuff_VVR(hi[j],lo[j],-4);
            for (unsigned i=0;i<4;++i) {
                unsigned t=QG_H/32*i+2*(c+j);
                out[t]=Q6_Vsf_vadd_VsfVsf(out[t],Q6_Vsf_vmpy_VsfVsf(gates[i],Q6_V_lo_W(v)));
                out[t+1]=Q6_Vsf_vadd_VsfVsf(out[t+1],Q6_Vsf_vmpy_VsfVsf(gates[i],Q6_V_hi_W(v)));
            }
        }
    }
}
#endif
static void slab_advance_job(void *arg,unsigned index,unsigned workers) {
    prefill_slab *s=arg;
    for (unsigned i=index;i<s->count;i+=workers) {
        slab_row *r=slab_at(s,i);
#ifdef __HVX__
        if (s->partial_rows) { inject_partials(r,slab_partials(s,i)); continue; }
#endif
        inject(r->hyper,r->inject,r->result);
    }
}

static token_row *slab_rows(graph *g) {
    return slab_group_rows(g,g->slab->panel);
}
static int slab_panel(qx_dsp_context *ctx,graph *g,const qg_request *p) {
    prefill_slab *s=g->slab;
    if (s->stage!=SLAB_PANELS || p->start!=s->cursor || !p->rows || p->rows>QG_CHUNK ||
        p->rows>s->count-s->cursor || g->indexed[s->layer]!=s->base+s->cursor) return -1;
    s->phase=SLAB_SINGLE;
#ifdef __HVX__
    /* The layer restarts at the same PC with a new set of rows. */
    s->mixed_next_pc=0;
#endif
    s->group_panels=1; s->panel=s->ple_panel=0;
    slab_position(g,s->cursor); g->count=p->rows;
    if (prepare_rows(g,g->count)) return -2;
    QX_PROFILE_START(ctx,start);
    if (!s->cursor) s->direct_rows=slab_direct_rows(g);
    slab_load(ctx,s,s->cursor,g->count,g->rows);
    QX_PROFILE_END(ctx,start,QX_DSP_ACTIVATION);
    s->stage=SLAB_PANEL_ACTIVE; return 0;
}
static int slab_save(qx_dsp_context *ctx,graph *g) {
    prefill_slab *s=g->slab;
    unsigned extra=s->phase==SLAB_ROUTING?(s->group_panels-s->panel-1)*QG_CHUNK:0;
    if (s->stage!=SLAB_ROUTED || g->indexed[s->layer]!=g->pos+g->count+extra) return -1;
    token_row *rows=slab_rows(g);
    QX_PROFILE_START(ctx,start);
    for (unsigned i=0;i<g->count;++i) {
        slab_row *r=slab_at(s,s->cursor+i); token_row *src=rows+i;
        memcpy(r->inject,src->down+256,sizeof(r->inject));
        memcpy(r->route,src->route,sizeof(r->route)); r->shared=src->shared;
        for (unsigned k=0;k<QG_TOP;++k) {
            unsigned e=src->experts[k]; if (e>=QG_EXPERTS) return -1;
            r->expert[k]=e; ++s->counts[e];
        }
    }
    slab_io job={s,s->cursor,g->count,rows};
    graph_rows_run(ctx,g->count,slab_save_job,&job);
    QX_PROFILE_END(ctx,start,QX_DSP_ACTIVATION);
    s->cursor+=g->count; s->stage=SLAB_PANELS; return 0;
}
static unsigned slab_integer_tail(unsigned rows) {
    unsigned tail=rows%QG_CHUNK;
    return tail<=QX_INT_MAX_ROWS?tail:0;
}
static int slab_groups(prefill_slab *s,void *output) {
    if (s->stage!=SLAB_PANELS || s->cursor!=s->count) return -1;
    unsigned next[QG_EXPERTS];
    for (unsigned e=0;e<QG_EXPERTS;++e) {
        s->starts[e+1]=s->starts[e]+s->counts[e]; next[e]=s->starts[e];
    }
    if (s->starts[QG_EXPERTS]!=s->count*QG_TOP) return -1;
    for (unsigned row=0;row<s->count;++row) {
        if (row==QG_SLAB_FALLBACK) {
            /* The materialized fallback quantizes the last one to six rows.
               Combining both halves must neither add nor remove such rows.
               Keep one member list and one weight read in either case. */
            for (unsigned e=0;e<QG_EXPERTS;++e) {
                unsigned first=next[e]-s->starts[e],total=s->counts[e];
                s->split[e]=(slab_integer_tail(first) ||
                    slab_integer_tail(total-first)!=slab_integer_tail(total))?first:0;
            }
        }
        slab_row *r=slab_at(s,row);
        uint16_t *out=slab_partials(s,row);
        /* The router gives score order. The original FP32 scatter
           visits routed IDs in ascending order and the shared row last. */
        if (out) for (unsigned k=1;k<QG_TOP;++k) {
            unsigned id=r->expert[k],j=k;
            float scale=r->route[k];
            while (j && r->expert[j-1]>id) {
                r->expert[j]=r->expert[j-1];r->route[j]=r->route[j-1];--j;
            }
            r->expert[j]=id;r->route[j]=scale;
        }
        /* Capture each row while its metadata is hot. The consumer now
           walks consecutive descriptors for both routed and shared work. */
        for (unsigned k=0;k<QG_TOP;++k) {
            unsigned e=r->expert[k];
            s->members[next[e]++]=(qx_expert_row){r->input,r->result,r->route[k],out?out+k*QG_H:NULL};
            s->last[e]=row;
        }
        s->members[s->starts[QG_EXPERTS]+row]=(qx_expert_row){r->input,r->result,r->shared,out?out+QG_TOP*QG_H:NULL};
    }
    s->counts[QG_EXPERTS]=s->count;
    if (output) memcpy(output,s->counts,sizeof(s->counts));
    s->expert=0; while (!s->counts[s->expert]) ++s->expert;
    s->stage=SLAB_GROUPED; return 0;
}
/* The member lists are already in token order. Prefer experts that
   occur often in the prompt, breaking ties by the last contributing row.
   Request and reduction order stay in ascending expert ID. */
static unsigned slab_rank(const prefill_slab *s,unsigned e) {
    return s->counts[e]*(s->count+1)+s->last[e]+1;
}
static unsigned slab_expert_width(unsigned rows,unsigned e,const uint32_t types[3]) {
    /* Preserve the integer path for the final one to six rows. */
    if (rows>QG_CHUNK+QX_INT_MAX_ROWS && qx_k_tile_base(types[0]) &&
        types[0]==types[1] && qx_k_tile_base(types[2])) {
        if (rows>=QX_PREFILL_MAX_ROWS) return QX_PREFILL_MAX_ROWS;
        return rows-slab_integer_tail(rows);
    }
    if (e==QG_EXPERTS) {
        if (rows>=SLAB_EXPERT_ROWS && types[0]==8 && types[1]==8 && types[2]==8) return SLAB_EXPERT_ROWS;
    } else if (rows>QG_CHUNK && rows<SLAB_EXPERT_ROWS && qx_dsp_routed_tile_types(types)) {
        return rows;
    }
    return rows<QG_CHUNK?rows:QG_CHUNK;
}
/* HMX pads the last tile. A direct write needs no materialized batch,
   so neither its size nor the fallback slab boundary splits the input. */
static inline unsigned slab_scatter_width(unsigned rows) {
    return rows<QX_GRAPH_MAX_ROWS?rows:QX_GRAPH_MAX_ROWS;
}
typedef struct {
    const qx_expert_row *rows;
    unsigned count;
    uint16_t *input;
    const float *output;
} slab_expert_io;
static void slab_expert_rows(void *arg,unsigned index,unsigned workers) {
    const slab_expert_io *job=arg;
    for (unsigned i=index;i<job->count;i+=workers) {
        const qx_expert_row *r=job->rows+i;
        if (job->input) graph_copy(job->input+i*QG_H,r->input,QG_H*sizeof(uint16_t));
        else hyper_inject(r->result,r->scale,job->output+i*QG_H,QG_H);
    }
}
/* A smaller VTCM grant or a plain record may require wide as
   working memory again. Fold only the completed prefix before reuse. */
static void flush_partials(prefill_slab *s,unsigned end) {
    for (unsigned i=0;i<s->count;++i) memset(slab_at(s,i)->result,0,QG_H*sizeof(float));
    for (unsigned i=0;i<end;++i) {
        const qx_expert_row *r=s->members+i;
        for (unsigned j=0;j<QG_H;++j) {
            __fp16 h;
            memcpy(&h,r->partial+j,sizeof(h));
            s->output[j]=h;
        }
        hyper_inject(r->result,r->scale,s->output,QG_H);
    }
    for (unsigned i=end;i<s->count*(QG_TOP+1);++i) s->members[i].partial=NULL;
    s->partial_rows=0;
}
static int slab_apply_expert(qx_dsp_context *ctx,graph *g,unsigned e,const uint8_t *weights,
                             const uint32_t types[3],unsigned limit,const routed_stage_record *staged) {
    prefill_slab *s=g->slab;
    unsigned end=s->counts[e];
    /* A graph step runs one expert batch, including a qualified wide batch. */
    int one_batch=limit==QG_CHUNK;
    if (!one_batch && end-s->expert_offset>limit) end=s->expert_offset+limit;
    while (s->expert_offset<end) {
        unsigned offset=s->expert_offset;
        unsigned stop=end;
        if (e<QG_EXPERTS && offset<s->split[e] && s->split[e]<stop) stop=s->split[e];
        unsigned n=slab_expert_width(stop-offset,e,types);
        if (n>SLAB_EXPERT_ROWS && !s->wide) n=SLAB_EXPERT_ROWS;
        uint16_t *input=n>SLAB_EXPERT_ROWS ? s->wide : s->input;
        float *output=n>SLAB_EXPERT_ROWS ? (float *)(s->wide+n*QG_H) : s->output;
        const qx_expert_row *rows=s->members+s->starts[e]+offset;
        int direct=0;
        uint32_t wide_tiles=0;
#ifdef __hexagon__
        /* The current record may live in the DMA ring. Finish all
           contributions, including the last stripe, before it is reused. */
        if (weights) {
            unsigned count=slab_scatter_width(end-offset);
            direct=qx_dsp_accumulate_expert(ctx,count,rows,weights,types);
            if (direct>0) n=count;
            else if (!direct && count>n) direct=qx_dsp_accumulate_expert(ctx,n,rows,weights,types);
            if (direct<0) return direct;
            if (direct && n>QG_CHUNK) wide_tiles=3*2048*512/(32*32);
        }
#endif
        if (!direct) {
            if (s->partial_rows) flush_partials(s,s->starts[e]+offset);
            slab_expert_io job={rows,n,input,output};
            QX_PROFILE_START(ctx,copy);
            graph_rows_run(ctx,n,slab_expert_rows,&job);
            QX_PROFILE_END(ctx,copy,QX_DSP_ACTIVATION);
            qx_expert_dma_counts dma={0};
            int rc;
            if (staged && staged->source)
                rc=qx_dsp_extended_expert(ctx,n,input,staged->source,staged->length,types,output);
            else rc=qx_dsp_slab_expert(ctx,n,e==QG_EXPERTS,input,weights,types,output,staged?&dma:NULL,&wide_tiles);
            if (rc) return rc;
            s->dma.panels+=dma.panels;
            s->dma.handoffs+=dma.handoffs;
            record_peak(g,qx_dsp_expert_heap_bytes(ctx));
            QX_PROFILE_START(ctx,reduce);
            job.input=NULL;
            graph_rows_run(ctx,n,slab_expert_rows,&job);
            QX_PROFILE_END(ctx,reduce,QX_DSP_SLAB_REDUCE);
        }
#ifdef QX_PREFILL_PROFILE
        s->wide_expert_tiles+=wide_tiles;
#endif
        s->expert_offset+=n;
        if (one_batch) break;
    }
    unsigned workspace=qx_dsp_workspace_bytes(ctx); if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
    if (s->expert_offset==s->counts[e]) {
        s->expert_offset=0;
        do { ++s->expert; } while (s->expert<=QG_EXPERTS && !s->counts[s->expert]);
    }
    return 0;
}
static int slab_expert(qx_dsp_context *ctx,graph *g,const qg_request *p,unsigned limit) {
    prefill_slab *s=g->slab; unsigned e=p->src;
    if (s->stage!=SLAB_GROUPED || e>QG_EXPERTS || e!=s->expert || p->id>=QG_BANKS) return -1;
    compact_bank *b=&g->bank[p->id];
    if (!b->data || b->spec.kind!=QG_BANK_EXPERT || b->spec.key!=qg_expert_key(s->layer,e)) return -1;
    b->used=++g->bank_clock;
    return slab_apply_expert(ctx,g,e,b->data,b->spec.type,limit,0);
}
static int slab_command(qx_dsp_context *ctx,graph *g,unsigned op,const qg_request *p,
                        const uint8_t *data,size_t bytes,void *output,size_t no) {
    if (op==QG_SLAB_OPEN) return bytes || no!=sizeof(uint64_t)?-1:slab_open(g,p,output);
    prefill_slab *s=g->slab;
    if (!s || (op!=QG_SLAB_FILL && bytes) || (op!=QG_SLAB_GROUPS && no) ||
        (op!=QG_SLAB_FILL && s->layer!=p->layer)) return -1;
    switch (op) {
    case QG_SLAB_FILL: return slab_fill(g,p,data,bytes);
    case QG_SLAB_PANEL: return slab_panel(ctx,g,p);
    case QG_SLAB_SAVE: return slab_save(ctx,g);
    case QG_SLAB_GROUPS: {
        if (no!=sizeof(s->counts)) return -1;
        QX_PROFILE_START(ctx,start);
        int rc=slab_groups(s,output);
        QX_PROFILE_END(ctx,start,QX_DSP_GROUPS);
        return rc;
    }
    case QG_SLAB_EXPERT: return slab_expert(ctx,g,p,QG_SLAB_MAX);
    case QG_SLAB_ADVANCE: {
        if (s->stage!=SLAB_GROUPED || s->expert!=QG_EXPERTS+1) return -1;
        QX_PROFILE_START(ctx,start);
        graph_rows_run(ctx,s->count,slab_advance_job,s);
        QX_PROFILE_END(ctx,start,QX_DSP_ADVANCE);
        memset(s->counts,0,sizeof(s->counts)); s->cursor=0;
        s->stage=++s->layer==40?SLAB_COMPLETE:SLAB_PANELS;
        return 0;
    }
    case QG_SLAB_OUTPUT: {
        if (s->stage!=SLAB_COMPLETE) return -1;
        QX_PROFILE_START(ctx,start);
        /* The output plan is outside the layer's initialization proof. */
        if (s->direct_rows) memset(g->rows,0,sizeof(*g->rows));
        slab_position(g,s->count-1); g->count=1; g->rows[0].token=slab_at(s,s->count-1)->token;
        memcpy(g->rows[0].hyper,slab_at(s,s->count-1)->hyper,sizeof(g->rows[0].hyper));
        QX_PROFILE_END(ctx,start,QX_DSP_ACTIVATION);
        s->stage=SLAB_OUTPUT; return 0;
    }
    case QG_SLAB_CLOSE:
        if (s->stage!=SLAB_COMPLETE && !(s->stage==SLAB_OUTPUT && g->logit_rows==QG_VOCAB)) return -1;
        if (g->mtp) for (unsigned j=0;j<s->count;++j)
            if (mtp_save_anchor(g,s->base+j,slab_at(s,j)->hyper)) return -2;
        slab_position(g,s->count); g->active=0; g->slab=NULL; free_slab(s); return 0;
    default: return -1;
    }
}
