static int resident_expert_selected(const graph *g,unsigned expert) {
    if (g->running==QG_SLAB_START) return g->slab->counts[expert]!=0;
    /* Verification visits the same 256 IDs for execution and lookahead.
       All groups of a layer share the router output, including after a
       yield or a host read. Rebuild the union on the next router call. */
    routed_batch *b=g->batch;
    if (b) {
        if (!b->indexed) {
            memset(b->selected,0,sizeof(b->selected));
            for (unsigned j=0;j<g->count;++j)
                for (unsigned k=0;k<QG_TOP;++k) {
                    unsigned e=g->rows[j].experts[k];
                    if (e<QG_EXPERTS) b->selected[e]=1;
                }
            b->indexed=1;
        }
        return b->selected[expert];
    }
    for (unsigned j=0;j<g->count;++j)
        for (unsigned k=0;k<QG_TOP;++k)
            if (g->rows[j].experts[k]==expert) return 1;
    return 0;
}

static unsigned expert_group(const graph *g,unsigned layer,unsigned first,uint32_t keys[QG_TOP],
                             unsigned *end) {
    unsigned n=0,selected=0;
    for (unsigned e=first;e<QG_EXPERTS && selected<QG_TOP;++e) {
        if (!resident_expert_selected(g,e)) continue;
        ++selected;
        *end=e;
        unsigned key=qg_expert_key(layer,e);
        if (resident_slot(g,key,QG_BANKS)==QG_BANKS) keys[n++]=key;
    }
    return n;
}
static unsigned prefetch_expert_group(const graph *g,unsigned layer,uint32_t keys[QG_TOP]) {
    unsigned next=g->batch->group_end+1;
    while (next<QG_EXPERTS && (!resident_expert_selected(g,next) ||
           resident_slot(g,qg_expert_key(layer,next),QG_BANKS)!=QG_BANKS)) ++next;
    unsigned end;
    return expert_group(g,layer,next,keys,&end);
}

/* Predict the routed experts of the next layer: its router on this layer's MoE input of each row,
   top QG_PREDICT_TOP of each row, union of the rows, best first. The prediction changes no state.
   It returns zero at the last layer or when the next router is not resident. */
static unsigned predict_next_layer(qx_dsp_context *ctx,const graph *g,uint8_t ids[QG_PREDICT_MAX]) {
#if defined(__HEXAGON_ARCH__) && __HEXAGON_ARCH__ >= 81
    unsigned pc=g->pc+1;
    while (pc<g->plan_count && (g->plan[pc].op!=QG_COMPACT_PARAM || g->plan[pc].p.src!=QG_ROUTER)) ++pc;
    if (pc>=g->trunk_count) return 0;
    const qg_request *p=&g->plan[pc].p;
    unsigned slot=resident_slot(g,p->start,p->id);
    if (slot==QG_BANKS) return 0;
    const compact_bank *b=g->bank+slot;
    int bf16=qg_router_bf16(&b->spec);
    if (b->spec.kind!=QG_BANK_PARAM || b->spec.type[0]!=QG_ROUTER || b->bytes!=QG_ROUTER_VALUES*(bf16?2:4)) return 0;
    unsigned n=0;
    for (unsigned j=0;j<g->count;++j) {
        float scores[QG_EXPERTS],best[QG_PREDICT_TOP];
        uint8_t top[QG_PREDICT_TOP];
        route_scores(ctx,scores,g->rows[j].mixed,b->data,bf16);
        for (unsigned k=0;k<QG_PREDICT_TOP;++k) best[k]=-INFINITY;
        for (unsigned e=0;e<QG_EXPERTS;++e) {
            float s=scores[e];
            if (s<=best[QG_PREDICT_TOP-1]) continue;
            unsigned k=QG_PREDICT_TOP-1;
            while (k && s>best[k-1]) { best[k]=best[k-1]; top[k]=top[k-1]; --k; }
            best[k]=s; top[k]=(uint8_t)e;
        }
        for (unsigned k=0;k<QG_PREDICT_TOP && n<QG_PREDICT_MAX;++k) {
            unsigned i=0;
            while (i<n && ids[i]!=top[k]) ++i;
            if (i==n) ids[n++]=top[k];
        }
    }
    return n;
#else
    (void)ctx; (void)g; (void)ids;
    return 0;
#endif
}
_Static_assert(QG_SLAB_AHEAD<=4*(QG_SLAB_CAN_REF-QG_REPLY_PREDICT-1),"slab hints overlap reference bit");
_Static_assert(QG_PREDICT_MAX<=QG_VERIFY_AHEAD,"next-layer hints fit in the wait reply");
static int suspend_expert_group(graph *g,unsigned layer,qg_reply *reply) {
    uint32_t keys[QG_TOP];
    unsigned n=expert_group(g,layer,g->expert_cursor,keys,&g->batch->group_end);
    g->batch->filled=0;
    int rc=suspend_decode(g,QG_NEED_EXPERTS,keys,n,reply);
    int slab=g->running==QG_SLAB_START;
    if (rc || (!slab && g->running!=QG_VERIFY_START && g->running!=QG_REPLAY_START)) return rc;
    /* Announce the exact suffix in execution order. The host can supply
       consecutive hits in this RESUME and read ahead over the cold gap.
       Retain the same IDs on the DSP to validate any extra references. */
    uint8_t *ids=(uint8_t *)(reply->value+QG_REPLY_PREDICT+1);
    unsigned next=0,limit=g->count>QX_DF_PROPOSE?QG_VERIFY_AHEAD:QG_PREDICT_MAX;
    if (slab) limit=QG_SLAB_AHEAD;
    for (unsigned e=g->batch->group_end+1;e<QG_EXPERTS && next<limit;++e)
        if (resident_expert_selected(g,e) && resident_slot(g,qg_expert_key(layer,e),QG_BANKS)==QG_BANKS)
            ids[next++]=(uint8_t)e;
    if (slab) {
        /* Only the original wait can be supplied in a slab resume. */
        reply->value[QG_REPLY_PREDICT]=next;
        reply->value[QG_REPLY_SAME_LAYER]=next!=0;
        return 0;
    }
    /* Resume at each gap as soon as a pair is ready. The host adds
       consecutive hits and reads the rest while the DSP runs. Keep
       enough mandatory keys to cover the full prediction window. */
    if (n>2 && next<QG_PREDICT_MAX) {
        unsigned moved=n-2<QG_PREDICT_MAX-next?n-2:QG_PREDICT_MAX-next;
        n-=moved;
        memmove(ids+moved,ids,next);
        unsigned base=qg_expert_key(layer,0);
        for (unsigned i=0;i<moved;++i) ids[i]=(uint8_t)(keys[n+i]-base);
        next+=moved;
        g->batch->group_end=keys[n-1]-base;
        reply->count=n;
    }
    /* A full hot window can be followed by more cold records. Offer
       the shared bank until the first actual gap, once per layer. */
    if (!g->batch->shared_ready && resident_slot(g,qg_expert_key(layer,QG_EXPERTS),QG_BANKS)!=QG_BANKS)
        reply->value[QG_REPLY_READY]=1;
    if (next) {
        reply->value[QG_REPLY_PREDICT]=next;
        reply->value[QG_REPLY_SAME_LAYER]=1;
    }
    g->wait=*reply;
    return 0;
}
static unsigned layer_misses(qx_dsp_context *ctx,graph *g,unsigned layer,qg_reply *reply) {
    routed_batch *b=g->batch; token_row *r=g->rows;
    b->checked=1;b->ready_called=b->ready_mask=b->filled=0;
    uint32_t keys[QG_TOP]; unsigned n=0,ready=0;
    for (unsigned k=0;k<=QG_TOP;++k) {
        unsigned e=k==QG_TOP?QG_EXPERTS:r->experts[k];
        unsigned key=qg_expert_key(layer,e);
        if (resident_slot(g,key,QG_BANKS)!=QG_BANKS) ++ready;
        else if (k<QG_TOP) keys[n++]=key;
    }
    if (n) {
        if (suspend_decode(g,QG_NEED_EXPERTS,keys,n,reply)) return UINT32_MAX;
        reply->value[QG_REPLY_READY]=ready;
        reply->value[QG_REPLY_PREDICT]=predict_next_layer(ctx,g,(uint8_t *)(reply->value+QG_REPLY_PREDICT+1));
    }
    return n;
}
/* Project all rows while the host is filling cache slots. Keep the
   contribution separate so rounding and expert order are unchanged. */
static int prepare_shared(qx_dsp_context *ctx,graph *g,unsigned layer) {
    routed_batch *b=g->batch;
    if (!g->wait.value[QG_REPLY_READY] || b->shared_ready || !g->count || g->count>QG_MTP_RESIDENT_ROWS ||
        layer<g->first || layer>g->last) return -1;
    unsigned slot=resident_slot(g,qg_expert_key(layer,QG_EXPERTS),g->plan[g->pc].p.id);
    if (slot==QG_BANKS || g->bank[slot].spec.kind!=QG_BANK_EXPERT) return -1;
    compact_bank *bank=g->bank+slot;
    uint64_t start=QG_CLOCK_US();
    int rc=qx_dsp_compact_expert(ctx,g->count,prepare_expert_inputs(g),bank->data,bank->spec.type,b->shared_output);
    if (rc) { g->poisoned=1; return rc; }
    b->shared_ready=1;
    bank->used=++g->bank_clock;
    record_peak(g,qx_dsp_expert_heap_bytes(ctx));
    unsigned ws=qx_dsp_workspace_bytes(ctx);
    if (ws>g->peak_vtcm) g->peak_vtcm=ws;
    g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-start;
    return 0;
}
static int merge_ready(graph *g,unsigned expert) {
    routed_batch *b=g->batch;token_row *r=g->rows;
    unsigned k=QG_TOP;
    if (expert<QG_EXPERTS) {
        for (k=0;k<QG_TOP && r->experts[k]!=expert;++k) {}
        if (k==QG_TOP) return 0;
    }
    if (!(b->ready_mask&(1u<<k))) return 0;
    float scale=k==QG_TOP?r->shared:r->route[k];
    hyper_inject(r->result,scale,b->ready[k],QG_H);
    b->ready_mask&=~(1u<<k);return 1;
}
static int compute_ready(qx_dsp_context *ctx,graph *g,unsigned layer,uint32_t *done) {
    routed_batch *b=g->batch;token_row *r=g->rows;
    if (b->ready_called || b->filled) return -1;
    b->ready_called=1;*done=0;
    size_t heap_peak=0;
    qx_half_rows(r->mixed,QG_H,b->input);
    b->prepared=1;
    for (unsigned k=0;k<=QG_TOP;++k) {
        unsigned e=k==QG_TOP?QG_EXPERTS:r->experts[k];
        unsigned slot=resident_slot(g,qg_expert_key(layer,e),QG_BANKS);
        if (slot==QG_BANKS) continue;
        compact_bank *bank=g->bank+slot;
        int rc=qx_dsp_compact_expert(ctx,1,b->input,bank->data,bank->spec.type,b->ready[k]);
        if (rc) { g->poisoned=1;return rc; }
        size_t bytes=qx_dsp_expert_heap_bytes(ctx);
        if (bytes>heap_peak) heap_peak=bytes;
        bank->used=++g->bank_clock;b->ready_mask|=1u<<k;++*done;
    }
    record_peak(g,heap_peak);
    unsigned ws=qx_dsp_workspace_bytes(ctx);if (ws>g->peak_vtcm) g->peak_vtcm=ws;
    return 0;
}
static int drop_unselected(graph *g,unsigned layer,qg_layer_ack *ack) {
    unsigned best=QG_BANKS;
    for (unsigned i=QG_FIXED_SLOTS;i<QG_BANKS;++i) {
        compact_bank *b=g->bank+i;
        if (!b->data || (best!=QG_BANKS && g->bank[best].used<=b->used)) continue;
        unsigned base=qg_expert_key(layer,0);
        if (b->spec.key>=base && b->spec.key<base+QG_EXPERTS) {
            unsigned expert=b->spec.key-base;
            if ((g->running==QG_DECODE_START ||
                 (expert>=g->expert_cursor && expert<=g->batch->group_end)) &&
                resident_expert_selected(g,expert)) continue;
        }
        best=i;
    }
    if (best==QG_BANKS || ack->dropped>=QG_ROUTED_SLOTS) return -2;
    compact_bank *b=g->bank+best;unsigned i=ack->dropped++;
    ack->drop[i].slot=best;ack->drop[i].key=b->spec.key;
    g->bank_bytes[1]-=b->bytes;g->copy_bytes[QG_COPY_ROUTED]-=b->bytes;
    release_bank(b);
    return 0;
}
static int publish_layer(graph *g,qg_request p,unsigned layer,const uint8_t *data,size_t bytes,qg_layer_ack *ack) {
    routed_batch *b=g->batch;
    if (p.src!=b->filled || !p.rows || p.rows>g->wait.count-b->filled || bytes>(p.flag?QG_ROUTED_STAGE:QX_HMX_SLOT_BYTES-sizeof(p))) return -1;
    const uint8_t *record[QG_TOP];uint32_t lengths[QG_TOP];
    for (unsigned j=0;j<p.rows;++j) {
        if (bytes<4+sizeof(qg_bank_spec)) return -1;
        unsigned n;memcpy(&n,data,4);data+=4;bytes-=4;
        qg_bank_spec s;memcpy(&s,data,sizeof(s));unsigned allocation;
        if (n>bytes-sizeof(s) || s.kind!=QG_BANK_EXPERT || s.key!=g->wait.value[b->filled+j] ||
            validate_record(g,s,QG_FIXED_SLOTS,n,&allocation) || allocation!=n ||
            resident_slot(g,s.key,QG_BANKS)!=QG_BANKS) return -1;
        record[j]=data;lengths[j]=n;data+=sizeof(s)+n;bytes-=sizeof(s)+n;
    }
    if (bytes) return -1;
    memset(ack,0,sizeof(*ack));
    if (p.flag==QG_PUBLISH_SHARED) {
        for (unsigned j=0;j<p.rows;++j) {
            memcpy(&b->stage[j].spec,record[j],sizeof(qg_bank_spec));
            b->stage[j].data=record[j]+sizeof(qg_bank_spec);
            ack->slot[j]=QG_BANKS;
        }
        b->stage_remaining=p.rows;
        ack->count=p.rows;b->filled+=p.rows;
        return 0;
    }
    for (unsigned j=0;j<p.rows;++j) {
        unsigned slot=QG_FIXED_SLOTS;uint32_t accepted=0;
        while (!accepted) {
            while (slot<QG_BANKS && g->bank[slot].data) ++slot;
            if (slot==QG_BANKS || g->copy_bytes[QG_COPY_ROUTED]+lengths[j]>QG_COPY_ROUTED_LIMIT) {
                int rc=drop_unselected(g,layer,ack); if (rc) {g->poisoned=1;return rc;}
                slot=QG_FIXED_SLOTS;continue;
            }
            int rc=upload(g,slot,record[j],sizeof(qg_bank_spec)+lengths[j],&accepted);
            if (rc) {g->poisoned=1;return rc;}
            if (!accepted) { rc=drop_unselected(g,layer,ack);if (rc) {g->poisoned=1;return rc;} }
        }
        ack->slot[j]=slot;
    }
    ack->count=p.rows;b->filled+=p.rows;return 0;
}
/* Take all records of the expert wait from one shared span. Without a lease, the ack is zero and nothing changes. */
static int publish_stage(qx_dsp_context *ctx,graph *g,unsigned layer,const uint8_t *data,size_t bytes,qg_layer_ack *ack) {
    if (bytes!=sizeof(qx_bank_span) || g->batch->filled) return -1;
    qx_bank_span span;memcpy(&span,data,sizeof(span));
    int rc=acquire_stage(ctx,g,data,bytes);
    if (rc) return rc;
    if (!g->stage_lease.held) { memset(ack,0,sizeof(*ack));return 0; }
    qg_request p={.rows=g->wait.count,.flag=QG_PUBLISH_SHARED};
    rc=publish_layer(g,p,layer,g->stage_lease.data,span.length,ack);
    return rc?finish_stage(ctx,g,rc):0;
}
/* A resume publishes the whole wait from host cache references. Nothing changes unless all of them are valid. */
static int resume_refs(graph *g,const uint8_t *data,size_t bytes) {
    routed_batch *b=g->batch;
    unsigned count=g->wait.count;
    if (b->filled || b->stage_remaining || !count || count>QG_TOP ||
        bytes%sizeof(qg_expert_ref) || bytes>QG_RESUME_REFS*sizeof(qg_expert_ref)) return -1;
    unsigned total=(unsigned)(bytes/sizeof(qg_expert_ref)),extra=0;
    if ((g->running==QG_VERIFY_START || g->running==QG_REPLAY_START) && g->wait.value[QG_REPLY_SAME_LAYER])
        extra=g->wait.value[QG_REPLY_PREDICT];
    if (extra>QG_VERIFY_AHEAD || total<count || total-count>extra) return -1;
    const uint8_t *ids=(const uint8_t *)(g->wait.value+QG_REPLY_PREDICT+1);
    routed_stage_record staged[QG_RESUME_REFS];
    for (unsigned j=0;j<total;++j) {
        qg_expert_ref r; unsigned allocation;
        unsigned key=j<count?g->wait.value[j]:qg_expert_key(g->plan[g->pc].p.layer,ids[j-count]);
        memcpy(&r,data+j*sizeof(r),sizeof(r));
        if (r.spec.kind!=QG_BANK_EXPERT || r.spec.key!=key ||
            validate_record(g,r.spec,QG_FIXED_SLOTS,r.length,&allocation) || allocation!=r.length ||
            resident_slot(g,r.spec.key,QG_BANKS)!=QG_BANKS) return -1;
        staged[j]=(routed_stage_record){.spec=r.spec,.length=r.length};
        if (extended_source(g,&r,&staged[j].source)) return -1;
    }
    memcpy(b->stage,staged,total*sizeof(*staged));
    b->stage_remaining=total; b->filled=count;
    return 0;
}
static int routed_command(qx_dsp_context *ctx,graph *g,unsigned op,qg_request p,
                          const uint8_t *data,size_t bytes,void *out,size_t no) {
    if (!g || !g->running || g->wait.kind!=QG_NEED_EXPERTS || !g->batch ||
        p.id!=g->wait.ticket || p.layer!=g->epoch || g->pc!=g->wait.pc) return -1;
    if (g->running==QG_SLAB_START) {
        prefill_slab *s=g->slab;
        if (p.start!=s->base || p.dst!=s->layer || p.cols!=s->cursor || s->stage!=SLAB_GROUPED) return -1;
    } else if (p.start!=g->pos) return -1;
    unsigned layer=g->plan[g->pc].p.layer;
    if (op==QG_ROUTED_READY) {
        if (bytes || no!=4) return -1;
        if (g->running==QG_VERIFY_START || g->running==QG_REPLAY_START) {
            if (g->batch->filled) return -1;
            int rc=prepare_shared(ctx,g,layer);
            if (!rc) *(uint32_t *)out=1;
            return rc;
        }
        if (g->running!=QG_DECODE_START) return -1;
        uint64_t t0=QG_CLOCK_US();int rc=compute_ready(ctx,g,layer,out);
        if (!rc) g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-t0;
        return rc;
    }
    if (no!=sizeof(qg_layer_ack) || p.src!=g->batch->filled) return -1;
    if (p.flag==QG_PUBLISH_INLINE) return publish_layer(g,p,layer,data,bytes,out);
    if (p.flag!=QG_PUBLISH_SHARED || p.rows!=g->wait.count) return -1;
    return publish_stage(ctx,g,layer,data,bytes,out);
}

static routed_stage_record *stage_expert(graph *g,unsigned key) {
    if (g->batch && g->batch->stage_remaining)
        for (unsigned i=0;i<QG_RESUME_REFS;++i) {
            routed_stage_record *r=g->batch->stage+i;
            if ((r->data || r->source) && r->spec.key==key) return r;
        }
    return NULL;
}
static int stage_consumed(qx_dsp_context *ctx,graph *g,routed_stage_record *record) {
    record->data=NULL; record->source=0;
    return --g->batch->stage_remaining || !g->stage_lease.held ? 0 : finish_stage(ctx,g,0);
}
#ifdef __hexagon__
typedef struct {
    qx_dsp_context *ctx;
    graph *g;
    routed_stage_record *record[QG_RESUME_REFS];
    uint8_t id[QG_RESUME_REFS];
} staged_run;
static int consume_record(void *owner,unsigned i,const uint8_t *data) {
    staged_run *run=owner;
    graph *g=run->g;
    routed_stage_record *r=run->record[i];
    int rc;
    if (g->running==QG_SLAB_START) {
        if (g->slab->expert!=run->id[i]) return -1;
        /* One staged record covers the full expert, including its final tile. */
        rc=slab_apply_expert(run->ctx,g,run->id[i],data,r->spec.type,QG_SLAB_MAX,NULL);
    } else rc=expert(run->ctx,g,run->id[i],data,r->spec.type,0,r->length);
    if (!rc) rc=stage_consumed(run->ctx,g,r);
    if (rc) return rc;
    g->expert_cursor=run->id[i];
    ++g->resident_experts;
    return 0;
}
/* Build the ordered expert-to-token map once. Reuse all prepared gate
   inputs, including ones shared by nonadjacent subsets of the batch. */
static int run_expert_union(staged_run *run,const uint64_t *sources,unsigned n,int *handled) {
    graph *g=run->g;
    qx_dsp_context *ctx=run->ctx;
    if (!g->count || g->count>QG_MTP_RESIDENT_ROWS || !g->batch->gate_rows ||
        (g->running!=QG_DECODE_START && g->running!=QG_VERIFY_START && g->running!=QG_REPLAY_START)) return 0;
    _Static_assert(QG_MTP_RESIDENT_ROWS<=QX_EXPERT_INPUTS,"expert union input width");
    unsigned index[QG_MTP_RESIDENT_ROWS];
    float *output[QG_MTP_RESIDENT_ROWS];
    for (unsigned j=0;j<g->count;++j) { index[j]=j;output[j]=g->rows[j].result; }
    qx_expert_route routes[QG_RESUME_REFS];
    for (unsigned i=0;i<n;++i) {
        qx_expert_route *r=routes+i;
        r->count=0;
        for (unsigned j=0;j<g->count;++j) {
            const token_row *row=g->rows+j;
            for (unsigned k=0;k<QG_TOP;++k) if (row->experts[k]==run->id[i]) {
                r->pick[r->count]=j;
                r->scale[r->count++]=row->route[k];
                break;
            }
        }
        if (!r->count) return 0;
    }
    uint64_t start=qx_dsp_ticks();
    prepare_expert_inputs(g);
    const qx_int_row *rows=prepared_gate(ctx,g->batch,g->count,index,g->count);
    unsigned done=0;
    int rc=qx_dsp_expert_union(ctx,sources,n,run->record[0]->length,routes,rows,output,&done);
    qx_dsp_count_total(ctx,QX_KERNEL_EXPERT,start);
    if (rc || done) *handled=1;
    if (rc) return rc;
    for (unsigned i=0;i<done;++i) {
        if ((rc=stage_consumed(ctx,g,run->record[i]))) return rc;
        g->expert_cursor=run->id[i];
        ++g->resident_experts;
    }
    if (done && qx_dsp_workspace_bytes(ctx)>g->peak_vtcm) g->peak_vtcm=qx_dsp_workspace_bytes(ctx);
    return 0;
}
/* A group can arrive in router order, including records after an expert
   already held in a bank. Only take the next uninterrupted run in the
   plan's numerical order. Never skip a READY merge or a resident entry. */
static int stream_stage(qx_dsp_context *ctx,graph *g,routed_stage_record *first,unsigned e,int *handled) {
    staged_run run={.ctx=ctx,.g=g};
    uint64_t sources[QG_RESUME_REFS];
    prefill_slab *s=g->running==QG_SLAB_START?g->slab:NULL;
    unsigned layer=s?s->layer:g->plan[g->pc].p.layer,n=0,rows=0;
    for (;e<QG_EXPERTS && n<g->batch->stage_remaining;++e) {
        if (!resident_expert_selected(g,e)) continue;
        /* Check for a yield between records. A single hot expert can
           exceed the grouping limit and still use just one DMA slot. */
        if (s && n && rows+s->counts[e]>4*QX_PREFILL_MAX_ROWS) break;
        routed_stage_record *r=n?stage_expert(g,qg_expert_key(layer,e)):first;
        if (!r || !r->source || r->length!=first->length ||
            r->spec.type[0]!=QX_TYPE_Q2_K_TILED || r->spec.type[1]!=QX_TYPE_Q2_K_TILED ||
            r->spec.type[2]!=QX_TYPE_Q3_K_TILED) break;
        if (s) rows+=s->counts[e];
        run.record[n]=r;run.id[n]=(uint8_t)e;sources[n++]=r->source;
    }
    if (!s && n>=3) {
        int rc=run_expert_union(&run,sources,n,handled);
        if (rc || *handled) return rc;
    }
    return qx_dsp_record_stream(ctx,sources,n,first->length,rows,consume_record,&run,handled);
}
#endif
static int consume_stage_expert(qx_dsp_context *ctx,graph *g,routed_stage_record *record,unsigned expert_id) {
    uint64_t start=QG_CLOCK_US();
#ifdef __hexagon__
    if (record->source && g->batch->stage_remaining>1 && !g->stage_lease.held) {
        int handled=0;
        int rc=stream_stage(ctx,g,record,expert_id,&handled);
        if (handled) {
            g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-start;
            return rc;
        }
    }
#endif
    int rc=expert(ctx,g,expert_id,record->data,record->spec.type,record->source,record->length);
    if (rc) return rc;
    rc=stage_consumed(ctx,g,record);
    if (rc) return rc;
    g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-start;
    ++g->resident_experts;
    return 0;
}
