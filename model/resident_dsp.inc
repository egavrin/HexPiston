/* One plan entry reuses the same graph operation as prefill. The cursor advances only after success. */
static int install_plan(graph *g,qg_request p,const uint8_t *data,size_t bytes) {
    if (g->active || g->plan || p.flag!=1 || !p.id || !p.rows || p.rows>QG_PLAN_LIMIT ||
        bytes!=p.rows*sizeof(qg_instruction) || g->first || g->last!=39) return -1;
    qg_instruction *plan=malloc(bytes);
    if (!plan) return -2;
    memcpy(plan,data,bytes);
    unsigned trunk_count=0,layer=0,head_rows=0;
    for (unsigned i=0;i<p.rows;++i) {
        qg_instruction *s=plan+i;
        switch (s->op) {
        case QG_INJECT:
            if (i && plan[i-1].op==QG_COMPACT_EXPERT) { trunk_count=i+1;++layer; }
            break;
        case QG_HC_DOWN: case QG_HC_MIX: case QG_PLE_ROWS: break;
        case QG_COMPACT_MATRIX:
            if (s->p.layer>=QG_DENSE_KEYS || (s->p.flag!=0 && s->p.flag!=2)) goto invalid;
            if (s->p.flag) {
                if (layer!=40 || s->p.start!=head_rows || !s->p.rows || s->p.rows>QG_VOCAB-head_rows) goto invalid;
                head_rows+=s->p.rows;
            }
            break;
        case QG_COMPACT_PARAM:
            if (s->p.start>=QG_DENSE_KEYS || s->p.layer!=layer) goto invalid;
            break;
        case QG_COMPACT_EXPERT:
            if (layer>=40 || s->p.layer!=layer || !i || i+1==p.rows || plan[i+1].op!=QG_INJECT ||
                plan[i-1].op!=QG_COMPACT_PARAM || plan[i-1].p.src!=QG_ROUTER) goto invalid;
            break;
        default: goto invalid;
        }
    }
    if (layer!=40 || head_rows!=QG_VOCAB) goto invalid;
    if (!(g->batch=calloc(1,sizeof(*g->batch)))) { free(plan); return -2; }
#ifdef __hexagon__
    /* Optional. Allocation failure retains the ordinary prepared-row cache. */
    g->batch->gate_rows=memalign(128,2*QG_MTP_RESIDENT_ROWS*sizeof(qx_int_row));
#endif
    g->plan=plan; g->plan_count=p.rows; g->trunk_count=trunk_count; g->epoch=p.id; record_peak(g,0); return 0;
invalid:
    free(plan); return -1;
}
static unsigned resident_slot(const graph *g,unsigned key,unsigned hint) {
    if (hint<QG_BANKS && g->bank[hint].data && g->bank[hint].spec.key==key) return hint;
    int routed=key>=QG_DENSE_KEYS && (key-QG_DENSE_KEYS)%257!=QG_EXPERTS;
    /* Extended references and leased stages do not occupy DSP banks.
       Skip all 512 slots until a fallback upload actually installs one. */
    if (routed && !g->bank_bytes[1]) return QG_BANKS;
    unsigned first=routed?QG_FIXED_SLOTS:0,end=routed?QG_BANKS:QG_FIXED_SLOTS;
    for (unsigned i=first;i<end;++i) if (g->bank[i].data && g->bank[i].spec.key==key) return i;
    return QG_BANKS;
}
static int resident_inject_norm(qx_dsp_context *ctx,graph *g,unsigned end_pc) {
    if (!g->active || g->pc+1==end_pc) return 0;
    qg_instruction *next=g->plan+g->pc+1;
    if (next->op!=QG_COMPACT_PARAM || next->p.src!=QG_HC_NORM) return 0;
    unsigned slot=resident_slot(g,next->p.start,next->p.id);
    if (slot==QG_BANKS) return 0;
    compact_bank *b=g->bank+slot;
    /* A miss or invalid bank must take the original path after injection. */
    if (b->spec.kind!=QG_BANK_PARAM || b->spec.type[0]!=QG_HC_NORM || b->bytes!=QG_X*sizeof(float)) return 0;
    next->p.id=slot;
    b->used=++g->bank_clock;
    hyper_job job={.rows=g->rows,.count=g->count,.w=(const float *)b->data};
    graph_rows_run(ctx,4*g->count,inject_norm,&job);
    g->expert_cursor=0; g->pc+=2;
    return 1;
}
static int suspend_decode(graph *g,unsigned kind,const uint32_t *ids,unsigned count,qg_reply *reply) {
    if (g->ticket==UINT32_MAX || !count || count>16) return -1;
    g->wait=(qg_reply){.kind=kind,.ticket=++g->ticket,.count=count,.pc=g->pc};
    memcpy(g->wait.value,ids,count*4); *reply=g->wait; return 0;
}
static int begin_token(graph *g,const uint8_t *raw) {
    uint8_t input[4+2*QG_H];
    memcpy(input,&g->token,4); memcpy(input+4,raw,2*QG_H);
    qg_request p={.rows=1,.flag=2};
    return begin(g,&p,input,sizeof(input));
}
/* Return the HMX resource to FastRPC between long runs of resident instructions. */
#include "routed_dsp.inc"

static unsigned instruction_timer(unsigned op,const qg_request *p) {
    if (op==QG_COMPACT_MATRIX) return p->flag?QG_TIME_HEAD:QG_TIME_DENSE;
    if (op==QG_COMPACT_EXPERT) return QG_TIME_MOE;
    if (op==QG_COMPACT_PARAM) {
        if (p->src==QG_ROUTER) return QG_TIME_MOE;
        if (p->src==QG_GDN) return QG_TIME_GDN;
        if (p->src==QG_QSA) return QG_TIME_QSA;
    }
    return QG_TIME_COUNT;
}
static int execute_instruction(qx_dsp_context *ctx,graph *g,unsigned op,const qg_request *p,
                               void *output,size_t bytes,qsa_input *shared_input) {
    void *state=g;
    unsigned timer=instruction_timer(op,p);
    uint64_t start=timer<QG_TIME_COUNT?QG_CLOCK_US():0;
    QX_PROFILE_COMPUTE_BEGIN(ctx,timer<QG_TIME_COUNT,details);
    int rc=command_impl(ctx,&state,op,p,sizeof(*p),output,bytes,shared_input);
    if (!rc && timer<QG_TIME_COUNT) {
        uint64_t elapsed=QG_CLOCK_US()-start;
        g->service_us[timer]+=elapsed;
        QX_PROFILE_COMPUTE_END(ctx,details,elapsed);
    }
    return rc;
}
/* A resume can start inside a split Q projection or at a later QSA projection. */
static unsigned qsa_input_end(const graph *g,unsigned end_pc) {
    static const unsigned dst[]={QKV,KEY,VALUE,INDEX_Q,INDEX_K};
    static const unsigned rows[]={8192,512,512,512,128};
    unsigned pc=g->pc,projection=0;
    const qg_instruction *ins=g->plan+pc;
    if (g->count!=1 || ins->op!=QG_COMPACT_MATRIX || ins->p.src!=MIXED) return pc;
    while (projection<sizeof(dst)/sizeof(*dst) && dst[projection]!=ins->p.dst) ++projection;
    unsigned start=ins->p.start;
    if (start%QX_DENSE_PANEL) return pc;
    for (;projection<sizeof(dst)/sizeof(*dst);++projection) {
        do {
            if (pc>=end_pc || start>=rows[projection]) return g->pc;
            ins=g->plan+pc;
            const qg_request *p=&ins->p;
            if (ins->op!=QG_COMPACT_MATRIX || p->flag || p->src!=MIXED || p->cols!=QG_H ||
                p->dst!=dst[projection] || p->start!=start || !p->rows || p->rows%QX_DENSE_PANEL ||
                p->rows>rows[projection]-start) return g->pc;
            start+=p->rows;
            ++pc;
        } while (start<rows[projection]);
        start=0;
    }
    if (pc<end_pc && g->plan[pc].op==QG_COMPACT_PARAM && g->plan[pc].p.src==QG_QSA) return pc;
    return g->pc;
}

static int step_plan(qx_dsp_context *ctx,graph *g,qg_reply *reply,qsa_input *qsa) {
    void *state=g;
    uint64_t start=QG_CLOCK_US();
    unsigned progressed=0,qsa_end=0;
#ifdef __hexagon__
    /* Only consecutive operations in this uninterrupted run share inputs. */
    if (g->batch) g->batch->dense_next_pc=0;
#endif
    unsigned end_pc=g->running==QG_REPLAY_START?g->trunk_count:g->plan_count;
    while (g->pc<end_pc) {
        if (progressed && QG_CLOCK_US()-start>=UINT64_C(4000000)) {
            if (g->ticket==UINT32_MAX) return -1;
            g->wait=(qg_reply){.kind=QG_YIELD,.ticket=++g->ticket,.pc=g->pc};
            *reply=g->wait; return 0;
        }
        progressed=1;
        if (g->pc>=qsa_end) {
            if (qsa->input) {
                free(qsa->input);
                *qsa=(qsa_input){0};
            }
            qsa_end=qsa_input_end(g,end_pc);
        }
        qg_instruction *ins=g->plan+g->pc;
        qg_request p=ins->p;
        unsigned op=ins->op; uint32_t key=0;
        if (op==QG_INJECT && resident_inject_norm(ctx,g,end_pc)) continue;
        int with_bank=0,rc=0;
        if (op==QG_PLE_ROWS) {
            if (!g->count || g->count>QG_MTP_RESIDENT_ROWS) return -1;
            ple_rows(g,g->ple_ids);
            qg_reply panel={.kind=QG_NEED_PLE_PANEL,.pc=g->pc,.value={g->previous[0],g->previous[1]}};
            for (unsigned j=0;j<g->count;++j) for (unsigned h=0;h<16;++h) {
                const uint8_t *raw=cached_ple(g,g->ple_ids[16*j+h]);
                if (!raw) { panel.value[2+j]|=1u<<h;++panel.count; }
                else if (qx_dsp_decode_f32(8,raw,128,g->rows[j].mixed+h*128)) return -1;
            }
            if (panel.count) {
                if (g->ticket==UINT32_MAX) return -1;
                panel.ticket=++g->ticket;
                *reply=g->wait=panel;
                return 0;
            }
            ++g->pc;
            continue;
        }
        if (op==QG_COMPACT_EXPERT) {
            if (g->running==QG_DECODE_START && g->batch && !g->batch->checked) {
                unsigned n=layer_misses(ctx,g,p.layer,reply);
                if (n) return n==UINT32_MAX?-1:0;
            }
            unsigned e=g->expert_cursor;
            while (e<QG_EXPERTS && !resident_expert_selected(g,e)) ++e;
            g->expert_cursor=e; p.src=e; key=qg_expert_key(p.layer,e); with_bank=1;
            routed_stage_record *staged=stage_expert(g,key);
            if (staged) {
                rc=consume_stage_expert(ctx,g,staged,e);
                if (rc) return rc;
                ++g->expert_cursor;
                continue;
            }
            if (g->running!=QG_DECODE_START && g->batch && e<QG_EXPERTS &&
                resident_slot(g,key,p.id)==QG_BANKS)
                return suspend_expert_group(g,p.layer,reply);
        } else if (op==QG_COMPACT_MATRIX || op==QG_COMPACT_PARAM) {
            key=op==QG_COMPACT_MATRIX?p.layer:p.start; with_bank=1;
        }
        if (op==QG_COMPACT_EXPERT && p.src==QG_EXPERTS && g->batch && g->batch->shared_ready) {
            uint64_t t0=QG_CLOCK_US();
            for (unsigned j=0;j<g->count;++j)
                hyper_inject(g->rows[j].result,g->rows[j].shared,g->batch->shared_output+j*QG_H,QG_H);
            g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-t0;
            ++g->resident_experts;
            g->batch->shared_ready=g->batch->checked=g->expert_cursor=0;
            ++g->pc;
            continue;
        }
        int ready=op==QG_COMPACT_EXPERT && g->running==QG_DECODE_START && g->batch && g->batch->ready_mask;
        uint64_t merge_start=ready?QG_CLOCK_US():0;
        if (ready && merge_ready(g,p.src)) {
            g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-merge_start;
            if (p.src<QG_EXPERTS) { ++g->expert_cursor;continue; }
            g->expert_cursor=0;g->batch->checked=0;++g->pc;continue;
        }
        if (with_bank) {
            p.id=resident_slot(g,key,p.id);
            if (p.id==QG_BANKS) return suspend_decode(g,QG_NEED_BANK,&key,1,reply);
            ins->p.id=p.id;
        }
        uint32_t router_ids[QG_MTP_RESIDENT_ROWS*QG_TOP];
        int router=op==QG_COMPACT_PARAM && p.src==QG_ROUTER;
        rc=execute_instruction(ctx,g,op,&p,router?router_ids:NULL,router?g->count*QG_TOP*sizeof(*router_ids):0,
                               g->pc<qsa_end?qsa:NULL);
        if (rc) return rc;
        if (op==QG_COMPACT_EXPERT) {
            ++g->resident_experts;
            if (g->expert_cursor<QG_EXPERTS) { ++g->expert_cursor; continue; }
        }
        if (op==QG_COMPACT_EXPERT && g->batch) g->batch->checked=0;
        g->expert_cursor=0; ++g->pc;
    }
    if (g->stage_lease.held || (g->running!=QG_REPLAY_START && g->logit_rows!=QG_VOCAB)) return -1;
    qg_request end={0};
    int rc=command_impl(ctx,&state,QG_END,&end,sizeof(end),NULL,0,NULL);
    if (rc) return rc;
    *reply=(qg_reply){.kind=QG_DONE};
    if (g->running==QG_DECODE_START) {
        reply->count=1;
        reply->value[0]=g->next_token;
    } else if (g->running==QG_VERIFY_START) {
        g->mtp->resident_verified=1;
        reply->count=g->mtp->head_rows?g->mtp->head_rows:g->count;
        memcpy(reply->value,g->mtp->picks,reply->count*sizeof(*g->mtp->picks));
        reply->value[QG_VERIFY_LOGITS]=g->mtp->head_logits;
        if (mtp_prefix_available(g)) reply->value[QG_VERIFY_CAPABILITIES]=QG_VERIFY_CAN_COMMIT_PREFIX;
        else mtp_release_prefix(g);
    }
    memcpy(reply->value+reply->count,g->service_us,sizeof(g->service_us));
    if (g->running!=QG_DECODE_START)
        reply->value[reply->count+2*QG_TIME_COUNT]=g->resident_experts;
    g->running=0; return 0;
}
static void start_plan(graph *g,unsigned op) {
    memset(g->service_us,0,sizeof(g->service_us));
    g->running=op;
    g->pc=g->expert_cursor=g->resident_experts=0;
}

static int decode_command(qx_dsp_context *ctx,graph *g,unsigned op,qg_request p,
                          const uint8_t *data,size_t bytes,qg_reply *reply) {
    mtp_state *s=g->mtp;
    if (!g->plan || p.layer!=g->epoch || p.start!=g->pos || g->pos>=g->limit || g->poisoned) return -1;
    if (op==QG_DECODE_START) {
        if (g->running || g->active || bytes || p.id>=QG_VOCAB ||
            (s && (s->verifying || s->marked || s->drafting || s->replay_limit))) return -1;
        start_plan(g,op);
        g->token=p.id;
        unsigned slot=p.id%QG_TOKEN_CACHE;
        if (g->tokens[slot].key!=p.id+1) return suspend_decode(g,QG_NEED_TOKEN,&p.id,1,reply);
        if (begin_token(g,g->tokens[slot].raw)) { g->poisoned=1; return -1; }
    } else if (op==QG_VERIFY_START || op==QG_REPLAY_START) {
        if (!s || !g->trunk_count || g->running || g->active || s->marked || s->drafting || p.flag!=2 ||
            !p.rows || p.rows>QG_MTP_RESIDENT_ROWS || bytes!=p.rows*(4+2*QG_H)) return -1;
        if (op==QG_VERIFY_START) {
            if (s->resident_verified || p.rows<2 || p.rows!=s->verifying || s->mark_pos!=g->pos) return -1;
        } else {
            if (p.rows>s->replay_limit) return -1;
            for (unsigned j=0;j<p.rows;++j) {
                uint32_t token;
                memcpy(&token,data+j*4,4);
                if (token!=g->rows[j].token) return -1;
            }
        }
        int rc=begin(g,&p,data,bytes);
        if (rc) { g->poisoned=1; return rc; }
        if (op==QG_VERIFY_START) {
            s->prefix=malloc(sizeof(*s->prefix));
            if (s->prefix) {
                s->prefix->layers=0;
                record_peak(g,0);
            }
        }
        s->replay_limit=0;
        start_plan(g,op);
    } else {
        const qg_reply *w=&g->wait;
        if (!g->running || op!=g->running+1 || !w->kind || p.id!=w->ticket || p.src!=w->kind ||
            p.rows!=w->count) return -1;
        if (w->kind==QG_NEED_TOKEN) {
            if (bytes!=2*QG_H) return -1;
            if (begin_token(g,data)) { g->poisoned=1; return -1; }
        } else if (w->kind==QG_NEED_PLE_PANEL) {
            if (w->pc!=g->pc || bytes!=136*w->count || g->count>QG_MTP_RESIDENT_ROWS) return -1;
            unsigned i=0;
            for (unsigned j=0;j<g->count;++j) for (unsigned h=0;h<16;++h) {
                if (!(w->value[2+j]&(1u<<h))) continue;
                if (i>=w->count || qx_dsp_decode_f32(8,data+i*136,128,g->rows[j].mixed+h*128)) return -1;
                remember_ple(g,g->ple_ids[16*j+h],data+i*136);
                ++i;
            }
            if (i!=w->count) return -1;
            ++g->pc;
        } else if (w->kind==QG_NEED_BANK) {
            if (bytes || resident_slot(g,w->value[0],QG_BANKS)==QG_BANKS) return -1;
        } else if (w->kind==QG_NEED_EXPERTS) {
            if (!g->batch || w->pc!=g->pc) return -1;
            /* A resume with references publishes the whole wait. Without bytes, inline publishes did it. */
            if (bytes && resume_refs(g,data,bytes)) return -1;
            if (g->batch->filled!=w->count) return -1;
            /* A hot first pair skipped READY. When the host is fetching
               a missing suffix, use this same RPC to cover that gap. */
            if (bytes && w->value[QG_REPLY_SAME_LAYER] && w->value[QG_REPLY_READY] &&
                !g->batch->shared_ready && g->batch->stage_remaining<w->count+w->value[QG_REPLY_PREDICT]) {
                int rc=prepare_shared(ctx,g,g->plan[g->pc].p.layer);
                if (rc) { g->poisoned=1; return rc; }
            }
        } else if (w->kind==QG_YIELD) {
            if (bytes || w->pc!=g->pc) return -1;
        } else return -1;
    }
    g->wait.kind=0;
#ifdef __hexagon__
    if (s && s->prefix) {
        ctx->heap_owner=g;
        ctx->release_optional_heap=mtp_release_prefix;
    }
#endif
    qsa_input qsa={0};
    int rc=step_plan(ctx,g,reply,&qsa);
    free(qsa.input);
#ifdef __hexagon__
    ctx->release_optional_heap=NULL;
    ctx->heap_owner=NULL;
#endif
    if (rc) g->poisoned=1;
    else if (g->stage_lease.held) reply->pc|=QG_REPLY_STAGE_HELD;
    return rc;
}
#include "slab_graph_dsp.inc"

/* All four resident plans suspend between expert groups. Retain the
   workspace just for these short refills. Yields and errors release it. */
static int graph_keeps_workspace(const graph *g) {
    return g && !g->poisoned && g->wait.kind==QG_NEED_EXPERTS &&
           (g->running==QG_DECODE_START || g->running==QG_SLAB_START ||
            g->running==QG_VERIFY_START || g->running==QG_REPLAY_START);
}
static int graph_command(qx_dsp_context *ctx,void **state,uint32_t op,const void *input,size_t ni,void *output,size_t no) {
    if (!state || !input || ni<sizeof(qg_request) || (no && !output)) return -1;
    graph *g=*state;
    qg_request p; memcpy(&p,input,sizeof(p));
    const uint8_t *data=(const uint8_t *)input+sizeof(p);
    size_t bytes=ni-sizeof(p);
    if (g && g->poisoned) return -1;
#ifdef __hexagon__
    if (g && g->unflushed) ctx->stream_dma=NULL;
#endif
    if (g && g->mtp && op!=QG_MEMORY &&
        ((g->mtp->replay_limit && op!=QG_REPLAY_START) ||
         (g->mtp->resident_verified && op!=QG_VERIFY_COMMIT && op!=QG_VERIFY_REWIND &&
          op!=QG_VERIFY_PREFIX_COMMIT))) return -1;
    if (op==QG_SLAB_START || op==QG_SLAB_RESUME)
        return !g || no!=sizeof(qg_slab_reply)?-1:slab_graph_command(ctx,g,op,p,data,bytes,output);
    if (op>=QG_SLAB_OPEN && op<=QG_SLAB_CLOSE)
        return !g || g->running?-1:slab_command(ctx,g,op,&p,data,bytes,output,no);
    if (op==QG_ROUTED_READY || op==QG_ROUTED_PUBLISH)
        return routed_command(ctx,g,op,p,data,bytes,output,no);
    if (g && g->slab && !g->running && op!=QG_MEMORY && op!=QG_COMPACT_DROP && op!=QG_COMPACT_UPLOAD) {
        if (g->slab->stage!=SLAB_PANEL_ACTIVE && g->slab->stage!=SLAB_OUTPUT) return -1;
        if (op!=QG_COMPACT_MATRIX && op!=QG_COMPACT_PARAM && op!=QG_HC_DOWN && op!=QG_HC_MIX &&
            op!=QG_INJECT && op!=QG_PLE_ROWS && op!=QG_PLE_EMBED && op!=QG_ARGMAX) return -1;
    }
    if (op==QG_INSTALL_PLAN) return !g || no?-1:install_plan(g,p,data,bytes);
    if (op==QG_DECODE_START || op==QG_DECODE_RESUME || (op>=QG_VERIFY_START && op<=QG_REPLAY_RESUME))
        return !g || no!=sizeof(qg_reply)?-1:decode_command(ctx,g,op,p,data,bytes,output);
    if (g && g->running && op!=QG_MEMORY) {
        if (g->poisoned || g->wait.kind!=QG_NEED_BANK) return -1;
        if (op!=QG_COMPACT_DROP && op!=QG_FIXED_WINDOW) {
            if (op!=QG_COMPACT_UPLOAD || bytes<sizeof(qg_bank_spec)) return -1;
            qg_bank_spec spec; memcpy(&spec,data,sizeof(spec));
            if (spec.key!=g->wait.value[0]) return -1;
        }
    }
    return command_impl(ctx,state,op,input,ni,output,no,NULL);
}
int qx_dsp_graph_command(qx_dsp_context *ctx,void **state,uint32_t op,const void *input,size_t ni,void *output,size_t no) {
#ifdef __hexagon__
    const graph *g=state?*state:NULL;
    if (ctx) ctx->verifying=(op==QG_VERIFY_START || op==QG_REPLAY_START ||
                             (g && (g->running==QG_VERIFY_START || g->running==QG_REPLAY_START)));
#endif
    int rc=graph_command(ctx,state,op,input,ni,output,no);
    int keep=!rc && graph_keeps_workspace(*state);
#ifdef __hexagon__
    if (ctx) {
        ctx->verifying=0;
        ctx->keep_workspace=keep;
    }
#else
    (void)keep;
#endif
    return rc;
}
