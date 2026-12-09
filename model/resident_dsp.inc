/* One plan entry reuses the same graph operation as prefill. The cursor advances only after success. */
static int install_plan(graph *g,qg_request p,const uint8_t *data,size_t bytes) {
    if (g->active || g->plan || p.flag>1 || !p.id || !p.rows || p.rows>QG_PLAN_LIMIT ||
        bytes!=p.rows*sizeof(qg_instruction) || g->first || g->last!=39) return -1;
    qg_instruction *plan=malloc(bytes);
    if (!plan) return -2;
    memcpy(plan,data,bytes);
    for (unsigned i=0;i<p.rows;++i) {
        qg_instruction *s=plan+i;
        switch (s->op) {
        case QG_HC_DOWN: case QG_HC_MIX: case QG_INJECT: case QG_PLE_ROWS: break;
        case QG_COMPACT_MATRIX:
            if (s->p.layer>=QG_DENSE_KEYS || (s->p.flag!=0 && s->p.flag!=2)) goto invalid;
            break;
        case QG_COMPACT_PARAM: if (s->p.start>=QG_DENSE_KEYS) goto invalid; break;
        case QG_COMPACT_EXPERT:
            if (s->p.layer>=40 || !i || plan[i-1].op!=QG_COMPACT_PARAM || plan[i-1].p.src!=QG_ROUTER) goto invalid;
            break;
        default: goto invalid;
        }
    }
    if (p.flag && !(g->batch=calloc(1,sizeof(*g->batch)))) { free(plan); return -2; }
    g->plan=plan; g->plan_count=p.rows; g->epoch=p.id; record_peak(g,0); return 0;
invalid:
    free(plan); return -1;
}
static unsigned resident_slot(const graph *g,unsigned key,unsigned hint) {
    if (hint<QG_BANKS && g->bank[hint].data && g->bank[hint].spec.key==key) return hint;
    int routed=key>=QG_DENSE_KEYS && (key-QG_DENSE_KEYS)%257!=QG_EXPERTS;
    unsigned first=routed?QG_FIXED_SLOTS:0,end=routed?QG_BANKS:QG_FIXED_SLOTS;
    for (unsigned i=first;i<end;++i) if (g->bank[i].data && g->bank[i].spec.key==key) return i;
    return QG_BANKS;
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
static int step_plan(qx_dsp_context *ctx,graph *g,qg_reply *reply) {
    void *state=g;
    uint64_t start=QG_CLOCK_US();
    unsigned progressed=0;
    while (g->pc<g->plan_count) {
        if (progressed && QG_CLOCK_US()-start>=UINT64_C(4000000)) {
            if (g->ticket==UINT32_MAX) return -1;
            g->wait=(qg_reply){.kind=QG_YIELD,.ticket=++g->ticket,.pc=g->pc};
            *reply=g->wait; return 0;
        }
        progressed=1;
        qg_instruction *ins=g->plan+g->pc;
        qg_request p=ins->p;
        unsigned op=ins->op; uint32_t key=0;
        int with_bank=0,rc=0;
        if (op==QG_PLE_ROWS) {
            ple_rows(g,g->ple_ids);
            uint32_t missing[16]; unsigned n=0;
            for (unsigned h=0;h<16;++h) {
                const uint8_t *raw=cached_ple(g,g->ple_ids[h]);
                if (!raw) { g->ple_missing[n]=h; missing[n++]=g->ple_ids[h]; }
                else if (qx_dsp_decode_f32(8,raw,128,g->rows[0].mixed+h*128)) return -1;
            }
            if (n) return suspend_decode(g,QG_NEED_PLE,missing,n,reply);
            ++g->pc; continue;
        }
        if (op==QG_COMPACT_EXPERT) {
            if (g->batch && !g->batch->checked) {
                unsigned n=layer_misses(g,p.layer,reply);
                if (n) return n==UINT32_MAX?-1:0;
            }
            unsigned e=g->expert_cursor;
            while (e<QG_EXPERTS) {
                unsigned k=0;
                while (k<QG_TOP && g->rows[0].experts[k]!=e) ++k;
                if (k<QG_TOP) break;
                ++e;
            }
            g->expert_cursor=e; p.src=e; key=qg_expert_key(p.layer,e); with_bank=1;
        } else if (op==QG_COMPACT_MATRIX || op==QG_COMPACT_PARAM) {
            key=op==QG_COMPACT_MATRIX?p.layer:p.start; with_bank=1;
        }
        uint64_t merge_start=0;
        if (op==QG_COMPACT_EXPERT && g->batch && g->batch->ready_mask) merge_start=QG_CLOCK_US();
        if (op==QG_COMPACT_EXPERT && g->batch && g->batch->ready_mask && merge_ready(g,p.src)) {
            g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-merge_start;
            if (p.src<QG_EXPERTS) { ++g->expert_cursor;continue; }
            g->expert_cursor=0;g->batch->checked=0;++g->pc;continue;
        }
        if (with_bank) {
            p.id=resident_slot(g,key,p.id);
            if (p.id==QG_BANKS) return suspend_decode(g,QG_NEED_BANK,&key,1,reply);
            ins->p.id=p.id;
        }
        uint32_t router_ids[QG_TOP];
        int router=op==QG_COMPACT_PARAM && p.src==QG_ROUTER;
        unsigned timer=instruction_timer(op,&p);uint64_t t0=timer<QG_TIME_COUNT?QG_CLOCK_US():0;
        rc=command_impl(ctx,&state,op,&p,sizeof(p),router?router_ids:NULL,router?sizeof(router_ids):0);
        if (rc) return rc;
        if (timer<QG_TIME_COUNT) g->service_us[timer]+=QG_CLOCK_US()-t0;
        if (op==QG_COMPACT_EXPERT && g->expert_cursor<QG_EXPERTS) { ++g->expert_cursor; continue; }
        if (op==QG_COMPACT_EXPERT && g->batch) g->batch->checked=0;
        g->expert_cursor=0; ++g->pc;
    }
    if (g->logit_rows!=QG_VOCAB) return -1;
    qg_request end={0};
    int rc=command_impl(ctx,&state,QG_END,&end,sizeof(end),NULL,0);
    if (rc) return rc;
    *reply=(qg_reply){.kind=QG_DONE,.count=1,.value={g->next_token}};
    memcpy(reply->value+1,g->service_us,sizeof(g->service_us));
    g->running=0; return 0;
}
static int decode_command(qx_dsp_context *ctx,graph *g,unsigned op,qg_request p,
                          const uint8_t *data,size_t bytes,qg_reply *reply) {
    if ((g->mtp && (g->mtp->verifying || g->mtp->marked || g->mtp->drafting)) ||
        !g->plan || p.layer!=g->epoch || p.start!=g->pos || g->pos>=g->limit || g->poisoned) return -1;
    if (op==QG_DECODE_START) {
        if (g->running || g->active || bytes || p.id>=QG_VOCAB) return -1;
        memset(g->service_us,0,sizeof(g->service_us));
        g->running=1; g->pc=g->expert_cursor=0; g->token=p.id;
        unsigned slot=p.id%QG_TOKEN_CACHE;
        if (g->tokens[slot].key!=p.id+1) return suspend_decode(g,QG_NEED_TOKEN,&p.id,1,reply);
        if (begin_token(g,g->tokens[slot].raw)) { g->poisoned=1; return -1; }
    } else {
        const qg_reply *w=&g->wait;
        if (!g->running || !w->kind || p.id!=w->ticket || p.src!=w->kind || p.rows!=w->count) return -1;
        if (w->kind==QG_NEED_TOKEN) {
            if (bytes!=2*QG_H) return -1;
            if (begin_token(g,data)) { g->poisoned=1; return -1; }
        } else if (w->kind==QG_NEED_PLE) {
            if (bytes!=136*w->count) return -1;
            for (unsigned i=0;i<w->count;++i) {
                if (qx_dsp_decode_f32(8,data+i*136,128,g->rows[0].mixed+128*g->ple_missing[i])) return -1;
                remember_ple(g,w->value[i],data+i*136);
            }
            ++g->pc;
        } else if (w->kind==QG_NEED_BANK) {
            if (bytes || resident_slot(g,w->value[0],QG_BANKS)==QG_BANKS) return -1;
        } else if (w->kind==QG_NEED_EXPERTS) {
            if (bytes || !g->batch || g->batch->filled!=w->count || w->pc!=g->pc) return -1;
        } else if (w->kind==QG_YIELD) {
            if (bytes || w->pc!=g->pc) return -1;
        } else return -1;
    }
    g->wait.kind=0;
    int rc=step_plan(ctx,g,reply);
    if (rc) g->poisoned=1;
    return rc;
}
int qx_dsp_graph_command(qx_dsp_context *ctx,void **state,uint32_t op,const void *input,size_t ni,void *output,size_t no) {
    if (!state || !input || ni<sizeof(qg_request) || (no && !output)) return -1;
    graph *g=*state;
    qg_request p; memcpy(&p,input,sizeof(p));
    const uint8_t *data=(const uint8_t *)input+sizeof(p);
    size_t bytes=ni-sizeof(p);
    if (g && g->poisoned) return -1;
    if (op>=QG_SLAB_OPEN && op<=QG_SLAB_CLOSE)
        return !g || g->running?-1:slab_command(ctx,g,op,&p,data,bytes,output,no);
    if (g && g->slab && op!=QG_MEMORY && op!=QG_COMPACT_DROP && op!=QG_COMPACT_UPLOAD && op!=QG_COMPACT_MAP) {
        if (g->slab->stage!=SLAB_PANEL_ACTIVE && g->slab->stage!=SLAB_OUTPUT) return -1;
        if (op!=QG_COMPACT_MATRIX && op!=QG_COMPACT_PARAM && op!=QG_HC_DOWN && op!=QG_HC_MIX &&
            op!=QG_INJECT && op!=QG_PLE_ROWS && op!=QG_PLE_EMBED && op!=QG_ARGMAX) return -1;
    }
    if (op==QG_ROUTED_READY || op==QG_ROUTED_PUBLISH)
        return routed_command(ctx,g,op,p,data,bytes,output,no);
    if (op==QG_INSTALL_PLAN) return !g || no?-1:install_plan(g,p,data,bytes);
    if (op==QG_DECODE_START || op==QG_DECODE_RESUME)
        return !g || no!=sizeof(qg_reply)?-1:decode_command(ctx,g,op,p,data,bytes,output);
    if (g && g->running && op!=QG_MEMORY) {
        if (g->poisoned || g->wait.kind!=QG_NEED_BANK) return -1;
        if (op!=QG_COMPACT_DROP) {
            if ((op!=QG_COMPACT_UPLOAD && op!=QG_COMPACT_MAP) || bytes<sizeof(qg_bank_spec)) return -1;
            qg_bank_spec spec; memcpy(&spec,data,sizeof(spec));
            if (spec.key!=g->wait.value[0]) return -1;
        }
    }
    return command_impl(ctx,state,op,input,ni,output,no);
}
