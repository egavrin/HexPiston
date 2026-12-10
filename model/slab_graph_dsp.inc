/* Each wait retains the current slab layer, panel cursor, and plan instruction. */
static int slab_wait(graph *g,unsigned kind,unsigned count,qg_slab_reply *reply) {
    if (g->ticket==UINT32_MAX) return -1;
    g->wait=(qg_reply){.kind=kind,.ticket=++g->ticket,.count=count,.pc=g->pc};
    reply->step=g->wait;
    return 0;
}

static int slab_ple(graph *g,qg_slab_reply *reply) {
    prefill_slab *s=g->slab;
    ple_rows(g,reply->ple_ids);
    unsigned missing=0;
    for (unsigned i=0;i<g->count*16;++i) {
        uint32_t key=reply->ple_ids[i];
        const uint8_t *raw=cached_ple(g,key);
        if (!raw) {
            s->ple_slots[missing]=i;
            s->ple_keys[missing]=key;
            reply->ple_ids[missing++]=key;
        } else {
            int rc=qx_dsp_decode_f32(8,raw,128,g->rows[i/16].mixed+128*(i%16));
            if (rc) return rc;
        }
    }
    if (missing) return slab_wait(g,QG_NEED_PLE,missing,reply);
    ++g->pc;
    return 0;
}

static int slab_step(qx_dsp_context *ctx,graph *g,qg_slab_reply *reply) {
    prefill_slab *s=g->slab;
    uint64_t start=QG_CLOCK_US();
    for (int progressed=0;;progressed=1) {
        if (progressed && QG_CLOCK_US()-start>=UINT64_C(4000000)) return slab_wait(g,QG_YIELD,0,reply);
        qg_request p={.layer=s->layer};
        int rc;
        if (s->stage==SLAB_PANELS) {
            if (s->cursor==s->count) rc=slab_groups(s,NULL);
            else {
                p.start=s->cursor;
                p.rows=s->count-s->cursor;
                if (p.rows>QG_CHUNK) p.rows=QG_CHUNK;
                rc=slab_panel(g,&p);
            }
        } else if (s->stage==SLAB_ROUTED) {
            rc=slab_save(g);
            if (!rc) {
                ++s->panels;
                if (s->cursor<s->count) g->pc=s->layer_pc;
            }
        } else if (s->stage==SLAB_GROUPED) {
            unsigned e=s->expert;
            if (e>QG_EXPERTS) {
                if (g->stage_lease.held) return -1;
                rc=slab_command(ctx,g,QG_SLAB_ADVANCE,&p,NULL,0,NULL,0);
                s->layer_pc=(g->pc+=2);
            } else {
                uint32_t key=qg_expert_key(s->layer,e);
                routed_stage_record *staged=stage_expert(g,key);
                p.src=e;
                p.id=resident_slot(g,key,QG_BANKS);
                if (!staged && p.id==QG_BANKS) {
                    if (g->stage_lease.held) return -1;
                    if (e==QG_EXPERTS) return suspend_decode(g,QG_NEED_BANK,&key,1,&reply->step);
                    g->expert_cursor=e;
                    return suspend_expert_group(g,s->layer,&reply->step);
                }
                uint64_t before=QG_CLOCK_US();
                if (staged) {
                    rc=slab_apply_expert(ctx,g,e,staged->data,staged->spec.type,QG_CHUNK);
                    if (!rc && s->expert!=e) rc=stage_consumed(g,staged);
                } else rc=slab_expert(ctx,g,&p,QG_CHUNK);
                if (!rc) {
                    g->service_us[QG_TIME_MOE]+=QG_CLOCK_US()-before;
                    g->resident_experts+=s->expert!=e;
                }
            }
        } else if ((s->stage==SLAB_COMPLETE && !s->want_head) ||
                   (s->stage==SLAB_OUTPUT && g->pc==g->plan_count)) {
            reply->step=(qg_reply){.kind=QG_DONE,.count=s->want_head,.pc=g->pc,
                                   .value={s->want_head?g->next_token:0,s->panels,g->resident_experts}};
            memcpy(reply->step.value+3,g->service_us,sizeof(g->service_us));
            reply->layer=s->layer; reply->cursor=s->count;
            rc=slab_command(ctx,g,QG_SLAB_CLOSE,&p,NULL,0,NULL,0);
            if (!rc) g->running=0;
            return rc;
        } else if (s->stage==SLAB_COMPLETE) {
            rc=slab_command(ctx,g,QG_SLAB_OUTPUT,&p,NULL,0,NULL,0);
        } else {
            if (g->pc>=g->plan_count) return -1;
            qg_instruction *ins=g->plan+g->pc;
            p=ins->p;
            if (ins->op==QG_PLE_ROWS) {
                rc=slab_ple(g,reply);
                if (!rc && reply->step.kind==QG_NEED_PLE) return 0;
            } else {
                if (ins->op==QG_COMPACT_EXPERT) return -1;
                if (ins->op==QG_COMPACT_MATRIX || ins->op==QG_COMPACT_PARAM) {
                    uint32_t key=ins->op==QG_COMPACT_MATRIX?p.layer:p.start;
                    p.id=resident_slot(g,key,p.id);
                    if (p.id==QG_BANKS) return suspend_decode(g,QG_NEED_BANK,&key,1,&reply->step);
                    ins->p.id=p.id;
                }
                rc=execute_instruction(ctx,g,ins->op,&p,NULL,0);
                if (!rc) ++g->pc;
            }
        }
        if (rc) return rc;
    }
}

static uint64_t slab_lease_generation(const graph *g) {
    return g->stage_lease.held?g->stage_generation:0;
}

static int slab_graph_command(qx_dsp_context *ctx,graph *g,unsigned op,qg_request p,
                              const uint8_t *data,size_t bytes,qg_slab_reply *reply) {
    prefill_slab *s=g->slab;
    if (!s || !g->plan || p.layer!=g->epoch || p.start!=s->base || p.rows!=s->count) return -1;
    if (op==QG_SLAB_START) {
        if (g->running || s->stage!=SLAB_PANELS || s->layer || s->cursor ||
            p.flag>1 || p.src || p.dst || p.cols || p.id || bytes) return -1;
        s->want_head=p.flag;
        start_plan(g,op);
    } else {
        const qg_reply *w=&g->wait;
        uint64_t generation;
        if (g->running!=QG_SLAB_START || !w->kind || p.src!=w->kind || p.id!=w->ticket ||
            p.dst!=s->layer || p.cols!=s->cursor || p.flag!=w->pc || g->pc!=w->pc ||
            bytes<sizeof(generation)) return -1;
        memcpy(&generation,data,sizeof(generation));
        if (generation!=slab_lease_generation(g)) return -1;
        data+=sizeof(generation); bytes-=sizeof(generation);
        if (w->kind==QG_NEED_PLE) {
            if (bytes!=136*w->count) return -1;
            for (unsigned i=0;i<w->count;++i) {
                unsigned slot=s->ple_slots[i];
                int rc=qx_dsp_decode_f32(8,data+136*i,128,g->rows[slot/16].mixed+128*(slot%16));
                if (rc) { g->poisoned=1;return rc; }
                remember_ple(g,s->ple_keys[i],data+136*i);
            }
            ++g->pc;
        } else {
            if (bytes) return -1;
            if (w->kind==QG_NEED_EXPERTS) {
                if (g->batch->filled!=w->count) return -1;
            } else if (w->kind==QG_NEED_BANK) {
                if (resident_slot(g,w->value[0],QG_BANKS)==QG_BANKS) return -1;
            } else if (w->kind!=QG_YIELD) return -1;
        }
    }
    g->wait.kind=0;
    memset(reply,0,sizeof(*reply));
    int rc=slab_step(ctx,g,reply);
    if (rc) g->poisoned=1;
    else if (g->running) {
        reply->layer=s->layer; reply->cursor=s->cursor;
        reply->generation=slab_lease_generation(g);
    }
    return rc;
}
