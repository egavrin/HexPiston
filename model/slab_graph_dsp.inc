/* Each wait retains the current slab layer, panel cursor, and plan instruction. */
static int slab_wait(graph *g,unsigned kind,unsigned count,qg_slab_reply *reply) {
    if (g->ticket==UINT32_MAX) return -1;
    g->wait=(qg_reply){.kind=kind,.ticket=++g->ticket,.count=count,.pc=g->pc};
    reply->step=g->wait;
    return 0;
}

static token_row *slab_ple_buffer(graph *g) {
    return slab_group_rows(g,g->slab->ple_panel);
}

static void slab_ple_advance(graph *g) {
    prefill_slab *s=g->slab;
    /* Every panel has its own read ticket at the same group cursor and PC. */
    if (s->phase==SLAB_PREFIX && ++s->ple_panel<s->group_panels) return;
    s->ple_panel=0;
    ++g->pc;
}

static int slab_ple(graph *g,qg_slab_reply *reply) {
    prefill_slab *s=g->slab;
    token_row *rows=slab_ple_buffer(g),*saved=g->rows;
    g->rows=rows;
    if (s->ple_panel) slab_position(g,s->cursor+s->ple_panel*QG_CHUNK);
    ple_rows(g,reply->ple_ids);
    if (s->ple_panel) slab_position(g,s->cursor);
    g->rows=saved;
    unsigned missing=0;
    for (unsigned i=0;i<g->count*16;++i) {
        uint32_t key=reply->ple_ids[i];
        const uint8_t *raw=cached_ple(g,key);
        if (!raw) {
            s->ple_slots[missing]=i;
            s->ple_keys[missing]=key;
            reply->ple_ids[missing++]=key;
        } else {
            int rc=qx_dsp_decode_f32(8,raw,128,rows[i/16].mixed+128*(i%16));
            if (rc) return rc;
        }
    }
    if (missing) return slab_wait(g,QG_NEED_PLE,missing,reply);
    slab_ple_advance(g);
    return 0;
}

#ifdef QG_WIDE_PREFILL
/* Before attention, run row-local instructions and advance PLE in token order. */
static int slab_group_prefix(const graph *g) {
    unsigned attention=g->slab->layer%4==3?QG_QSA:QG_GDN;
    for (unsigned pc=g->pc;pc<g->plan_count;++pc) {
        const qg_instruction *ins=g->plan+pc;
        switch (ins->op) {
        case QG_HC_DOWN: case QG_HC_MIX: case QG_PLE_ROWS: break;
        case QG_COMPACT_MATRIX: if (ins->p.flag) return 0; break;
        case QG_COMPACT_PARAM:
            if (ins->p.src==attention) return 1;
            if (ins->p.src!=QG_HC_NORM && ins->p.src!=QG_PLE) return 0;
            break;
        default: return 0;
        }
    }
    return 0;
}
#endif

static int slab_group_suffix(const qg_instruction *ins) {
    switch (ins->op) {
    case QG_INJECT: case QG_HC_DOWN: case QG_HC_MIX: return 1;
    case QG_COMPACT_MATRIX: return !ins->p.flag;
    case QG_COMPACT_PARAM: return ins->p.src==QG_HC_NORM;
    default: return 0;
    }
}

#if defined(__HVX__)
/* Consume the whole mixer at plan index at: norm, down projection, its
   gates, the up projection and the mix, only if all three banks are
   resident. An injection just before at joins the same pass. The FP32
   normalized rows never leave this pass. A miss must still stop at the
   original instruction. */
static int slab_mixer(qx_dsp_context *ctx,graph *g,unsigned at) {
    _Static_assert(!(offsetof(token_row,down)%128 || offsetof(token_row,mixed)%128 ||
                     offsetof(token_row,result)%128),"unaligned hyperconnection rows");
    prefill_slab *s=g->slab;
    unsigned m=s->group_panels*QG_CHUNK;
    int inject=at!=g->pc;
    if (!s->direct_rows || m>QX_GRAPH_MAX_ROWS ||
        (s->phase!=SLAB_PREFIX && s->phase!=SLAB_SUFFIX) || s->panel || at+4>=g->plan_count) return 0;
    qg_instruction *norm=g->plan+at,*next=norm+1;
    qg_request *p=&next->p,*q=&next[2].p;
    if (norm->op!=QG_COMPACT_PARAM || norm->p.src!=QG_HC_NORM ||
        next->op!=QG_COMPACT_MATRIX || next[1].op!=QG_HC_DOWN || p->flag || p->start || p->cols!=QG_X ||
        p->rows!=260 || p->src!=NORMAL || p->dst!=DOWN ||
        next[2].op!=QG_COMPACT_MATRIX || q->flag || !slab_mix_only(g,at+3,q)) return 0;
    unsigned id=resident_slot(g,norm->p.start,norm->p.id);
    unsigned slot=resident_slot(g,p->layer,p->id),up=resident_slot(g,q->layer,q->id);
    if (id==QG_BANKS || slot==QG_BANKS || up==QG_BANKS) return 0;
    compact_bank *a=g->bank+id,*b=g->bank+slot,*c=g->bank+up;
    unsigned type=b->spec.type[0],mix=c->spec.type[0];
    if (a->spec.kind!=QG_BANK_PARAM || a->spec.type[0]!=QG_HC_NORM || a->bytes!=QG_X*4 ||
        b->spec.kind!=QG_BANK_MATRIX || b->spec.rows!=260 || b->spec.cols!=QG_X || b->head.version ||
        b->bytes!=260*qx_dsp_row_bytes(type,QG_X) ||
        (b->dense_version && (b->dense_version!=QX_DENSE_V1 || type!=8)) ||
        c->spec.kind!=QG_BANK_MATRIX || c->spec.rows!=QG_X || c->spec.cols!=256 || c->head.version ||
        c->dense_version || (mix!=30 && mix!=QX_TYPE_Q4_K_TILED) ||
        c->bytes!=QG_X*qx_dsp_row_bytes(mix,256)) return 0;
    qx_hyper_row input[QX_GRAPH_MAX_ROWS];
    const float *down[QX_GRAPH_MAX_ROWS];
    float *mixed[QX_GRAPH_MAX_ROWS];
    for (unsigned i=0;i<s->group_panels;++i) {
        token_row *rows=slab_group_rows(g,i);
        slab_row *raw=s->pages[s->cursor/QG_CHUNK+i];
        for (unsigned j=0;j<QG_CHUNK;++j) {
            unsigned r=i*QG_CHUNK+j;
            input[r]=(qx_hyper_row){.hyper=raw[j].hyper,.result=inject?rows[j].result:NULL,.down=rows[j].down};
            down[r]=rows[j].down;
            mixed[r]=rows[j].mixed;
        }
    }
    uint64_t start=QG_CLOCK_US();
    QX_PROFILE_COMPUTE_BEGIN(ctx,1,details);
    const float *gain=(const float *)a->data;
    int rc=qx_dsp_hyper_down(ctx,b->dense_version?QX_TYPE_Q8_0_TILED:type,m,input,gain,b->data);
    /* Only the RMS factors remain. No later instruction can retry the mix. */
    if (rc>0 && qx_dsp_tiled_mix(ctx,mix,m,down,c->data,input,gain,mixed)<=0) rc=-1;
    if (rc>0) {
        uint64_t elapsed=QG_CLOCK_US()-start;
        g->service_us[QG_TIME_DENSE]+=elapsed;
        QX_PROFILE_COMPUTE_END(ctx,details,elapsed);
        unsigned workspace=qx_dsp_workspace_bytes(ctx);
        if (workspace>g->peak_vtcm) g->peak_vtcm=workspace;
        a->used=++g->bank_clock;
        b->used=++g->bank_clock;
        c->used=++g->bank_clock;
        norm->p.id=id;
        p->id=slot;
        q->id=up;
        s->mix_done=1;
#ifdef QX_PREFILL_PROFILE
        s->dense_staged+=2;
#endif
    }
    return rc;
}
#endif

static int slab_instruction(qx_dsp_context *ctx,graph *g,unsigned op,const qg_request *p,token_row *rows) {
    token_row *saved=g->rows;
    g->rows=rows;
    int rc;
    if (op==QG_COMPACT_PARAM && p->src==QG_PLE) {
        QX_PROFILE_START(ctx,ple);
        rc=execute_instruction(ctx,g,op,p,NULL,0,NULL);
        QX_PROFILE_END(ctx,ple,QX_DSP_PLE);
    } else rc=execute_instruction(ctx,g,op,p,NULL,0,NULL);
    g->rows=saved;
    return rc;
}

#ifdef QX_PREFILL_PROFILE
static void capture_slab_groups(qg_prefill_capture *capture,prefill_slab *s) {
    memcpy(capture->groups[s->layer],s->counts,sizeof(s->counts));
    if (s->layer!=capture->layer) return;
    for (unsigned i=0;i<s->count;++i) {
        const slab_row *row=slab_at(s,i);
        capture->tokens[i]=row->token;
        memcpy(capture->experts[i],row->expert,sizeof(row->expert));
        memcpy(capture->scales[i],row->route,sizeof(row->route));
        capture->scales[i][QG_TOP]=row->shared;
        memcpy(capture->inputs[i],row->input,sizeof(row->input));
    }
}
#endif

static int slab_step(qx_dsp_context *ctx,graph *g,qg_slab_reply *reply) {
    prefill_slab *s=g->slab;
    uint64_t start=QG_CLOCK_US();
#ifdef __HVX__
    /* A wait or yield can return the VTCM grant to a different client. */
    s->mixed_next_pc=0;
#endif
    for (int progressed=0;;progressed=1) {
        if (progressed && QG_CLOCK_US()-start>=UINT64_C(4000000)) return slab_wait(g,QG_YIELD,0,reply);
        qg_request p={.layer=s->layer};
        int rc;
        if (s->stage==SLAB_PANELS) {
            if (s->cursor==s->count) {
                QX_PROFILE_START(ctx,groups);
                rc=slab_groups(s,NULL);
                QX_PROFILE_END(ctx,groups,QX_DSP_GROUPS);
#ifdef QX_PREFILL_PROFILE
                if (!rc && g->capture) capture_slab_groups(g->capture,s);
#endif
            } else {
                p.start=s->cursor;
                p.rows=s->count-s->cursor;
                if (p.rows>QG_CHUNK) p.rows=QG_CHUNK;
                rc=slab_panel(ctx,g,&p);
#ifdef QG_WIDE_PREFILL
                unsigned panels=(s->count-s->cursor)/(2*QG_CHUNK)*2;
                if (panels>s->group_capacity) panels=s->group_capacity;
                if (!rc && s->extra_rows && panels && slab_group_prefix(g)) {
                    QX_PROFILE_START(ctx,load);
                    slab_load(ctx,s,s->cursor+QG_CHUNK,(panels-1)*QG_CHUNK,s->extra_rows);
                    QX_PROFILE_END(ctx,load,QX_DSP_ACTIVATION);
                    s->phase=SLAB_PREFIX; s->group_panels=panels;
                }
#endif
            }
        } else if (s->stage==SLAB_ROUTED) {
            rc=slab_save(ctx,g);
            if (!rc) {
                ++s->panels;
                if (s->phase==SLAB_ROUTING && ++s->panel<s->group_panels) {
                    slab_position(g,s->cursor);
                    if (s->group_done) s->stage=SLAB_ROUTED;
                    else { s->stage=SLAB_PANEL_ACTIVE; g->pc=s->route_pc; }
                } else {
                    s->phase=SLAB_SINGLE; s->panel=0;
                    if (s->cursor<s->count) g->pc=s->layer_pc;
                }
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
                if (!staged) p.id=resident_slot(g,key,QG_BANKS);
                if (!staged && p.id==QG_BANKS) {
                    if (g->stage_lease.held) return -1;
                    if (e==QG_EXPERTS) return suspend_decode(g,QG_NEED_BANK,&key,1,&reply->step);
                    g->expert_cursor=e;
                    rc=suspend_expert_group(g,s->layer,&reply->step);
                    if (!rc) {
                        for (unsigned i=0;i<reply->step.count;++i) {
                            unsigned id=reply->step.value[i]-qg_expert_key(s->layer,0);
                            reply->priority[i]=slab_rank(s,id);
                        }
                        reply->prefetch_count=prefetch_expert_group(g,s->layer,reply->prefetch);
#ifdef __hexagon__
                        if (ctx && ctx->expert_dma && ctx->vtcm_bytes>=(4u<<20)) reply->step.value[QG_SLAB_CAN_REF]=1;
#endif
                    }
                    return rc;
                }
                uint64_t before=QG_CLOCK_US();
                QX_PROFILE_COMPUTE_BEGIN(ctx,1,details);
                int handled=0;
#ifdef __hexagon__
                if (staged && staged->source && !g->stage_lease.held)
                    rc=stream_stage(ctx,g,staged,e,&handled);
#endif
                if (staged && !handled) {
                    rc=slab_apply_expert(ctx,g,e,staged->data,staged->spec.type,QG_CHUNK,staged);
                    if (!rc && s->expert!=e) rc=stage_consumed(ctx,g,staged);
                } else if (!staged) rc=slab_expert(ctx,g,&p,QG_CHUNK);
                if (!rc) {
                    uint64_t elapsed=QG_CLOCK_US()-before;
                    g->service_us[QG_TIME_MOE]+=elapsed;
                    QX_PROFILE_COMPUTE_END(ctx,details,elapsed);
                    if (!handled) g->resident_experts+=s->expert!=e;
                }
            }
        } else if ((s->stage==SLAB_COMPLETE && !s->want_head) ||
                   (s->stage==SLAB_OUTPUT && g->pc==g->plan_count)) {
            reply->step=(qg_reply){.kind=QG_DONE,.count=s->want_head,.pc=g->pc,
                                   .value={s->want_head?g->next_token:0,s->panels,g->resident_experts}};
            memcpy(reply->step.value+3,g->service_us,sizeof(g->service_us));
            reply->step.value[QG_SLAB_GDN_CHUNKS]=s->gdn_hmx_chunks;
            reply->step.value[QG_SLAB_DMA_PANELS]=s->dma.panels;
            reply->step.value[QG_SLAB_DMA_HANDOFFS]=s->dma.handoffs;
#ifdef QX_PREFILL_PROFILE
            reply->prefetch[QG_SLAB_DENSE_STAGED]=s->dense_staged;
            reply->prefetch[QG_SLAB_WIDE_EXPERT_TILES]=s->wide_expert_tiles;
#endif
            reply->layer=s->layer; reply->cursor=s->count;
            rc=slab_command(ctx,g,QG_SLAB_CLOSE,&p,NULL,0,NULL,0);
            if (!rc) {
#ifdef QX_PREFILL_PROFILE
                if (g->capture && reply->step.count) g->capture->magic=QG_PREFILL_CAPTURE_MAGIC;
#endif
                g->running=0;
            }
            return rc;
        } else if (s->stage==SLAB_COMPLETE) {
            rc=slab_command(ctx,g,QG_SLAB_OUTPUT,&p,NULL,0,NULL,0);
        } else {
            if (g->pc>=g->plan_count) return -1;
            qg_instruction *ins=g->plan+g->pc;
            if (s->phase==SLAB_SUFFIX && !slab_group_suffix(ins)) {
                s->phase=SLAB_ROUTING;
                s->route_pc=g->pc;
            }
            p=ins->p;
            if (ins->op==QG_PLE_ROWS) {
                QX_PROFILE_START(ctx,ple);
                rc=slab_ple(g,reply);
                QX_PROFILE_END(ctx,ple,QX_DSP_PLE);
                if (!rc && reply->step.kind==QG_NEED_PLE) return 0;
            } else {
                if (ins->op==QG_COMPACT_EXPERT) return -1;
                if (ins->op==QG_COMPACT_MATRIX || ins->op==QG_COMPACT_PARAM) {
                    uint32_t key=ins->op==QG_COMPACT_MATRIX?p.layer:p.start;
                    p.id=resident_slot(g,key,p.id);
                    if (p.id==QG_BANKS) return suspend_decode(g,QG_NEED_BANK,&key,1,&reply->step);
                    ins->p.id=p.id;
#if defined(__HVX__)
                    if (ins->op==QG_COMPACT_PARAM && p.src==QG_HC_NORM) {
                        rc=slab_mixer(ctx,g,g->pc);
                        if (rc<0) return rc;
                        if (rc) { g->pc+=4;continue; }
                    }
#endif
                }
#if defined(__HVX__)
                if (ins->op==QG_INJECT) {
                    rc=slab_mixer(ctx,g,g->pc+1);
                    if (rc<0) return rc;
                    if (rc) { g->pc+=5;continue; }
                }
#endif
                s->group_done=0;
                rc=slab_instruction(ctx,g,ins->op,&p,slab_rows(g));
                if (!rc && (s->phase==SLAB_PREFIX || s->phase==SLAB_SUFFIX)) {
                    unsigned param=ins->op==QG_COMPACT_PARAM?p.src:0;
                    if (!s->group_done && param!=QG_GDN) {
                        /* PLE and ungrouped QSA need the position of each
                           panel. GDN already advanced every full pair. */
                        int positional=param==QG_PLE || param==QG_QSA;
                        for (s->panel=1;s->panel<s->group_panels && !rc;++s->panel) {
                            if (positional) slab_position(g,s->cursor+s->panel*QG_CHUNK);
                            rc=slab_instruction(ctx,g,ins->op,&p,slab_rows(g));
                        }
                        s->panel=0;
                        if (positional) slab_position(g,s->cursor);
                    }
                    if (!rc && (param==QG_GDN || param==QG_QSA)) s->phase=SLAB_SUFFIX;
                }
                if (ins->op==QG_HC_MIX) s->mix_done=0;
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
#ifdef QX_PREFILL_PROFILE
        if (g->capture && (s->base || s->count!=QG_PREFILL_CAPTURE_ROWS || !p.flag)) return -1;
#endif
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
            token_row *rows=slab_ple_buffer(g);
            QX_PROFILE_START(ctx,ple);
            for (unsigned i=0;i<w->count;++i) {
                unsigned slot=s->ple_slots[i];
                int rc=qx_dsp_decode_f32(8,data+136*i,128,rows[slot/16].mixed+128*(slot%16));
                if (rc) { g->poisoned=1;return rc; }
                remember_ple(g,s->ple_keys[i],data+136*i);
            }
            slab_ple_advance(g);
            QX_PROFILE_END(ctx,ple,QX_DSP_PLE);
        } else {
            if (w->kind==QG_NEED_EXPERTS) {
                if (!g->batch || (bytes && (generation || resume_refs(g,data,bytes)))) return -1;
                if (g->batch->filled!=w->count) return -1;
            } else if (bytes) return -1;
            else if (w->kind==QG_NEED_BANK) {
                if (resident_slot(g,w->value[0],QG_BANKS)==QG_BANKS) return -1;
            } else if (w->kind!=QG_YIELD) return -1;
        }
    }
    g->wait.kind=0;
    /* A wait may release VTCM. Recreate the head panel from its FP16 input. */
    s->head_panel.input=NULL;
    memset(reply,0,sizeof(*reply));
    int rc=slab_step(ctx,g,reply);
    if (rc) g->poisoned=1;
    else if (g->running) {
        reply->layer=s->layer; reply->cursor=s->cursor;
        reply->generation=slab_lease_generation(g);
    }
    return rc;
}
