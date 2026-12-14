static int refill_fixed(qx_model *m,const qg_instruction *ins,unsigned key) {
    const qg_request *p=&ins->p;
    const qx_tensor *t=qx_weights_at(m->trunk,key/256);
    if (!t || key>=QG_DENSE_KEYS) return -1;
    qg_bank_spec spec={.key=key};
    unsigned bytes=0,slot;
    if (ins->op==QG_COMPACT_MATRIX) {
        if (p->layer!=key || !p->rows || t->dims[0]!=p->cols || p->start>t->dims[1] ||
            p->rows>t->dims[1]-p->start || t->row_bytes>(QX_HMX_SLOT_BYTES-sizeof(*p)-sizeof(spec))/p->rows) return -1;
        spec.kind=p->flag?QG_BANK_HEAD:QG_BANK_MATRIX; spec.type[0]=matrix_type(t); spec.rows=p->rows; spec.cols=p->cols;
        bytes=p->rows*t->row_bytes;
        TRY(compact_read(m,m->trunk,t,(uint64_t)p->start*t->row_bytes,0,bank_data(m),bytes));
        TRY(upload_rows(t,p->start,p->rows,bank_data(m)));
    } else if (ins->op==QG_COMPACT_PARAM) {
        if (p->start!=key) return -1;
        spec.kind=QG_BANK_PARAM; spec.type[0]=p->src;
        for (unsigned i=0;i<4;++i) {
            unsigned ordinal=m->param_ordinals[key/256][i];
            if (!ordinal) break;
            t=qx_weights_at(m->trunk,ordinal-1);
            if (!t) return -1;
            uint64_t length=t->bytes;
            if (length>QX_HMX_SLOT_BYTES-sizeof(*p)-sizeof(spec)-bytes) return -1;
            TRY(compact_read(m,m->trunk,t,0,0,bank_data(m)+bytes,length));
            unsigned elements=t->dims[0]*t->dims[1];
            spec.rows+=elements;
            if (t->type==0) spec.cols+=elements;
            bytes+=length;
        }
    } else return -1;
    return upload(m,spec,bytes,&slot);
}

#include "routed_host.inc"

static int resident_plan(qx_model *m,unsigned start,const uint32_t *ids,unsigned count,uint32_t *next,
                         int *can_commit_prefix) {
    int ordinary=start==QG_DECODE_START;
    qg_request p={.layer=m->epoch,.start=m->position};
    unsigned op=start,bytes=0,ticket=0,last_pc=0;
    if (ordinary) p.id=ids[0];
    else {
        TRY(compact_embeddings(m,ids,count));
        p.rows=count;p.flag=2;bytes=count*(sizeof(*ids)+2*QG_H);
    }
    for (;;) {
        qg_reply reply;
        int rc=rpc(m,op,p,bytes,&reply,sizeof(reply));
        /* After any successful reply but a yield, the DSP no longer reads the slots of the last resume.
           A yield can stop between the experts of one layer, so its pins stay to the next reply.
           After a failed call a DMA transfer can still read a slot, so the pins stay; the model has failed. */
        int pins=rc || reply.kind==QG_YIELD ? 0 : release_pins(m);
        if (!rc) rc=pins;
        if (rc) {
            fprintf(stderr,"resident_failure pos=%u last_reply_pc=%u last_reply_kind=%u ticket=%u plan_ops=%u\n",
                    m->position,last_pc,p.src,ticket,m->plan_count);
            return rc;
        }
        int held=!!(reply.pc&QG_REPLY_STAGE_HELD),refused=!!(reply.pc&QG_REPLY_STAGE_REFUSED);
        reply.pc&=~(QG_REPLY_STAGE_HELD|QG_REPLY_STAGE_REFUSED);
        /* A resident plan never leaves the stage held, and references are never refused. */
        if (held || refused) return -1;
        m->route_stage_pending=0;
        if (reply.kind==QG_DONE) {
            /* Each layer runs at least eight routed experts and one shared expert. */
            enum { MIN_EXPERTS=40*(QG_TOP+1) };
            unsigned picks=start==QG_REPLAY_START?0:count;
            if (reply.count!=picks) {
                /* The proof also guarantees verified_prefix stops before
                   reading the unscored suffix of the output array. */
                if (start!=QG_VERIFY_START || !m->df || !reply.count || reply.count>=picks ||
                    reply.value[reply.count-1]==ids[reply.count]) return -1;
                picks=reply.count;
            }
            if (start==QG_VERIFY_START && m->df) m->df_target_logits=reply.value[QG_VERIFY_LOGITS];
            unsigned experts=ordinary?MIN_EXPERTS:reply.value[picks+2*QG_TIME_COUNT];
            if (experts<MIN_EXPERTS) return -1;
            for (unsigned i=0;i<picks;++i) if (reply.value[i]>=QG_VOCAB) return -1;
            if (picks) memcpy(next,reply.value,picks*sizeof(*next));
            uint64_t us[QG_TIME_COUNT];memcpy(us,reply.value+picks,sizeof(us));
            m->stats.resident_head_us+=us[QG_TIME_HEAD];m->stats.resident_dense_us+=us[QG_TIME_DENSE];
            m->stats.resident_moe_us+=us[QG_TIME_MOE];m->stats.resident_gdn_us+=us[QG_TIME_GDN];
            m->stats.resident_qsa_us+=us[QG_TIME_QSA];
            m->stats.expert_sets+=experts;
            m->stats.compact_experts+=experts;
            if (picks) m->stats.compact_head_windows+=(QG_VOCAB+QG_HEAD_ROWS-1)/QG_HEAD_ROWS;
            m->stats.ple_rows+=16*count;
            ++m->stats.resident_steps;
            if (can_commit_prefix)
                *can_commit_prefix=(reply.value[QG_VERIFY_CAPABILITIES]&QG_VERIFY_CAN_COMMIT_PREFIX)!=0;
            return 0;
        }
        if (!reply.ticket || reply.ticket<=ticket || reply.pc<last_pc || reply.pc>=m->plan_count ||
            (reply.kind!=QG_NEED_PLE_PANEL && reply.count>16) ||
            (reply.kind==QG_YIELD ? reply.count!=0 : reply.count==0)) return -1;
        ticket=reply.ticket;
        last_pc=reply.pc;
        p=(qg_request){.layer=m->epoch,.start=m->position,.src=reply.kind,.rows=reply.count,.id=ticket};
        op=start+1; bytes=0;
        if (reply.kind==QG_YIELD) { ++m->stats.resident_yields; continue; }
        ++m->stats.resident_misses;
        if (reply.kind==QG_NEED_PLE_PANEL) {
            if (m->plan[reply.pc].op!=QG_PLE_ROWS) return -1;
            TRY(read_resident_ple(m,&reply,ids,count,payload(m)));
            bytes=PLE_BYTES*reply.count;
        } else if (reply.kind==QG_NEED_TOKEN) {
            uint32_t token=ids[0];
            if (!ordinary || reply.count!=1 || reply.value[0]!=token) return -1;
            bytes=QG_EMBED_BYTES;
            TRY(read_embedding(m,token,payload(m)));
        } else if (reply.kind==QG_NEED_EXPERTS) {
            qg_request publish={.layer=m->epoch,.start=m->position,.id=ticket};
            double start=now();
            settle_ahead(m,&reply);
            TRY(refill_layer(m,&reply,ordinary,publish,NULL,NULL,&bytes));
            /* A direct reference refill already queued its exact suffix. */
            if (!bytes || !exact_suffix(&reply)) queue_ahead(m,&reply);
            m->stats.routed_refill_us+=(uint64_t)((now()-start)*1e6);
        } else if (reply.kind==QG_NEED_BANK) {
            unsigned key=reply.value[0];
            if (reply.count!=1 || key>=qg_expert_key(40,0) || find_bank(m,key)!=QG_BANKS) return -1;
            if (key>=QG_DENSE_KEYS) {
                m->layer=(key-QG_DENSE_KEYS)/257;
                unsigned slot;
                if (m->plan[reply.pc].op!=QG_COMPACT_EXPERT || m->plan[reply.pc].p.layer!=m->layer) return -1;
                TRY(ensure_expert(m,(key-QG_DENSE_KEYS)%257,&slot));
            } else TRY(refill_fixed(m,m->plan+reply.pc,key));
        } else return -1;
    }
}
