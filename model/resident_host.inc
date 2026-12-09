static int refill_fixed(qx_model *m,const qg_instruction *ins,unsigned key) {
    const qg_request *p=&ins->p;
    const qx_tensor *t=qx_weights_at(m->trunk,key/256);
    if (!t || key>=QG_DENSE_KEYS) return -1;
    qg_bank_spec spec={.key=key};
    unsigned bytes=0,slot;
    if (ins->op==QG_COMPACT_MATRIX) {
        if (p->layer!=key || !p->rows || t->dims[0]!=p->cols || p->start>t->dims[1] ||
            p->rows>t->dims[1]-p->start || t->row_bytes>(QX_HMX_SLOT_BYTES-sizeof(*p)-sizeof(spec))/p->rows) return -1;
        spec.kind=p->flag?QG_BANK_HEAD:QG_BANK_MATRIX; spec.type[0]=t->type; spec.rows=p->rows; spec.cols=p->cols;
        bytes=p->rows*t->row_bytes;
        TRY(compact_read(m,m->trunk,t,(uint64_t)p->start*t->row_bytes,0,bank_data(m),bytes));
    } else if (ins->op==QG_COMPACT_PARAM) {
        if (p->start!=key) return -1;
        spec.kind=QG_BANK_PARAM; spec.type[0]=p->src;
        for (unsigned i=0;i<4;++i) {
            unsigned ordinal=m->param_ordinals[key/256][i];
            if (!ordinal) break;
            t=qx_weights_at(m->trunk,ordinal-1);
            if (!t || t->bytes>QX_HMX_SLOT_BYTES-sizeof(*p)-sizeof(spec)-bytes) return -1;
            TRY(compact_read(m,m->trunk,t,0,0,bank_data(m)+bytes,t->bytes));
            unsigned elements=t->dims[0]*t->dims[1];
            spec.rows+=elements;
            if (t->type==0) spec.cols+=elements;
            bytes+=t->bytes;
        }
    } else return -1;
    return upload(m,spec,bytes,&slot);
}

#include "routed_host.inc"

static int resident_decode(qx_model *m,unsigned token,uint32_t *next) {
    qg_request p={.layer=m->epoch,.start=m->position,.id=token};
    unsigned op=QG_DECODE_START,bytes=0,ticket=0,last_pc=0;
    for (;;) {
        qg_reply reply;
        int rc=rpc(m,op,p,bytes,&reply,sizeof(reply));
        if (rc) {
            fprintf(stderr,"resident_failure pos=%u last_reply_pc=%u last_reply_kind=%u ticket=%u plan_ops=%u\n",
                    m->position,last_pc,p.src,ticket,m->plan_count);
            return rc;
        }
        if (reply.kind==QG_DONE) {
            if (reply.count!=1 || reply.value[0]>=QG_VOCAB) return -1;
            *next=reply.value[0];
            uint64_t us[QG_TIME_COUNT];memcpy(us,reply.value+1,sizeof(us));
            m->stats.resident_head_us+=us[QG_TIME_HEAD];m->stats.resident_dense_us+=us[QG_TIME_DENSE];
            m->stats.resident_moe_us+=us[QG_TIME_MOE];m->stats.resident_gdn_us+=us[QG_TIME_GDN];
            m->stats.resident_qsa_us+=us[QG_TIME_QSA];
            m->stats.expert_sets+=40*(QG_TOP+1);
            m->stats.compact_experts+=40*(QG_TOP+1);
            m->stats.compact_head_windows+=(QG_VOCAB+QG_HEAD_ROWS-1)/QG_HEAD_ROWS;
            m->stats.ple_rows+=16;
            return 0;
        }
        if (!reply.ticket || reply.ticket<=ticket || reply.pc>=m->plan_count || reply.count>16 ||
            (reply.kind==QG_YIELD ? reply.count!=0 : reply.count==0)) return -1;
        ticket=reply.ticket;
        last_pc=reply.pc;
        p=(qg_request){.layer=m->epoch,.start=m->position,.src=reply.kind,.rows=reply.count,.id=ticket};
        op=QG_DECODE_RESUME; bytes=0;
        if (reply.kind==QG_YIELD) { ++m->stats.resident_yields; continue; }
        ++m->stats.resident_misses;
        if (reply.kind==QG_NEED_TOKEN || reply.kind==QG_NEED_PLE) {
            int embedding=reply.kind==QG_NEED_TOKEN;
            qx_weights *file=embedding?m->trunk:m->ple;
            const qx_tensor *t=embedding?qx_weights_find(file,"token_embd.weight"):qx_weights_at(file,0);
            unsigned stride=embedding?2*QG_H:136;
            if (!t || t->row_bytes!=stride || (embedding && (reply.count!=1 || reply.value[0]!=token))) return -1;
            if (!embedding) {
                bytes=136*reply.count;
                TRY(read_ple(m,t,reply.value,reply.count,payload(m)));
                continue;
            }
            for (unsigned i=0;i<reply.count;++i) {
                if (reply.value[i]>=t->dims[1]) return -1;
                TRY(compact_read(m,file,t,(uint64_t)reply.value[i]*stride,0,(uint8_t *)payload(m)+bytes,stride));
                bytes+=stride;
            }
        } else if (reply.kind==QG_NEED_EXPERTS) {
            TRY(refill_layer(m,&reply));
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
