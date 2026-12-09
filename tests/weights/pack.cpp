// Run against the pinned trunk. Only the sampled extents occupy disk blocks.
#include "../../weights/pack_internal.h"
#include <cassert>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

int main(int argc, char **argv) {
    assert(argc == 3); // immutable trunk and private temporary directory
    char error[256]{};
    qx_weights *trunk = nullptr;
    assert(!qx_weights_open(argv[1], &trunk, error, sizeof(error)));
    assert(!qx_weights_verify(trunk, QX_TRUNK, error, sizeof(error)));
    qx_pack layout;
    layout.init(trunk);
    const std::string path = std::string(argv[2]) + "/sample";
    int fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(fd >= 0);
    assert(!ftruncate(fd, layout.size));
    assert(write(fd, qxp_header.data(), qxp_header.size()) == (ssize_t)qxp_header.size());
    const unsigned samples[][2] = {{0,255}, {3,17}, {3,256}, {39,0}};
    for (auto &id : samples) {
        auto record = layout.record(id[0], id[1]);
        auto bytes = layout.encode(trunk, id[0], id[1]);
        assert(pwrite(fd, bytes.data(), bytes.size(), record.offset) == (ssize_t)bytes.size());
    }
    qx_pack *pack = nullptr;
    assert(!qx_pack_open(path.c_str(), trunk, &pack, error, sizeof(error)));
    uint64_t end = qxp_header.size();
    for (unsigned l=0; l<40; ++l) for (unsigned e=0; e<=256; ++e) {
        qx_pack_record r{};
        assert(!qx_pack_get(pack, l, e, &r));
        assert(r.offset >= end && r.offset % 4096 == 0);
        end = r.offset + r.bytes;
    }
    for (auto &id : samples) {
        qx_pack_record r{};
        assert(!qx_pack_get(pack, id[0], id[1], &r));
        std::vector<unsigned char> data(r.bytes);
        assert(qx_pack_read(pack, id[0], id[1], data.data(), data.size()-1));
        assert(!qx_pack_read(pack, id[0], id[1], data.data(), data.size()));
        const char *names[] = {"gate","up","down"};
        for (unsigned i=0; i<3; ++i) {
            char name[96];
            snprintf(name,sizeof(name),"blk.%u.ffn_%s_%s.weight",id[0],names[i],id[1]==256?"shexp":"exps");
            const qx_tensor *t = qx_weights_find(trunk,name);
            const auto &p = r.projection[i];
            assert(t && t->type==p.type && t->dims[0]==p.cols && t->dims[1]==p.rows);
            assert(t->row_bytes==p.row_bytes && p.bytes==t->bytes/t->dims[2]);
            if (id[0]==3 && id[1]!=256) assert(p.type==(i==2 ? 21u : 16u));
            std::vector<unsigned char> raw(p.bytes);
            assert(!qx_weights_raw(trunk,t,(id[1]==256?0:id[1])*uint64_t(p.bytes),raw.data(),raw.size()));
            assert(!memcmp(raw.data(),data.data()+p.offset,raw.size()));
        }
    }
    qx_pack_record bad{};
    assert(qx_pack_get(pack,40,0,&bad) && qx_pack_get(pack,0,257,&bad));
    qx_pack_close(pack);
    assert(pwrite(fd,"!",1,24)==1);
    assert(qx_pack_open(path.c_str(),trunk,&pack,error,sizeof(error)) && !pack);
    assert(pwrite(fd,qxp_header.data(),qxp_header.size(),0)==(ssize_t)qxp_header.size());
    assert(!ftruncate(fd,layout.size-1));
    assert(qx_pack_open(path.c_str(),trunk,&pack,error,sizeof(error)) && !pack);
    close(fd);
    unlink(path.c_str());
    pid_t pid=fork();
    assert(pid>=0);
    if (!pid) {
        struct rlimit limit{4*1024*1024,4*1024*1024};
        assert(!setrlimit(RLIMIT_FSIZE,&limit));
        signal(SIGXFSZ,SIG_IGN);
        _exit(qxp_build(trunk,path.c_str(),error,sizeof(error)) ? 0 : 1);
    }
    int status;
    assert(waitpid(pid,&status,0)==pid && WIFEXITED(status) && WEXITSTATUS(status)==0);
    assert(access(path.c_str(),F_OK)!=0);
    qx_weights_close(trunk);
    puts("PASS 10280 checked record extents; 12 projections match source bytes; invalid pin, truncation, bounds, interrupted publication");
}
