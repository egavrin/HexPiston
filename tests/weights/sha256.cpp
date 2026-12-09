#include "../../weights/sha256.h"
#include <cassert>
#include <chrono>
#include <cstdio>

int main() {
    using namespace qx_sha256;
    bool hardware = available();
    auto hash = [](const std::string &data, bool accelerated) {
        return digest(data.size(), [&](uint64_t pos, uint8_t *out, size_t n) {
            memcpy(out, data.data()+pos, n);
        }, accelerated);
    };
    for (bool accelerated : {false, hardware}) {
        assert(hash("", accelerated) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert(hash("abc", accelerated) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert(hash(std::string(1000000, 'a'), accelerated) ==
               "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }
    std::string data(1024*1024+129, '\0');
    for (size_t i=0; i<data.size(); ++i) data[i]=char(i*113+i/17);
    for (size_t n=0; n<=128; ++n) {
        auto prefix=data.substr(0,n);
        assert(hash(prefix,hardware)==hash(prefix,false));
    }
    for (int delta : {-1,0,1,55,56,63,64,65}) {
        auto prefix=data.substr(0,1024*1024+delta);
        assert(hash(prefix,hardware)==hash(prefix,false));
    }
    data.resize(64*1024*1024,'x');
    std::string expected;
    for (bool accelerated : {false,hardware}) {
        auto begin=std::chrono::steady_clock::now();
        auto value=hash(data,accelerated);
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        if (expected.empty()) expected=value;
        assert(value==expected);
        printf("%s: %.1f MiB/s on 64 MiB, digest %s\n",accelerated?"ARM SHA2":"portable",64/sec,value.c_str());
    }
    puts("PASS SHA-256 vectors, padding, 1 MiB read boundaries, and benchmark digest equality");
}
