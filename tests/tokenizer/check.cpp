#include "qx_tokenizer.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

struct Fixture {
    const char *name;
    const char *text;
    size_t size;
    int special;
    std::vector<uint32_t> ids;
};

static const Fixture fixtures[] = {
#include "golden.inc"
};

static void require(bool valid, const char *what) {
    if (!valid) {
        std::cerr << "FAIL " << what << '\n';
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    require(argc == 2, "expected path to tiktoken.model");
    auto *tok = qx_tokenizer_open(argv[1]);
    require(tok != nullptr, "open pinned vocabulary");
    require(qx_tokenizer_open(nullptr) == nullptr, "reject NULL path");
    require(qx_tokenizer_open("/dev/null") == nullptr, "reject empty vocabulary");
    for (const auto &f : fixtures) {
        auto count = qx_tokenizer_encode(tok, f.text, f.size, f.special, nullptr, 0);
        require(count == static_cast<int64_t>(f.ids.size()), f.name);
        std::vector<uint32_t> ids(f.ids.size(), UINT32_MAX);
        if (!ids.empty()) {
            require(qx_tokenizer_encode(tok, f.text, f.size, f.special, ids.data(),
                                        ids.size() - 1) == count, f.name);
            require(std::all_of(ids.begin(), ids.end(), [](auto id) {
                return id == UINT32_MAX;
            }), "short ID buffer changed");
        }
        require(qx_tokenizer_encode(tok, f.text, f.size, f.special, ids.data(),
                                    ids.size()) == count, f.name);
        require(ids == f.ids, f.name);
        std::string result;
        for (auto id : ids) {
            auto size = qx_tokenizer_decode_token(tok, id, nullptr, 0);
            require(size > 0, "decode token length");
            std::string bytes(size, '\0');
            require(qx_tokenizer_decode_token(tok, id, bytes.data(), bytes.size()) == size,
                    "decode token bytes");
            result += bytes;
        }
        require(result == std::string(f.text, f.size), f.name);
        std::cout << "PASS " << f.name << " ids";
        for (auto id : ids) std::cout << ' ' << id;
        std::cout << '\n';
    }
    require(qx_tokenizer_encode(tok, "\xff", 1, 0, nullptr, 0) == -1, "reject invalid UTF-8");
    require(qx_tokenizer_encode(tok, nullptr, 1, 0, nullptr, 0) == -1, "reject NULL input");
    require(qx_tokenizer_encode(tok, "", 0, 2, nullptr, 0) == -1, "reject invalid mode");
    require(qx_tokenizer_decode_token(tok, 248320, nullptr, 0) == -1, "reject invalid ID");
    for (uint32_t id = 0; id < 248320; ++id) {
        require(bool(qx_tokenizer_is_eos(id)) == (id == 248044 || id == 248046), "stop IDs");
    }
    qx_tokenizer_close(tok);
    std::cout << "PASS invalid inputs, capacity, EOS and round-trip bytes\n";
}
