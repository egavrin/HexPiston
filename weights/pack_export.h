#pragma once
#include "pack_internal.h"
#include <functional>
#include <string>

/* qx-pack export: every tensor of a pack as the float values that the device kernels use, in safetensors
   shards and manifest.json. */

/* How the exporter produces one tensor. To export a new stored kind, add one case to qxe_kind_of and,
   for a new tile layout, one case to the untile step in pack_export.cpp. */
enum class qxe_method { copy, gguf, embedding, tiled, head, routed };
struct qxe_kind {
    qxe_method method;
    const char *dtype;  // "F32", "BF16" or "F16"
    std::string stored; // The stored kind, as a name and its type number.
    std::string layout; // The layout that the export undoes, or how the value is produced.
};
/* t is a tensor of the pack handle. Throws for a stored kind that the exporter does not know. */
qxe_kind qxe_kind_of(const qx_pack *pack, const qx_tensor &t);

/* Write OUT_DIR (it must not exist). keep selects tensors (all when empty). A tensor larger than
   shard_bytes gets a shard of its own. Throws on failure. The CLI uses the defaults. */
void qxe_export(const qx_pack *pack, const char *dir, uint64_t shard_bytes = 4ull << 30,
                const std::function<bool(const qx_tensor &)> &keep = {});
/* qx-pack export PACK OUT_DIR. Returns the exit code. */
int qxe_main(const char *pack, const char *dir);
