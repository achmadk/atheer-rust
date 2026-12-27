#!/usr/bin/env python3
"""Dump GGUF metadata + tensor inventory to Markdown (header-only parse).

Usage: python3 tools/gguf_dump.py <model.gguf> > inventory.md
Reads only the header/metadata/tensor-info section; tensor data is not touched.
"""
import struct
import sys
from collections import Counter

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q3_K_S", 13: "Q3_K_M", 14: "Q3_K_L", 15: "Q4_K", 16: "Q4_K_S",
    17: "Q4_K_M", 18: "Q5_K", 19: "Q5_K_S", 20: "Q5_K_M", 21: "Q6_K",
    22: "Q6_K_S", 23: "Q6_K_M", 24: "Q8_K", 25: "IQ2_XXS", 26: "IQ2_XS",
    27: "IQ3_XXS", 28: "IQ1_S", 29: "IQ4_NL", 30: "IQ3_S", 31: "IQ2_S",
    32: "IQ4_XS", 33: "I8", 34: "I16", 35: "I32", 36: "I64", 37: "F64",
    38: "IQ1_M", 39: "BF16", 40: "Q4_0_4_4", 41: "Q4_0_4_8", 42: "Q4_0_8_8",
    43: "TQ1_0", 44: "TQ2_0", 45: "MXFP4",
}
# GGUF metadata value types
META_NAMES = {0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32",
              5: "INT32", 6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY",
              10: "UINT64", 11: "INT64", 12: "FLOAT64"}
FMT = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
       5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8),
       11: ("<q", 8), 12: ("<d", 8)}


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("unexpected EOF")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

    def value(self, vtype):
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype = self.u32()
            n = self.u64()
            if etype == 8:
                return [self.string() for _ in range(n)]
            fmt, size = FMT[etype]
            out = []
            for _ in range(n):
                out.append(struct.unpack(fmt, self.read(size))[0])
            # Truncate huge arrays (e.g. tokenizer merges) in display only.
            return out
        fmt, size = FMT[vtype]
        return struct.unpack(fmt, self.read(size))[0]


def main():
    path = sys.argv[1]
    with open(path, "rb") as f:
        r = Reader(f)
        magic = r.u32()
        if magic not in (0x46554747, 0x47554747):  # GGUF / GUGG(endian-swapped)
            print(f"# NOT GGUF (magic={magic:#x})", file=sys.stderr)
            return 1
        version = r.u32()
        tensor_count = r.u64()
        kv_count = r.u64()

        meta = {}
        for _ in range(kv_count):
            key = r.string()
            vtype = r.u32()
            meta[key] = (vtype, r.value(vtype))

        tensors = []
        for _ in range(tensor_count):
            name = r.string()
            n_dims = r.u32()
            dims = [r.u64() for _ in range(n_dims)]
            ttype = r.u32()
            offset = r.u64()
            tensors.append((name, dims, ttype, offset))

    print(f"# GGUF inventory: {path}")
    print()
    print(f"- GGUF version: {version}")
    print(f"- tensor_count: {tensor_count}")
    print(f"- metadata_kv_count: {kv_count}")
    print()
    print("## Metadata (all keys)")
    print()
    print("| key | type | value |")
    print("|---|---|---|")
    for k in sorted(meta):
        vtype, v = meta[k]
        if isinstance(v, list):
            shown = f"[{len(v)} elems] " + ", ".join(str(x) for x in v[:8])
            if len(v) > 8:
                shown += ", …"
        elif isinstance(v, str) and len(v) > 120:
            shown = v[:117] + "…"
        else:
            shown = str(v)
        print(f"| `{k}` | {META_NAMES.get(vtype, vtype)} | {shown} |")
    print()
    print("## Tensor inventory (all tensors)")
    print()
    print("| # | name | dims | ggml_type | offset |")
    print("|---|---|---|---|---|")
    for i, (name, dims, ttype, offset) in enumerate(tensors):
        tname = GGML_TYPE_NAMES.get(ttype, str(ttype))
        print(f"| {i} | `{name}` | {dims} | {tname} | {offset} |")
    print()
    print("## Dtype summary")
    print()
    print("| ggml_type | count |")
    print("|---|---|")
    for tname, cnt in Counter(GGML_TYPE_NAMES.get(t[2], str(t[2])) for t in tensors).most_common():
        print(f"| {tname} | {cnt} |")
    print()
    print("## Tensor-name pattern summary")
    print()
    print("| pattern (blk.N → blk.*) | count | example |")
    print("|---|---|---|")
    import re
    pat_counts = Counter()
    pat_example = {}
    for name, dims, ttype, offset in tensors:
        pat = re.sub(r"blk\.\d+", "blk.*", name)
        pat_counts[pat] += 1
        pat_example.setdefault(pat, name)
    for pat, cnt in sorted(pat_counts.items()):
        print(f"| `{pat}` | {cnt} | `{pat_example[pat]}` |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
