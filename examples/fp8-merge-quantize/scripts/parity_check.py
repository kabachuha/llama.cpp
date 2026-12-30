#!/usr/bin/env python3
"""Compare two GGUF files produced by the hybrid and the classic staged pipeline.

Comparison levels:
  - KV metadata: semantic dict comparison (order-insensitive; the gguf-py and the C gguf
    writer may emit keys in different orders, so byte-identity of the KV section is not
    required for the pipelines to be equivalent)
  - tensor info: name, ggml type, logical shape (trailing unit dims stripped), element
    count and byte count
  - tensor data: raw byte identity, read straight from the files at the reported offsets

With --strict, the two files are additionally compared byte-by-byte in full.

Exit code: 0 = identical (at the requested level), 1 = differences found, 2 = usage error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LLAMA_ROOT = Path(__file__).resolve().parents[2]  # llama.cpp/
GGUF_PY = LLAMA_ROOT / "gguf-py"
if str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

from gguf import GGUFReader  # noqa: E402

CHUNK = 64 * 1024 * 1024


def to_py(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [to_py(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [to_py(x) for x in v]
    return v


def norm_shape(t) -> tuple[int, ...]:
    # the C writer and the padded hybrid infos both store 4 dims (fastest first);
    # strip the trailing unit dims so 2D/1D tensors compare equal
    dims = [int(d) for d in t.shape]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return tuple(dims)


def kv_dict(reader: GGUFReader) -> dict[str, object]:
    return {name: to_py(field.contents()) for name, field in reader.fields.items()}


def tensor_bytes(path: Path, t, offsets: bool = True) -> bytes:
    with open(path, "rb") as f:
        f.seek(t.data_offset)
        return f.read(t.n_bytes)


def compare_data(a_path: Path, b_path: Path, a, b) -> tuple[bool, int]:
    """Return (equal, first_diff_offset) comparing raw tensor bytes."""
    if a.n_bytes != b.n_bytes:
        return False, -1
    with open(a_path, "rb") as fa, open(b_path, "rb") as fb:
        fa.seek(a.data_offset)
        fb.seek(b.data_offset)
        remaining = a.n_bytes
        pos = 0
        while remaining > 0:
            ca = fa.read(min(CHUNK, remaining))
            cb = fb.read(min(CHUNK, remaining))
            if ca != cb:
                n = min(len(ca), len(cb))
                for i in range(n):
                    if ca[i] != cb[i]:
                        return False, pos + i
                return False, pos + n
            fa_pos = fa.tell()
            fb_pos = fb.tell()
            pos = fa_pos  # a's absolute position; offsets are only reported for diagnostics
            remaining -= len(ca)
    return True, -1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("file_a", type=Path, help="first GGUF (hybrid)")
    ap.add_argument("file_b", type=Path, help="second GGUF (classic)")
    ap.add_argument("--max-report", type=int, default=20, help="max differences to print per category")
    ap.add_argument("--strict", action="store_true", help="also compare the files byte-by-byte in full")
    args = ap.parse_args()

    for p in (args.file_a, args.file_b):
        if not p.is_file():
            print(f"error: {p} not found", file=sys.stderr)
            return 2

    ra = GGUFReader(args.file_a)
    rb = GGUFReader(args.file_b)

    problems = 0

    # ---- KV metadata (semantic) ----
    kva, kvb = kv_dict(ra), kv_dict(rb)
    only_a = sorted(set(kva) - set(kvb))
    only_b = sorted(set(kvb) - set(kva))
    diff_kv = [(k, kva[k], kvb[k]) for k in sorted(set(kva) & set(kvb)) if kva[k] != kvb[k]]
    print(f"KV: {len(kva)} vs {len(kvb)} keys; only-in-A {len(only_a)}, only-in-B {len(only_b)}, differing {len(diff_kv)}")
    for k in only_a[:args.max_report]:
        print(f"  only in A: {k} = {str(kva[k])[:80]}")
    for k in only_b[:args.max_report]:
        print(f"  only in B: {k} = {str(kvb[k])[:80]}")
    for k, va, vb in diff_kv[:args.max_report]:
        print(f"  differs:   {k}: A={str(va)[:80]} B={str(vb)[:80]}")
    problems += len(only_a) + len(only_b) + len(diff_kv)

    # ---- tensors ----
    ta = {t.name: t for t in ra.tensors}
    tb = {t.name: t for t in rb.tensors}
    only_ta = sorted(set(ta) - set(tb))
    only_tb = sorted(set(tb) - set(ta))
    print(f"tensors: {len(ta)} vs {len(tb)}; only-in-A {len(only_ta)}, only-in-B {len(only_tb)}")
    for n in only_ta[:args.max_report]:
        print(f"  only in A: {n}")
    for n in only_tb[:args.max_report]:
        print(f"  only in B: {n}")
    problems += len(only_ta) + len(only_tb)

    n_type = n_shape = n_size = n_data = 0
    first_data_diff: list[str] = []
    for name in sorted(set(ta) & set(tb)):
        a, b = ta[name], tb[name]
        if int(a.tensor_type) != int(b.tensor_type):
            n_type += 1
            if n_type <= args.max_report:
                print(f"  type differs: {name}: A={int(a.tensor_type)} B={int(b.tensor_type)}")
        if norm_shape(a) != norm_shape(b):
            n_shape += 1
            if n_shape <= args.max_report:
                print(f"  shape differs: {name}: A={norm_shape(a)} B={norm_shape(b)}")
        if a.n_elements != b.n_elements or a.n_bytes != b.n_bytes:
            n_size += 1
            if n_size <= args.max_report:
                print(f"  size differs: {name}: A=({a.n_elements},{a.n_bytes}) B=({b.n_elements},{b.n_bytes})")
        equal, off = compare_data(args.file_a, args.file_b, a, b)
        if not equal:
            n_data += 1
            if len(first_data_diff) < args.max_report:
                first_data_diff.append(f"{name} (first differing byte at tensor offset {off})")
    print(f"tensor info: type {n_type}, shape {n_shape}, size {n_size} differences")
    print(f"tensor data: {n_data} of {len(set(ta) & set(tb))} tensors differ byte-wise")
    for s in first_data_diff:
        print(f"  data differs: {s}")
    problems += n_type + n_shape + n_size + n_data

    # ---- optional full-file comparison ----
    if args.strict:
        size_a, size_b = args.file_a.stat().st_size, args.file_b.stat().st_size
        print(f"strict: file sizes A={size_a} B={size_b}")
        if size_a != size_b:
            problems += 1
        first = -1
        with open(args.file_a, "rb") as fa, open(args.file_b, "rb") as fb:
            pos = 0
            while True:
                ca, cb = fa.read(CHUNK), fb.read(CHUNK)
                if ca != cb:
                    n = min(len(ca), len(cb))
                    for i in range(n):
                        if ca[i] != cb[i]:
                            first = pos + i
                            break
                    if first < 0:
                        first = pos + n
                    break
                if not ca:
                    break
                pos += len(ca)
        if first >= 0:
            print(f"strict: files differ, first differing byte at file offset {first}")
            problems += 1
        else:
            print("strict: files are byte-identical")

    if problems:
        print(f"FAIL: {problems} difference(s)")
        return 1
    print("PASS: hybrid and classic outputs are equivalent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())