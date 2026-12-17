#!/usr/bin/env python3
"""
pack_lossless_bf16.py — Model-agnostic, zero-calibration, 100% Bit-Exact Lossless BF16 -> Q11B/Q12H GGUF Packer.
Author: @wcarsond (Carson)

Streams a BF16 GGUF from either a local path or an HTTPS URL (e.g. HuggingFace `resolve/main/*.gguf` via HTTP Range
requests — no temporary 50-100 GB BF16 download required!) and encodes every eligible BF16 weight tensor into:
  - `GGML_TYPE_Q11B` (11.625 bpw, -27.3% vs BF16) where `ne0 % 2048 == 0` and bit-exact,
  - `GGML_TYPE_Q12H` (12.875 bpw, -19.5% vs BF16) where `ne0 % 256  == 0` and bit-exact,
  - Automatic lossless `BF16` fallback if even 1 bit in 1 weight ever differs!

Every encoded tensor is immediately dequantized and verified bit-for-bit (`u32_orig == u32_decoded`) before writing.

Usage:
  python tools/pack_lossless_bf16.py \
      --src https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-BF16.gguf \
      --out ./Qwen3.8-27B-Lossless-Q12H-Q11B.gguf \
      --ggml-base /path/to/ggml-base.dll   # (or libggml-base.so / libggml-base.dylib)
"""
import argparse, ctypes, os, pathlib, struct, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

GGML_TYPE_BF16 = 30
GGML_TYPE_Q12H = 43
GGML_TYPE_Q11B = 44


class Traits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)),
        ("from_float_ref", ctypes.c_void_p),
    ]


def load_ggml_base(lib_path: str):
    # A tensor with too many outliers does not fit Q11B, and the library aborts the process for it by default.
    # Let it continue: every tensor is compared bit for bit after packing, so one that does not fit goes to Q12H.
    os.environ["GGML_Q11B_ALLOW_SNAP"] = "1"
    lib_dir = str(pathlib.Path(lib_path).resolve().parent)
    os.environ["PATH"] = lib_dir + os.pathsep + os.environ.get("PATH", "")
    dll = ctypes.CDLL(lib_path)
    dll.ggml_get_type_traits.restype = ctypes.POINTER(Traits)
    dll.quantize_q11b.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    dll.quantize_q11b.restype  = ctypes.c_size_t
    dll.quantize_q12h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    dll.quantize_q12h.restype  = ctypes.c_size_t
    return dll, dll.ggml_get_type_traits(GGML_TYPE_Q11B).contents, dll.ggml_get_type_traits(GGML_TYPE_Q12H).contents


def align_up(v: int, a: int = 32) -> int:
    return ((v + a - 1) // a) * a


def pack_kv_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class ByteSource:
    def __init__(self, src: str, workers: int = 8):
        self.src = src
        self.is_http = src.startswith(("http://", "https://"))
        self.workers = workers
        if self.is_http:
            req = urllib.request.Request(src, headers={"Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.size = int(r.headers["Content-Range"].split("/")[-1])
            self._fp = None
        else:
            p = pathlib.Path(src)
            self.size = p.stat().st_size
            self._fp = open(p, "rb")

    def _http_range(self, start: int, end_incl: int) -> bytes:
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.src, headers={"Range": f"bytes={start}-{end_incl}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    return r.read()
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    def read_at(self, offset: int, n_bytes: int) -> bytes:
        if n_bytes == 0:
            return b""
        if not self.is_http:
            self._fp.seek(offset)
            return self._fp.read(n_bytes)
        CHUNK = 16 * 1024 * 1024
        ranges = [(offset + o, offset + min(n_bytes, o + CHUNK) - 1) for o in range(0, n_bytes, CHUNK)]
        if len(ranges) == 1:
            return self._http_range(ranges[0][0], ranges[0][1])
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return b"".join(ex.map(lambda se: self._http_range(se[0], se[1]), ranges))


def parse_gguf_header(reader: ByteSource):
    hdr = reader.read_at(0, min(reader.size, 32 * 1024 * 1024))
    pos = 0
    magic, ver, nt, nkv = struct.unpack_from("<4sIQQ", hdr, pos); pos += 24
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file: {magic!r}")
    kv_start = pos

    def rstr():
        nonlocal pos
        ln = struct.unpack_from("<Q", hdr, pos)[0]; pos += 8
        b = hdr[pos:pos + ln]; pos += ln
        return b

    def skip(vt):
        nonlocal pos
        if vt in (0, 1, 7): pos += 1
        elif vt in (2, 3): pos += 2
        elif vt in (4, 5, 6): pos += 4
        elif vt in (10, 11, 12): pos += 8
        elif vt == 8: rstr()
        elif vt == 9:
            at, al = struct.unpack_from("<IQ", hdr, pos); pos += 12
            if at == 8:
                for _ in range(al): rstr()
            else:
                pos += {0:1, 1:1, 7:1, 2:2, 3:2, 4:4, 5:4, 6:4, 10:8, 11:8, 12:8}[at] * al

    for _ in range(nkv):
        rstr(); vt = struct.unpack_from("<I", hdr, pos)[0]; pos += 4; skip(vt)
    kv_bytes = hdr[kv_start:pos]

    tensors = []
    for _ in range(nt):
        nm = rstr().decode("utf-8")
        nd = struct.unpack_from("<I", hdr, pos)[0]; pos += 4
        dims = struct.unpack_from(f"<{nd}Q", hdr, pos); pos += 8 * nd
        tt, off = struct.unpack_from("<IQ", hdr, pos); pos += 12
        tensors.append({"name": nm, "dims": dims, "ttype": tt, "offset": off})
    src_ds = align_up(pos, 32)
    by_off = sorted(tensors, key=lambda x: x["offset"])
    for i, t in enumerate(by_off):
        nxt = by_off[i + 1]["offset"] if i + 1 < len(by_off) else (reader.size - src_ds)
        t["n_bytes"] = nxt - t["offset"]
    return ver, nkv, kv_bytes, tensors, src_ds


def encode_q11b_slicewise(dll, tr11, f32: np.ndarray, dims: tuple[int, ...]) -> bytes | None:
    """Encode 2D matrices as one slice, or 3D MoE expert tensors per-expert so pool_off never crosses expert boundaries."""
    ne0 = int(dims[0])
    if ne0 % 2048 != 0:
        return None
    n_slices = int(dims[2]) if len(dims) == 3 else 1
    if len(dims) > 3:
        return None
    elems_per_slice = f32.size // n_slices
    nrows_per_slice = elems_per_slice // ne0
    bytes_per_slice = (elems_per_slice // 2048) * 2976
    out = np.empty(n_slices * bytes_per_slice, dtype=np.uint8)
    chk = np.empty(elems_per_slice, dtype=np.float32)

    for s in range(n_slices):
        sub = np.ascontiguousarray(f32[s * elems_per_slice : (s + 1) * elems_per_slice])
        dst = out[s * bytes_per_slice : (s + 1) * bytes_per_slice]
        dll.quantize_q11b(sub.ctypes.data, dst.ctypes.data, nrows_per_slice, ne0, None)
        tr11.to_float(dst.ctypes.data, chk.ctypes.data, elems_per_slice)
        if not np.array_equal(sub.view(np.uint32), chk.view(np.uint32)):
            return None
    return out.tobytes()


def main():
    ap = argparse.ArgumentParser(description="Bit-exact lossless BF16 -> Q11B/Q12H GGUF streaming packer")
    ap.add_argument("--src", required=True, help="Local BF16 .gguf path or HTTPS URL")
    ap.add_argument("--out", required=True, help="Output lossless .gguf path")
    ap.add_argument("--ggml-base", required=True, help="Path to built ggml-base.dll / libggml-base.so")
    ap.add_argument("--q12h-only", action="store_true", help="Use Q12H (12.875 bpw) for all eligible tensors")
    ap.add_argument("--workers", type=int, default=8, help="HTTP Range parallel workers (default: 8)")
    args = ap.parse_args()

    t0 = time.time()
    dll, tr11, tr12 = load_ggml_base(args.ggml_base)
    reader = ByteSource(args.src, workers=args.workers)
    ver, nkv, kv_bytes, tensors, src_ds = parse_gguf_header(reader)
    print(f"Parsed {len(tensors)} tensors from {reader.size/(1024**3):.2f} GiB source GGUF.", flush=True)

    # Header byte size is invariant to (ttype, offset), so stream tensors first and rewrite exact header at pos 0!
    placeholder = bytearray(struct.pack("<4sIQQ", b"GGUF", ver, len(tensors), nkv)) + kv_bytes
    for t in tensors:
        placeholder += pack_kv_str(t["name"]) + struct.pack("<I", len(t["dims"]))
        placeholder += struct.pack(f"<{len(t['dims'])}Q", *t["dims"]) + struct.pack("<IQ", t["ttype"], 0)
    ds_out = align_up(len(placeholder), 32)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_meta = []
    q11_cnt = q12_cnt = bf16_fb = 0
    verified_weights = 0

    with open(out_path, "wb") as out:
        out.write(bytes(placeholder))
        if ds_out > len(placeholder):
            out.write(b"\x00" * (ds_out - len(placeholder)))

        rel_off = 0
        for idx, t in enumerate(tensors):
            rel_off = align_up(rel_off, 32)
            if ds_out + rel_off > out.tell():
                out.write(b"\x00" * (ds_out + rel_off - out.tell()))

            raw = reader.read_at(src_ds + t["offset"], t["n_bytes"])
            nm, dims, tt = t["name"], t["dims"], t["ttype"]

            if tt == GGML_TYPE_BF16 and len(dims) >= 2 and (dims[0] % 256 == 0):
                u16 = np.frombuffer(raw, dtype=np.uint16)
                f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                ne0 = int(dims[0])
                packed = None
                chosen = GGML_TYPE_BF16

                if not args.q12h_only and ne0 % 2048 == 0:
                    packed = encode_q11b_slicewise(dll, tr11, f32, dims)
                    if packed is not None:
                        chosen = GGML_TYPE_Q11B
                        q11_cnt += 1

                if packed is None:
                    q12 = np.empty((u16.size // 256) * 412, dtype=np.uint8)
                    dll.quantize_q12h(f32.ctypes.data, q12.ctypes.data, u16.size // ne0, ne0, None)
                    chk = np.empty_like(f32)
                    tr12.to_float(q12.ctypes.data, chk.ctypes.data, u16.size)
                    if np.array_equal(f32.view(np.uint32), chk.view(np.uint32)):
                        packed = q12.tobytes()
                        chosen = GGML_TYPE_Q12H
                        q12_cnt += 1
                    else:
                        packed = raw
                        bf16_fb += 1

                verified_weights += u16.size
                out.write(packed)
                final_meta.append((nm, dims, chosen, rel_off))
                rel_off += len(packed)
            else:
                out.write(raw)
                final_meta.append((nm, dims, tt, rel_off))
                rel_off += len(raw)

            if (idx + 1) % 25 == 0 or (idx + 1) == len(tensors):
                out.flush()
                print(
                    f"  [{idx+1:4d}/{len(tensors)}] {out.tell()/(1024**3):6.2f} GiB | "
                    f"Q11B={q11_cnt} Q12H={q12_cnt} BF16_fallback={bf16_fb} | "
                    f"verified={verified_weights:,} weights (0 bit diffs)",
                    flush=True,
                )

        total_out = out.tell()
        out.seek(0)
        out.write(struct.pack("<4sIQQ", b"GGUF", ver, len(final_meta), nkv))
        out.write(kv_bytes)
        for nm, dims, c_tt, r_off in final_meta:
            out.write(pack_kv_str(nm) + struct.pack("<I", len(dims)))
            out.write(struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", c_tt, r_off))
        assert align_up(out.tell(), 32) == ds_out

    saved = (reader.size - total_out) / (1024**3)
    pct = 100.0 * (reader.size - total_out) / reader.size
    print(
        f"\nSUCCESS in {time.time()-t0:.1f}s: {out_path} = {total_out/(1024**3):.2f} GiB "
        f"(saved {saved:.2f} GiB / -{pct:.1f}% vs BF16 across {verified_weights:,} weights with ZERO bit diffs!)"
    )


if __name__ == "__main__":
    main()
