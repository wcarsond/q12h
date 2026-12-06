# Binary Specification: `Q12H`, `Q11B`, and `Q12KV`
### Fixed-Stride, Random-Access, Bit-Exact Lossless `BFloat16` Formats for LLM Weights & FlashAttention KV Cache

**Author:** `@wcarsond` (Carson)  
**Target Engine:** `ggml` / `llama.cpp` (CPU, Vulkan SPIR-V + `KHR_coopmat` / `NV_coopmat2`, Distributed `ggml-rpc`)

---

## 1. Core Observation

An IEEE-style `BFloat16` (`bf16`) value consists of **1 sign bit**, **8 exponent bits** ($0\dots 255$), and **7 mantissa bits**.
- In trained neural network weights and runtime KV-cache tensors, the **8-bit sign+mantissa byte** (`(sign << 7) | mantissa`) is nearly uniform (~`7.97` bits of Shannon entropy — incompressible without loss).
- The **8-bit exponent** was designed to span $2^{-126}$ to $2^{+127}$ (`254` octaves) so gradients do not overflow/underflow during *training*. At *inference*, `99.7%+` of values within a 32- to 256-element block sit inside a contiguous **7- to 16-octave window** below the block's peak exponent.

Existing academic approaches (`ZipNN`, `DFloat11`) compress `bf16` exponents with **variable-length Huffman/ANS streams**. Variable-length streams destroy `O(1)` random addressing on GPUs, requiring a two-pass decompression kernel into temporary `bf16` scratch VRAM before matrix multiplication.

The **`Q12` family (`Q12H`, `Q11B`, `Q12KV`)** instead uses **fixed-stride `O(1)` blocks** with integer bit-shift reconstruction (`exp8 = e_ref ± delta`) and small in-block or distributed exception pools. Every GPU subgroup lane computes its exact byte address at compile time and reconstructs exact IEEE-754 `float32`/`bfloat16` bits **inside registers mid-matmul or mid-FlashAttention** — **zero scratch buffer, zero calibration (`imatrix`), and `0` bit differences vs `BF16`**.

| GGML Type | Block Elements (`QK`) | Block Bytes | All-In Bits / Elem | Size vs `BF16` | Primary Use |
|---|---:|---:|---:|---:|---|
| `BF16` *(baseline)* | 1 | 2 B | `16.000 bpw` | `1.000×` | Uncompressed reference |
| **`GGML_TYPE_Q12H` (`43`)** | `256` | `412 B` | **`12.875 bpw`** | **`0.805×` (`-19.5%`)** | Universal lossless weights (any `ne0 % 256 == 0`) |
| **`GGML_TYPE_Q11B` (`44`)** | `256` *(slice-pooled)* | `372 B` | **`11.625 bpw`** | **`0.727×` (`-27.3%`)** | Narrow-exponent weights & MoE expert slices |
| **`GGML_TYPE_Q12KV` (`45`)** | `32` | `52 B` | **`13.000 bpw`** | **`0.8125×` (`-18.75%`)** | Live GPU KV Cache (`-ctk q12kv -ctv q12kv`) inside FlashAttention |

---

## 2. `GGML_TYPE_Q12H` (`12.875 bpw`, `412 B / 256` Weights)

```c
#define Q12H_MODE_SHIFT 0xFF
#define Q12H_SLOT_EMPTY 0xFFFF
#define QK12H 256

typedef struct {
    uint8_t  lut[16];          // [  0.. 15] Exponent LUT, OR Shift-Mode header when lut[0] == 0xFF
    uint8_t  epos[4];          // [ 16.. 19] Block indices (0..255) of up to 4 outlier weights
    uint16_t eval[4];          // [ 20.. 27] Raw bf16 bits of outliers; 0xFFFF (NaN) = empty slot
    uint8_t  nib[QK12H / 2];   // [ 28..155] 256 x 4-bit exponent codes (2 per byte)
    uint8_t  sm[QK12H];        // [156..411] 256 x (sign << 7 | mantissa) bytes
} block_q12h;                  // static_assert(sizeof(block_q12h) == 412)
```

### Two Lossless Decoding Modes (Backward-Compatible)
1. **Shift-Offset Fast Path (`lut[0] == 0xFF`, `~98.5%` of blocks):**
   - `lut[1]` stores `emin`, and all 256 weights have exponents in `[emin .. emin + 15]` with **zero exceptions**.
   - `lut[0] == 0xFF` is a collision-free marker because `0xFF` is the IEEE `Inf/NaN` exponent, which valid finite weights never take.
   - **Register-only GPU decode (no LUT read, no branch on exceptions):**
     ```glsl
     uint exp8 = emin + ix;
     float w = uintBitsToFloat(((s & 0x80u) << 24u) | (exp8 << 23u) | ((s & 0x7Fu) << 16u));
     ```
2. **LUT + 4-Exception Mode (`lut[0] != 0xFF`, `~1.5%` of blocks):**
   - `lut[0..15]` holds the 16 most frequent exponents in the 256-weight block (`0x00` included when subnormals/zeros appear).
   - Up to 4 remaining weights outside those 16 exponents are stored verbatim as raw `uint16_t` `bf16` values in `eval[0..3]` at positions `epos[0..3]`. Empty slots carry `eval[k] == 0xFFFF` (so `epos == 255` remains a valid weight index).
   - If a 256-weight block ever has `> 20` distinct exponents (`> 4` outliers), the strict lossless packer leaves that tensor in `BF16` (`0` tensors needed fallback across all `755` tensors of `Qwen3.8-27B`!).

---

## 3. `GGML_TYPE_Q11B` (`11.625 bpw`, `372 B / 256` Weights)

```c
#define QK11B 256

typedef struct {
    int32_t  pool_off;         // [  0..  3] p_start - 8 * b_in_slice (relative escape-pool pointer)
    uint8_t  e_top;            // [  4    ] Top exponent of 3-bit Shift-7 window [e_top-6 .. e_top]
    uint8_t  prefix_esc[7];    // [  5.. 11] Cumulative escape count before 32-weight groups 1..7
    uint8_t  esc_pool[8];      // [ 12.. 19] 8 shared outlier-exponent bytes contributed by this block
    uint32_t bp[24];           // [ 20..115] 8 groups x 3 uint32 bitplanes (p0, p1, p2) = 256 x 3-bit codes
    uint8_t  sm[QK11B];        // [116..371] 256 x (sign << 7 | mantissa) bytes
} block_q11b;                  // static_assert(sizeof(block_q11b) == 372)
```

### Bitplane + Distributed Escape Pool Design
- **3-Bit Bitplane Window (`codes 0..6`):** Covers `[e_top - 6 .. e_top]` (`128×` dynamic range, capturing `~97–99.5%` of weights in `3` bits instead of `4`).
- **In-Band Escape (`code 7`, `p0 & p1 & p2`):** Marks weights outside `[e_top - 6 .. e_top]` (such as exact `0.0` or rare tail values).
- **Hardware `bitCount` Rank Indexing + Slice-Local Pool Sharing:**
  - Within each 32-weight subgroup `g`, the escape mask is simply `esc32 = p0 & p1 & p2` (1 bitwise AND of the 3 bitplanes!).
  - Lane `lane`'s exact escape index in the slice is:
    ```glsl
    int q = block[ibi].pool_off + int(prefix_esc[g]) + bitCount(esc32 & ((1u << lane) - 1u));
    uint exp8 = block[ibi + (q >> 3)].esc_pool[q & 7];
    ```
  - Because each 256-weight block contributes `8` escape bytes (`3.125%` outlier budget averaged across the whole 2D matrix or MoE expert slice!), blocks with `9..15` zeros/outliers borrow spare escape slots from neighboring blocks with `0..5` outliers — while keeping every block an exact **fixed 372 bytes**!
  - **MoE Expert Invariant:** On 3D expert tensors (`[ne0, ne1, n_experts]`), `quantize_q11b` encodes each `ne0 × ne1` expert slice independently so `pool_off` never crosses an expert boundary during `mul_mat_id` or MoE expert caching.

---

## 4. `GGML_TYPE_Q12KV` (`13.000 bpw`, `52 B / 32` Elements — FlashAttention KV Cache)

```c
#define QK_Q12KV 32

typedef struct {
    uint8_t e_base;            // [ 0    ] Peak exponent of 14-octave window [e_base-13 .. e_base]
    uint8_t esc[3];            // [ 1.. 3] Up to 3 full 8-bit outlier exponents per 32-elem head slice
    uint8_t qs[QK_Q12KV / 2];  // [ 4..19] 32 x 4-bit codes
    uint8_t sm[QK_Q12KV];      // [20..51] 32 x (sign << 7 | mantissa) bytes
} block_q12kv;                 // static_assert(sizeof(block_q12kv) == 52)
```

### Why `QK = 32` for KV Cache?
- Attention head dimensions (`64`, `128`, `256`) require `QK <= 32` so every single-token `copy_to_quant` KV-cache write is self-contained inside one head row.
- **4-Bit Code Assignment:**
  - `0..13`: `exp8 = e_base - code` (**`16,384×` lossless dynamic range** within 32 elements!).
  - `14`: Exact `0.0` (or optional sub-`RELOM` — Relative Order of Magnitude — horizon zeroing when `e_base - exp > 13` and all `3` escape slots are full).
  - `15`: Full 8-bit lossless outlier exponent fetched from `esc[rank]`, where `rank = bitCount(esc_mask_before_j)`.
- Wired directly into Vulkan `copy_to_quant.comp`, `flash_attn.comp`, and split-KV `flash_attn_decode_phase_1.comp` (`-ctk q12kv -ctv q12kv`).

---

## 5. Whole-Model Bit-Exactness Proofs (`0` Bit Differences vs `BF16`)

Every model below was verified by dequantizing **every compressed tensor** back to IEEE-754 `float32`/`bfloat16` and comparing raw 32-bit patterns (`u32_orig != u32_decoded`) against the official HuggingFace `BF16` release:

| Model | Architecture | Original `BF16` | Packed (`Q11B + Q12H`) | Saved | Verified Weights | Differing Bits |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen/Qwen4-35B-A3B`** *(1M-ctx QSA + 256 Experts + PLE)* | `40` QSA + `256` Experts + PLE | `105.84 GiB` *(63.76 GiB compute trunk)* | **`77.18 GiB`** *(**`46.48 GiB`** compute trunk)* | **`-28.66 GiB` (`-27.1%`)** | Full trunk + `3M` expert sample | **`0` (100% `BF16`)** |
| **`Qwen/Qwen3.8-27B`** *(Dense + Mamba/GDN + Vision)* | `48` GDN SSM + `16` Full-Attn | `50.11 GiB` | **`40.04 GiB`** | **`-10.08 GiB` (`-20.1%`)** | `26,900,000,000` (`755/755` tensors) | **`0` (100% `BF16`)** |
| **`Qwen/Qwen3-Coder-Next-80B-A3B`** *(Backbone)* | `230` `BF16` Backbone Tensors | `2.80 GiB` | **`2.25 GiB`** | **`-19.5%`** | `1,402,470,400` (`230/230` tensors) | **`0` (100% `BF16`)** |
| **`openai/gpt-oss-120b`** *(Attn Out Backbone)* | `36` `4096`-wide `BF16` Tensors | `0.85 GiB` | **`0.68 GiB`** | **`-19.5%`** | `424,673,280` (`36/36` tensors) | **`0` (100% `BF16`)** |

### Hybrid Backbone-Lossless Proof on `Qwen4-35B-A3B` (`21.17 GiB` Compute Trunk -> Fits ONE `24 GB` Card!)
Pairing **100% bit-exact `Q12H/BF16` on all `43` QSA Full-Attention, Hyper-Connection, Sparse Indexer, & Embedding tensors** (`0` bit diffs) with dynamic-range-aware `Q6_K`/`Q5_K`/`IQ4_XS` expert tiers shrinks `Qwen4-35B-A3B` from `105.84 GiB` (`BF16`) / `55.32 GiB` (`Q8_0`) down to **`31.91 GiB` total (`21.17 GiB` GPU compute trunk + `1.48 GiB` native `MTP` head)**:
- **`0 / 80` (`0.0000%`) confident token flips** vs `55.32 GiB` `Q8_0` (`97.5%` Top-1 match, `Mean KLD = 0.0703`).
- Runs at **`44.7 tok/s` on a SINGLE `24 GB` Arc Pro B60** (`23.72 GB` VRAM, `0` spill), **`56.6 tok/s` tool-calling at `512K` context** across `56 GB` (`B65 32GB + B60 24GB`), and **`1,048,576` (`1M`) native context** with zero system-RAM spill.

---

## 6. Critical Vulkan Multi-Column (`NUM_COLS`) Implementation Note

In `ggml-vulkan`'s `mul_mat_vec.comp`, upstream places `for (uint j = 0; j < NUM_COLS; ++j)` as the **outer** loop and calls `dequantize4()` inside it — re-reading and re-decoding the same weights `NUM_COLS` times!
- Hoisting `dequantize4()` outside `NUM_COLS` (decoding each weight **once** into registers `v, v2` and dotting against `bv0_arr[0..NUM_COLS-1]`) + handing off to tiled cooperative-matrix GEMM at `N > 8` increased **`Qwen3.8-27B-Lossless`** multi-column throughput **5.65×** (`7.40 -> 41.82 tok/s` at `batch=8`) and boosted speculative `MTP` + `parallel=2` async-agent serving **2.65×–3.70×** (`5.96 -> 15.82–28.14 tok/s` single stream, `20.81 tok/s` combined 2-slot async decode).
