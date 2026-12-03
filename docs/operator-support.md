# Released operator support

## HammingWindow opset 29 (2026-12-03)

[onnx/onnx#8874](https://github.com/onnx/onnx/pull/8874) adds optional FLOAT
`alpha` and `beta` attributes, defaulting to `0.54` and `0.46` instead of the
fixed `25/46` and `21/46` coefficients in version 17. Both revisions share
the existing window inference helper: a constant scalar INT32/INT64 `size`
gives shape `[size]`, otherwise the output has one fresh symbolic dimension.
`output_datatype` selects the output dtype (default FLOAT); `periodic`,
`alpha`, and `beta` do not affect shape or dtype. Version 29 is explicitly
registered, and version 17 remains supported. No numerical window evaluation
or installed opset-29 schema is required.

## LinearAttention opset 29 (2026-11-16)

The follow-up [onnx/onnx#8693](https://github.com/onnx/onnx/pull/8693)
adds a fourteenth opset-29 schema after the inventory below. Inference follows
the [upstream schema and shared inference helper](https://github.com/onnx/onnx/blob/cb7fbbff6b743c379d715386ee1a8c09c48bf99a/onnx/defs/nn/utils.cc):

- Positive `v_num_heads` expands compact Q/K heads adjacently; value, state and
  gates use that head count, and output width is `v_num_heads * d_v`.
  Zero/omitted `v_num_heads` retains query GQA/MQA.
- Optional `states` is `[B,T,H_state,d_k,d_v]`, including empty chunks.
  Both state outputs inherit `past_state`'s dtype, even when unknown; only an
  omitted state defaults to the query dtype.
- Shared dimensions are refined from inputs, state and gates. Head counts,
  positive head widths, packed divisibility, gate widths and update-rule inputs
  are validated. Symbolic head-width arithmetic is retained.

Opsets 27/28 keep their existing handler, including historical zero-width support.
Scale, normalization guidance and the `chunk_size` implementation hint do not
change output shape or dtype. No installed ONNX schema is required.

## Upstream opset 29 (2026-11-12)

All **13 standard-domain schemas with `since_version=29`** were audited against
ONNX main at
[`3c41120`](https://github.com/onnx/onnx/tree/3c41120b9c69657a1dd13407b080bd451ed06c9c).
The authoritative inventory is
[`OpSet_Onnx_ver29`](https://github.com/onnx/onnx/blob/3c41120b9c69657a1dd13407b080bd451ed06c9c/onnx/defs/operator_sets.h#L1522-L1551),
not the installed ONNX wheel, which may omit recent additions.

| Schema | Change from previous schema and inference coverage |
|--------|----------------------------------------------------|
| `Expm1`, `Log1p` | New unary float operators; preserve shape and dtype (FLOAT16/BFLOAT16/FLOAT/DOUBLE), including unknown rank |
| `LogCumSumExp` | New inclusive cumulative log-sum-exp; preserve floating dtype/shape, validate rank >= 1 and the `axis` attribute (default 0); no axis input |
| `GroupedMatMul` | New `[M,K]` by `[G,K,N]` operation selected by INT32/INT64 `[M,S]` indices; output `[M,S,N]`; support `transB` and optional `[G,N]` bias, validating/refining shared dimensions |
| `DequantizePacked` | New UINT8 byte-vector decoder; infer literal `shape` and `output_dtype` (default FLOAT); validate all 27 fixed GGUF formats, block alignment, exact byte length, empty tensors, and INT64 size limits |
| `Pack` | New UINT8 code packing; `bits` or `radix`/`group_size`, arbitrary `axis`, UINT8/UINT32 storage selected by `output_type`; output axis is `ceil(ceil(N/group_size)*group_width/word_bits)` |
| `Unpack` | New UINT8/UINT32 storage unpacking to UINT8 codes; scalar INT64 `count` sets the output axis, including symbolic data; validate exact packed length when known |
| `Gemm` | Revised from v13: A now has rank >= 1, `transA` swaps its last two axes (no-op on vectors), B remains rank 2; output `[...,N]`; optional C must broadcast unidirectionally; dtype set is unchanged |
| `CausalConvWithState` | Revised from v27: new `dilation` (default 1); history becomes `(K-1)*dilation`; validate/refine input, kernel, optional bias/past state, activation, and effective-kernel limits; output type set and channels-first layout are unchanged |
| `ScatterND` | Revised from v18: INT32 indices and `mean` reduction; existing data-shaped/type-preserving geometry remains correct; new handler validates reduction and rejects BOOL/STRING/complex mean |
| `ScatterElements` | Revised from v18: `mean` reduction with the same validation; INT32 indices were already allowed; output dtype/shape remain data's |
| `GatherND` | Revised from v13: INT32 indices alongside INT64; existing handler already handles both and `batch_dims`, without a geometry/type change |
| `MeanVarianceNormalization` | Revised from v13: `epsilon` and clarified negative/empty axes; existing unary handler already preserves the unchanged output shape and floating dtype |

New handlers are registered only from opset 29; changed Gemm, causal convolution,
and scatter inference dispatch separately from older versions. No numerical
evaluation is performed by these handlers. New type support is propagated without
depending on an installed schema registry. Pack/Unpack additionally retain symbolic
axis arithmetic and known symbolic counts. The opset-29 LogSoftmax function-body
builder update does not introduce a `since_version=29` schema or change its
shape/type rule.

## Release audit (2026-10-19)

The audit uses the latest **released**, non-prerelease versions advertised by both
GitHub releases and the package index:

| Upstream | Release | Schema source |
|----------|---------|---------------|
| ONNX | [1.23.2](https://github.com/onnx/onnx/releases/tag/v1.23.2), default-domain opset 28 | `onnx.defs.get_all_schemas()` and `get_all_schemas_with_history()` |
| ONNX Runtime | [1.31.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.31.0) | `onnxruntime.capi._pybind_state.get_all_operator_schema()` |
| ONNX Runtime comparison baseline | 1.29.0 | The same API, imported in a separate process from an isolated installation |

Every latest schema was compared with `registry.get(domain, name, since_version)`.
The ORT comparison includes all domains, not just the operators present in the
ONNX backend corpus. A separate comparison of attributes, input/output contracts,
and release-tag C++ inference definitions checks meaningful changes to existing
operator names. An older registration remains valid for a newer schema when its
shape/type rule is unchanged; registration version numbers are not coverage gaps
by themselves.

Authoritative ORT sources:
[generated contrib schemas](https://github.com/microsoft/onnxruntime/blob/v1.31.0/docs/ContribOperators.md),
[attention/recurrent definitions](https://github.com/microsoft/onnxruntime/blob/v1.31.0/onnxruntime/core/graph/contrib_ops/bert_defs.cc),
[other contrib definitions](https://github.com/microsoft/onnxruntime/blob/v1.31.0/onnxruntime/core/graph/contrib_ops/contrib_defs.cc),
[quantization definitions](https://github.com/microsoft/onnxruntime/blob/v1.31.0/onnxruntime/core/graph/contrib_ops/quantization_defs.cc),
and [CSA window planning](https://github.com/microsoft/onnxruntime/blob/v1.31.0/onnxruntime/contrib_ops/cpu/sparse/sparse_attention_indexer_common.h).

## New operator coverage

`SwiGLU` is new in standard ONNX opset 28. Its two input shapes must be identical:
it does **not** broadcast. The output preserves the common shape and dtype.

All 13 contrib names added between the ORT 1.29.0 and 1.31.0 schema APIs are
registered at `com.microsoft` version 1:

| Operator | Inference behavior |
|----------|--------------------|
| `BranchwiseRMSNorm`, `ScaledSiLU` | Preserve activation shape and dtype, including unknown rank |
| `HyperConnectionPreMix` | Remove the branch axis for grouped streams; divide the final width by `num_branches` for flattened streams |
| `HyperConnectionPostMix` | Preserve the stream shape and dtype |
| `EngramGate` | Both the primary and optional normalized outputs preserve the key's hyper-connection layout |
| `NGramHashMapping` | Append `(max_ngram_size - 1) * n_head_per_ngram` to the ID shape; infer trailing-ID carry state |
| `VarlenNGramHashMapping` | Infer packed hash IDs, per-request ID/INT32 segment state, and compact prefix-state updates |
| `VarlenCausalConvWithState` | Preserve token-major activations; infer dilated per-request carry state and optional compact updates |
| `GatedDeltaNet` | Support separate and packed QKV, token-major and padded inputs, V-major recurrent state, and compact transition factors; state outputs are always FLOAT |
| `SparseAttentionIndexer` | Infer QSA/CSA selection capacity, growing versus fixed-capacity keys, and CSA overlap/leftover buffer shapes |
| `PackedSparseAttentionIndexer` | Infer packed indices/counts, fixed-size state outputs, and optional QSA compact updates; preserve the empty QSA gate-output slot |
| `SparsePagedAttention` | Reuse paged QKV output geometry and preserve each cache's storage dtype and shape |
| `DynamicSparseAttention` | Infer packed or separate dense QKV output width, fixed-capacity caches, and constant-total-length prefill caches |

Symbolic arithmetic preserves relationships such as batch size being the length
of cumulative offsets minus one, dilated state length, flattened stream widths,
and growing QSA cache lengths. Truly unresolved dimensions receive fresh symbols.
Optional empty output slots are not populated.

## New semantics of existing operators

- Contrib `CausalConvWithState` supports `dilation` and `channels_last`, including
  split trailing channel axes and a leading `state_window` axis.
- Contrib `GroupQueryAttention` with `sliding_window_cache=1` preserves cache
  capacity instead of appending the current sequence length. Its optional QK
  output still uses absolute total sequence length, not window capacity.
- Contrib `PagedAttention` accepts packed INT4/FLOAT4 latent cache widths,
  including the rounded-up byte count for an odd logical head width.
- Packed-token `MoE`/`QMoE`, inverse-GQA `LinearAttention`, and quantized
  `PagedAttention` cache aliases already follow the released output rules; they
  do not need duplicate registrations. Changes to gate activations, expert weight
  quantization, cache metadata bounds, and activation scales do not change their
  output shape/type rules.
- ONNX opset 28 adds signed `BitShift`, floating-point floor `Mod`, and a
  `SpaceToDepth` `mode` attribute. Existing inference already handles their dtype,
  broadcast, and spatial shape rules. Other opset-28 schema revisions extend
  accepted types or numerical behavior without changing output geometry.

The generated ONNX backend corpus remains enabled in full; no cases are skipped
or filtered to achieve this coverage.

## GemmFloat8 shape and output type

Contrib `GemmFloat8` uses rank-2 Gemm geometry, including `transA` and `transB`
(both default to zero). The output type comes from its `dtype` attribute, which
defaults to FLOAT, not from either input's type. This also applies when an input
shape is unknown. Optional bias and scale inputs do not change output geometry.
Standard `Gemm` continues to preserve its input type, while `GemmFastGelu`
retains MatMul's batched geometry and its activation type.

## FLOAT6 validation against upstream IR (2026-10-20)

ONNX 1.23.2's `Cast-28`, `QuantizeLinear-28`, and `DequantizeLinear-28`
FLOAT6 extensions are tested against **onnx/ir-py main commit
[`7c31e12fb31a852e1746f66dc2db5cff905a8ec5`](https://github.com/onnx/ir-py/commit/7c31e12fb31a852e1746f66dc2db5cff905a8ec5)**.
That checkout reports version `1.1.0`; this is a tested source revision, not a
claim that `1.1.0` is released. Its `DataType.FLOAT6E2M3` and `FLOAT6E3M2`
match ONNX's enum values 27 and 28 and both have a six-bit width.

The existing generic Cast and context/engine type propagation can carry these
types without new registrations or dtype substitution. Regression tests compare
shape and dtype with released ONNX inference for both formats:

- Cast to/from FLOAT6 preserves scalar, concrete, symbolic, and unknown shapes.
- QuantizeLinear obtains FLOAT6 from `output_dtype` or the zero point. Explicit
  `output_dtype=0` means unspecified, not an UNDEFINED output; a specified dtype
  must agree with a typed zero point. An untyped zero point does not imply UINT8.
- DequantizeLinear accepts FLOAT6 inputs, but its output is the scale's floating
  type or the explicit floating output type, **not** FLOAT6. An explicit
  `output_dtype=0` still selects the scale's type.
- Per-tensor, per-axis, and blocked quantization preserve logical dimensions,
  regardless of six-bit storage. Full-graph quantize/cast/dequantize propagation
  and ONNX type serialization round trips preserve the exact FLOAT6 enum IDs.

The CI compatibility job pins this IR commit and runs the full suite, including
the complete generated backend corpus. Normal released-IR jobs remain enabled.
The public runtime dependency stays `onnx-ir>=0.2.0`; users are **not** required
to install a Git-main dependency. With released `onnx-ir 1.0.0`, only FLOAT6-specific
tests are feature-gated with an explicit missing-enum reason. All other tests,
including quantization-default/error regressions, continue to run.

Validation used separate worktree-local Python 3.12.7 environments with
ONNX 1.23.2 and ONNX Runtime 1.31.0:

| IR build | Cast/quantization targeted suite | Full suite |
|----------|----------------------------------|------------|
| Pinned upstream main above | 137 passed, no skips | 3,891 passed + 80 subtests, no skips |
| Released 1.0.0 | 49 passed; 88 FLOAT6-only tests gated | 3,803 passed + 80 subtests; the same 88 tests gated |

The targeted suite includes `_float6_test.py`, `_cast_test.py`, and
`_normalization_test.py`. The complete generated backend corpus runs unchanged in
both environments; none of its cases are gated. Repository-wide lint/format,
dependency consistency, and diff whitespace checks pass.

To reproduce the source-version validation in a separate environment:

```powershell
python -m venv .venv-float6
.\.venv-float6\Scripts\python.exe -m pip install -r requirements\ci\requirements.txt -e . `
  "onnx==1.23.2" "onnxruntime==1.31.0" `
  "onnx-ir @ git+https://github.com/onnx/ir-py.git@7c31e12fb31a852e1746f66dc2db5cff905a8ec5"
.\.venv-float6\Scripts\python.exe -m pytest src\onnx_shape_inference\_ops\_float6_test.py -q
.\.venv-float6\Scripts\python.exe -m pytest -q
```

## Remaining limitations

- **Released-IR FLOAT6 representation:** FLOAT6 shape/type support is verified
  with the pinned upstream IR revision above. The audited released `onnx-ir 1.0.0`
  still cannot represent either FLOAT6 dtype; using those models requires an IR
  build exposing the new enums until upstream releases that support. No fallback
  to a different dtype is provided. These tests exercise shape/type metadata, not
  numerical FLOAT6 conversion or quantization kernels.
- CSA buffer sizes that depend on unresolved symbolic window-plan branches remain
  fresh unknown dimensions rather than assuming whether a window closes.
  Runtime selection values, hash values, and recurrent state contents are not
  propagated as shape-tensor data.
- Older missing schemas are not new release gaps. Standard-domain ONNX operator
  names are covered, but historical `ai.onnx.ml` operators (including map-based
  transforms, classifiers/regressors, and `ZipMap`) and training `Gradient` still
  have gaps. ORT also has older unsupported search/decoder, quantization, and
  hashing/embedding operators, deprecated standard-domain operators, TensorRT
  plugin schemas, and `com.ms.internal.nhwc` / `com.microsoft.nchwc` layout ops.
  Those need separate schema-specific implementations, not aliases based on names.

To repeat the name audit after collecting the registry:

```python
import onnx
from onnxruntime.capi import _pybind_state

from onnx_shape_inference import registry

registry.collect()
for schemas in (
    onnx.defs.get_all_schemas(),
    _pybind_state.get_all_operator_schema(),
):
    missing = sorted({
        (schema.domain, schema.name, schema.since_version)
        for schema in schemas
        if registry.get(schema.domain, schema.name, schema.since_version) is None
    })
    print(missing)
```

This reports name/version dispatch only. Check changed schema contracts and
upstream inference code as well before claiming semantic coverage.
