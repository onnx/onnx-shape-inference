# BirdNET shape inference and OnnxSlim integration

BirdNET exposed two separate reasons that replacing OnnxSlim's native shape
inferencer left extra shape-computation nodes:

1. `Shape` produces `[batch, 144000]` as INT64 and the model casts it to INT32.
   An unbounded batch may overflow, but discarding the entire vector also loses
   the provably representable `144000`. Per-element Cast propagation recovers
   the concrete width. An explicit batch bound additionally preserves the batch
   symbol through narrowing casts.
2. OnnxSlim's native inference materializes selected known values as initializers.
   Shape annotations and JSON hints alone do not provide the same input to its
   constant folder. `materialize_constants=True` bridges these proven facts to
   the serialized model so the downstream optimizer can fold the computation.

Neither change assumes that an arbitrary INT64 value fits INT32. Bounds are
explicit caller preconditions, and constant materialization is an opt-in graph
transformation. Default inference retains the original graph structure.

## Measured results

The original model has 364 nodes, 37 Reshapes, and six dynamic shape inputs.
With OnnxSlim commit `4ba219b05e41d403eac5e7cf1b6ef68ee214966d`:

| Pipeline | Nodes | Reshape | Dynamic Reshape shape inputs |
|---|---:|---:|---:|
| OnnxSlim native | 300 | 19 | 0 |
| OnnxSlim with the 0.4.7 external inferencer | 343 | 24 | 4 |
| OnnxSlim with per-element Cast propagation, without materialization | 325 | 24 | 0 |
| OnnxSlim with explicit batch bounds and materialized external inference | 300 | 19 | 0 |
| Bounded inference → ONNX Script 0.7.1, directly using the same IR without materialization | 322 | 32 | 4 |
| Bounded inference → protobuf round trip → ONNX Script 0.7.1, without materialization | 364 | 37 | 6 |
| Bounded/materialized inference → ONNX Script 0.7.1 | 322 | 32 | 4 |
| Bounded/materialized inference → ONNX Script → OnnxSlim | 300 | 19 | 0 |

The bounded/materialized replacement matches the native result's operator counts.
For every pipeline, outputs matched the original model bit-for-bit on seeded
random float32 inputs at batch sizes 1, 2, and 4, and a batch-one zero input.
ORT graph optimizations were disabled for these comparisons. These sampled
checks do not establish correctness for all inputs. All inferred/optimized
models passed ONNX's full checker; the original file has a pre-existing 4 vs 5
shape annotation mismatch.

In a separate local timing run after tests finished, median optimization time
over three runs after one untimed warmup was 0.591 s for native OnnxSlim and
0.193 s for the bounded/materialized replacement. This is an optimization-time
comparison on this machine, not evidence of an inference-time speedup.

Test identity:

- [Model revision](https://huggingface.co/justinchuby/BirdNET-onnx/blob/650fcdf750f271205fd12758fcc66953cb223a6f/model.onnx)
- Model SHA-256: `03f58f51eec117866e4896ceb90dda4723d3d3d9eb9a3be0e82a6e626274ce40`
- ONNX 1.22.0, ONNX IR 1.0.0, ONNX Script 0.7.1, ONNX Runtime 1.29.0,
  NumPy 2.3.4, SymPy 1.14.0; macOS ARM64, Python 3.13
- [Original comparison](https://github.com/inisis/OnnxSlim/issues/291#issuecomment-8144654603)

## Direct IR use with ONNX Script

Keep the inferred model in memory and pass it directly to the optimizer:

```python
import onnx_ir as ir
import onnxscript.optimizer

from onnx_shape_inference import infer_symbolic_shapes

model = ir.load("model.onnx")
infer_symbolic_shapes(model, symbolic_dim_bounds={"unk__1797": (0, 2**31 - 1)})
onnxscript.optimizer.optimize(model)
ir.save(model, "birdnet-script-optimized.onnx")
```

This keeps inference's default `materialize_constants=False`: inference annotates
the IR and the optimizer owns graph rewriting. ONNX Script 0.7.1 reads fully
known `const_value` annotations directly, but does not import this package's
partial `sym_data` JSON hints into its own symbolic-value map. Serializing the
model between these calls discards intermediate `const_value` annotations,
which explains the difference between 322 and 364 nodes above. Materialization
is an optional bridge for protobuf consumers, not a prerequisite for this IR path.

## Reproduce the external replacement

Use a checkout containing the bound and materialization options, the model above,
and the OnnxSlim/package versions recorded above. The model's actual batch symbol
is `unk__1797`; it remains dynamic rather than being fixed to a test batch size.

```python
import onnx
import onnx_ir as ir
import onnxslim
import onnxslim.core

from onnx_shape_inference import infer_symbolic_shapes


def external_infer(proto):
    model = ir.serde.deserialize_model(proto)
    infer_symbolic_shapes(
        model,
        symbolic_dim_bounds={"unk__1797": (0, 2**31 - 1)},
        materialize_constants=True,
    )
    return ir.serde.serialize_model(model)


native_infer = onnxslim.core.shape_infer
onnxslim.core.shape_infer = external_infer
try:
    optimized = onnxslim.slim(onnx.load("model.onnx"))
finally:
    onnxslim.core.shape_infer = native_infer

onnx.checker.check_model(optimized, full_check=True)
onnx.save(optimized, "birdnet-optimized.onnx")
```

The explicit upper bound is an assumption about supported inputs, not an inferred
fact or a runtime guard. Callers must keep runtime batches within the declared
range. Narrowing casts without sufficient bounds preserve only known safe
elements and replace unsafe lanes with fresh unknowns.
