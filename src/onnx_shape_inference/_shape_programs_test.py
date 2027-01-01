# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end propagation and export of partially known shape programs."""

from __future__ import annotations

import json
import unittest

import numpy as np
import onnx
import onnx_ir as ir
import parameterized
from onnx.reference import ReferenceEvaluator

from onnx_shape_inference import SYM_DATA_KEY, infer_symbolic_shapes


def _shape_program():
    """Build the Shape/Cast/Split arithmetic used by BirdNET's frame extraction."""
    x = ir.Value(name="x", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape(["B", 12]))
    splits = ir.val("splits", const_value=ir.tensor([1, 1], dtype=ir.DataType.INT64))
    divisor = ir.val("divisor", const_value=ir.tensor([2], dtype=ir.DataType.INT32))
    shape = ir.Node("", "Shape", [x], num_outputs=1)
    cast = ir.Node(
        "",
        "Cast",
        shape.outputs,
        attributes=[ir.AttrInt64("to", ir.DataType.INT32)],
        num_outputs=1,
    )
    batch = ir.Value(name="batch")
    width = ir.Value(name="width")
    split = ir.Node("", "Split", [cast.outputs[0], splits], outputs=[batch, width])
    divide = ir.Node("", "Div", [width, divisor], outputs=[ir.Value(name="half_width")])
    graph = ir.Graph(
        [x],
        [batch, divide.outputs[0]],
        nodes=[shape, cast, split, divide],
        initializers=[splits, divisor],
        opset_imports={"": 21},
        name="shape_program",
    )
    return ir.Model(graph, ir_version=10), batch, width, divide.outputs[0]


class ShapeProgramTest(unittest.TestCase):
    @parameterized.parameterized.expand([(False,), (True,)])
    def test_default_keeps_graph_structure_and_exposes_ir_constants(self, bounded):
        model, _, width, half_width = _shape_program()
        graph = model.graph
        nodes = list(graph)
        wiring = [(tuple(node.inputs), tuple(node.outputs)) for node in nodes]
        names = {value: value.name for node in nodes for value in node.outputs}
        inputs, outputs = list(graph.inputs), list(graph.outputs)
        initializers = dict(graph.initializers)

        infer_symbolic_shapes(model, symbolic_dim_bounds={"B": (0, 1024)} if bounded else None)

        self.assertEqual(list(graph), nodes)
        self.assertEqual([(tuple(n.inputs), tuple(n.outputs)) for n in graph], wiring)
        self.assertEqual({value: value.name for value in names}, names)
        self.assertEqual(list(graph.inputs), inputs)
        self.assertEqual(list(graph.outputs), outputs)
        self.assertEqual(dict(graph.initializers), initializers)
        np.testing.assert_array_equal(width.const_value.numpy(), [12])
        np.testing.assert_array_equal(half_width.const_value.numpy(), [6])

    def test_narrowing_preserves_known_width_without_assuming_batch_bound(self):
        model, batch, width, half_width = _shape_program()
        infer_symbolic_shapes(model)
        self.assertEqual(json.loads(width.metadata_props[SYM_DATA_KEY]), [12])
        self.assertEqual(json.loads(half_width.metadata_props[SYM_DATA_KEY]), [6])
        self.assertNotEqual(json.loads(batch.metadata_props[SYM_DATA_KEY]), ["B"])
        self.assertEqual(len(model.graph.initializers), 2)
        self.assertIs(model.graph.outputs[1], half_width)

    def test_bound_preserves_batch_symbol_and_dynamic_input(self):
        model, batch, _, _ = _shape_program()
        infer_symbolic_shapes(model, symbolic_dim_bounds={"B": (0, 2**31 - 1)})
        self.assertEqual(json.loads(batch.metadata_props[SYM_DATA_KEY]), ["B"])
        self.assertEqual(model.graph.inputs[0].shape, ir.Shape(["B", 12]))
        self.assertIsNone(batch.const_value)

    @parameterized.parameterized.expand([(False,), (True,)])
    def test_materialized_outputs_survive_serialization_and_match_execution(self, bounded):
        model, _, _, _ = _shape_program()
        bounds = {"B": (0, 1024)} if bounded else None
        infer_symbolic_shapes(model, symbolic_dim_bounds=bounds)
        original = ir.to_proto(model)
        infer_symbolic_shapes(model, symbolic_dim_bounds=bounds, materialize_constants=True)
        self.assertIn("width", model.graph.initializers)
        self.assertIn("half_width", model.graph.initializers)
        self.assertEqual([v.name for v in model.graph.outputs], ["batch", "half_width"])
        self.assertEqual(model.graph.inputs[0].shape, ir.Shape(["B", 12]))

        exported = ir.to_proto(model)
        onnx.checker.check_model(exported, full_check=True)
        before, after = ReferenceEvaluator(original), ReferenceEvaluator(exported)
        for batch_size in (0, 1, 2, 4):
            with self.subTest(batch_size=batch_size):
                feeds = {"x": np.zeros((batch_size, 12), dtype=np.float32)}
                for expected, actual in zip(before.run(None, feeds), after.run(None, feeds)):
                    np.testing.assert_array_equal(actual, expected)
        reloaded = ir.from_proto(exported)
        initializers = set(reloaded.graph.initializers)
        infer_symbolic_shapes(reloaded, symbolic_dim_bounds=bounds, materialize_constants=True)
        self.assertEqual(set(reloaded.graph.initializers), initializers)

    def test_materialization_ignores_untrusted_metadata(self):
        x = ir.val("x", dtype=ir.DataType.INT64, shape=[1])
        relu = ir.Node("", "Relu", [x], outputs=[ir.Value(name="y")])
        relu.outputs[0].metadata_props[SYM_DATA_KEY] = "[42]"
        model = ir.Model(
            ir.Graph([x], relu.outputs, nodes=[relu], opset_imports={"": 21}), ir_version=10
        )
        infer_symbolic_shapes(model, materialize_constants=True)
        self.assertEqual(len(model.graph.initializers), 0)
        self.assertIs(model.graph.outputs[0], relu.outputs[0])

    def test_materialization_preserves_single_output_names_and_avoids_collisions(self):
        x = ir.val("_inferred_constant_source_0", dtype=ir.DataType.FLOAT, shape=[3, 4])
        shape = ir.Node("", "Shape", [x], outputs=[ir.Value(name="result")])
        model = ir.Model(
            ir.Graph(
                [x], shape.outputs, nodes=[shape], opset_imports={"": 21}, name="collision"
            ),
            ir_version=10,
        )
        infer_symbolic_shapes(model, materialize_constants=True)
        self.assertEqual(model.graph.outputs[0].name, "result")
        self.assertEqual(shape.outputs[0].name, "_inferred_constant_source_1")
        self.assertIn("result", model.graph.initializers)
        onnx.checker.check_model(ir.to_proto(model), full_check=True)

    def test_materialization_handles_branch_local_constants(self):
        cond = ir.val("cond", dtype=ir.DataType.BOOL, shape=[])
        x = ir.val("x", dtype=ir.DataType.FLOAT, shape=[3, 4])
        branches = []
        for name in ("then", "else"):
            shape = ir.Node("", "Shape", [x], outputs=[ir.Value(name=f"{name}_shape")])
            branches.append(ir.Graph([], shape.outputs, nodes=[shape], name=name))
        node = ir.Node(
            "",
            "If",
            [cond],
            num_outputs=1,
            attributes=[
                ir.AttrGraph("then_branch", branches[0]),
                ir.AttrGraph("else_branch", branches[1]),
            ],
        )
        model = ir.Model(
            ir.Graph(
                [cond, x], node.outputs, nodes=[node], opset_imports={"": 21}, name="branches"
            ),
            ir_version=10,
        )
        infer_symbolic_shapes(model, materialize_constants=True)
        for graph, name in zip(branches, ("then_shape", "else_shape")):
            self.assertIn(name, graph.initializers)
            self.assertEqual(graph.outputs[0].name, name)
        onnx.checker.check_model(ir.to_proto(model), full_check=True)
