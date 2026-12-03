# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for window function shape inference."""

from __future__ import annotations

import unittest

import numpy as np
import onnx_ir as ir
import parameterized

from onnx_shape_inference import _registry
from onnx_shape_inference._ops._testing import (
    const_value,
    run_shape_inference_with_values,
    ts,
)

FLOAT = ir.DataType.FLOAT


class WindowTest(unittest.TestCase):
    def test_hamming_version_boundaries(self):
        self.assertEqual(_registry.registry.version_boundaries("", "HammingWindow"), (17, 29))

    @parameterized.parameterized.expand(
        [
            ("legacy", 17, {}, 1, ir.DataType.FLOAT),
            ("before_revision", 28, {}, 0, ir.DataType.DOUBLE),
            ("new_defaults", 29, {}, 1, None),
            ("new_symmetric", 29, {}, 0, ir.DataType.FLOAT16),
            ("new_alpha", 29, {"alpha": 0.75}, 1, ir.DataType.DOUBLE),
            ("new_beta", 29, {"beta": 0.25}, 0, ir.DataType.INT32),
            ("new_custom", 29, {"alpha": 0.5, "beta": 0.5}, 0, ir.DataType.FLOAT16),
            ("new_legacy_coefficients", 29, {"alpha": 25 / 46, "beta": 21 / 46}, 1, FLOAT),
        ]
    )
    def test_hamming_versions(self, _name, version, coefficients, periodic, output_dtype):
        attributes = {
            name: ir.AttrFloat32(name, value) for name, value in coefficients.items()
        }
        attributes["periodic"] = ir.AttrInt64("periodic", periodic)
        if output_dtype is not None:
            attributes["output_datatype"] = ir.AttrInt64("output_datatype", output_dtype)
        for size_dtype in (np.int32, np.int64):
            with self.subTest(size_dtype=size_dtype):
                size = const_value(np.array(10, dtype=size_dtype), dtype=size_dtype)
                size.dtype = ir.DataType.INT32 if size_dtype == np.int32 else ir.DataType.INT64
                actual = run_shape_inference_with_values(
                    "", "HammingWindow", [size], attributes, opset_version=version
                )
                self.assertEqual(actual, [ts(output_dtype or FLOAT, [10])])

    @parameterized.parameterized.expand([("scalar", []), ("unknown_rank", None)])
    def test_hamming_v29_dynamic_size(self, _name, shape):
        size = ir.Value(
            name="size",
            type=ir.TensorType(ir.DataType.INT32),
            shape=ir.Shape(shape) if shape is not None else None,
        )
        actual = run_shape_inference_with_values(
            "",
            "HammingWindow",
            [size],
            {
                "alpha": ir.AttrFloat32("alpha", 0.75),
                "beta": ir.AttrFloat32("beta", 0.25),
                "output_datatype": ir.AttrInt64("output_datatype", ir.DataType.DOUBLE),
            },
            opset_version=29,
        )
        self.assertEqual(actual, [ts(ir.DataType.DOUBLE, ["_d0"])])

    @parameterized.parameterized.expand(
        [
            ("blackman", "BlackmanWindow", 8),
            ("hann", "HannWindow", 16),
            ("hamming", "HammingWindow", 10),
        ]
    )
    def test_window_const_size(self, _name, op_type, size):
        actual = run_shape_inference_with_values(
            "", op_type, [const_value([size])], opset_version=21
        )
        self.assertEqual(actual, [ts(FLOAT, [size])])

    @parameterized.parameterized.expand(
        [
            ("blackman", "BlackmanWindow"),
            ("hann", "HannWindow"),
            ("hamming", "HammingWindow"),
        ]
    )
    def test_window_dynamic_size(self, _name, op_type):
        size = ir.Value(name="size", type=ir.TensorType(ir.DataType.INT64), shape=ir.Shape([]))
        actual = run_shape_inference_with_values("", op_type, [size], opset_version=21)
        self.assertEqual(actual, [ts(FLOAT, ["_d0"])])


if __name__ == "__main__":
    unittest.main()
