from __future__ import annotations

from pathlib import Path

import numpy as np

from quantrl.deployment.artifacts import pack_nibbles, read_bundle, unpack_nibbles


def export_onnx(
    bundle: Path, output: Path, integer: bool = False, half: bool = False, packed4: bool = False
) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    manifest, arrays = read_bundle(bundle)
    nodes = []
    initializers = []
    dtype = np.float16 if half else np.float32
    tensor_type = TensorProto.FLOAT16 if half else TensorProto.FLOAT

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(kind, inputs, output, **attrs):
        nodes.append(helper.make_node(kind, inputs, [output], name=output, **attrs))
        return output

    x = "inputs"
    if half:
        x = op("Cast", [x], "half_inputs", to=tensor_type)
    for i, spec in enumerate(manifest["layers"]):
        if spec["activation_bits"] != 32:
            scale = constant(f"as{i}", np.array(spec["activation_scale"], dtype=dtype))
            x = op("Div", [x, scale], f"div{i}")
            x = op("Round", [x], f"round{i}")
            x = op(
                "Clip",
                [
                    x,
                    constant(f"lo{i}", np.array(spec["low"], dtype=dtype)),
                    constant(f"hi{i}", np.array(spec["high"], dtype=dtype)),
                ],
                f"clip{i}",
            )
            if integer:
                offset = 128 if spec["high"] > 127 else 0
                if offset:
                    x = op(
                        "Sub",
                        [x, constant(f"offset{i}", np.array(offset, np.float32))],
                        f"center{i}",
                    )
                x = op("Cast", [x], f"qi{i}", to=TensorProto.INT8)
                w = arrays[f"q{i}"]
                x = op("MatMulInteger", [x, constant(f"w{i}", w.T.copy())], f"imm{i}")
                if offset:
                    correction = (offset * w.astype(np.int32).sum(1)).astype(np.int32)
                    x = op("Add", [x, constant(f"correction{i}", correction)], f"corrected{i}")
                x = op("Cast", [x], f"float{i}", to=TensorProto.FLOAT)
                combined = arrays[f"s{i}"] * np.float32(spec["activation_scale"])
                x = op("Mul", [x, constant(f"combined{i}", combined)], f"scaled{i}")
            else:
                x = op("Mul", [x, scale], f"dequant{i}")
        elif integer:
            raise ValueError("Integer export needs frozen activation quantization")
        if packed4:
            n, k = spec["shape"]
            blocks = (k + 31) // 32
            q = unpack_nibbles(arrays[f"p{i}"], (n, k)) + 1
            q = np.pad(q, ((0, 0), (0, blocks * 32 - k)), constant_values=8)
            packed_weight = pack_nibbles(q).reshape(n, blocks, 16)
            scales = np.repeat(arrays[f"s{i}"][:, None], blocks, axis=1).reshape(-1)
            x = op(
                "MatMulNBits",
                [x, constant(f"w{i}", packed_weight), constant(f"ws{i}", scales)],
                f"mm{i}",
                domain="com.microsoft",
                K=k,
                N=n,
                bits=4,
                block_size=32,
                accuracy_level=0,
            )
        elif not integer:
            x = op(
                "MatMul", [x, constant(f"w{i}", arrays[f"w{i}"].T.astype(dtype).copy())], f"mm{i}"
            )
        x = op("Add", [x, constant(f"b{i}", arrays[f"b{i}"].astype(dtype))], f"bias{i}")
        if i < len(manifest["layers"]) - 1:
            x = op("Relu", [x], f"relu{i}")
    x = op("Tanh", [x], "tanh_actions" if half else "actions")
    if half:
        op("Cast", [x], "actions", to=TensorProto.FLOAT)
    dims = manifest["dimensions"]
    graph = helper.make_graph(
        nodes,
        "quantrl_deterministic_actor",
        [
            helper.make_tensor_value_info(
                "inputs", TensorProto.FLOAT, ["batch", dims["observation_dim"] + dims["goal_dim"]]
            )
        ],
        [
            helper.make_tensor_value_info(
                "actions", TensorProto.FLOAT, ["batch", dims["action_dim"]]
            )
        ],
        initializers,
    )
    imports = [helper.make_opsetid("", 17)]
    if packed4:
        imports.append(helper.make_opsetid("com.microsoft", 1))
    model = helper.make_model(graph, opset_imports=imports, ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, output)
