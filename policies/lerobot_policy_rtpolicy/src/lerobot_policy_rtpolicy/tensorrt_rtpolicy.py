"""The DINOv3 ConvNeXt backbone as a TensorRT engine, for `vision_runtime="tensorrt"` at inference.

The engine is built from an fp16 ONNX export of the backbone the first time a policy runs, and cached under
``$XDG_CACHE_HOME/lerobot_policy_rtpolicy`` (``~/.cache`` by default), keyed by the backbone weights, the input
shape, the GPU and the TensorRT version. Needs the `rtpolicy_tensorrt` extra (tensorrt, onnx, onnxscript).
"""

import copy
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


def engine_cache_dir() -> Path:
    """Where built engines are kept."""
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "lerobot_policy_rtpolicy"


class _LastHiddenState(nn.Module):
    """The backbone with a tensor output, for the ONNX export."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, pixel_values: Tensor) -> Tensor:
        return self.backbone(pixel_values=pixel_values).last_hidden_state


def _engine_key(backbone: nn.Module, shape: tuple[int, ...], trt_version: str) -> str:
    """Hash of everything the engine depends on."""
    digest = hashlib.sha256()
    for tensor in backbone.state_dict().values():
        digest.update(tensor.detach().to("cpu", torch.float16).numpy().tobytes())
    digest.update(repr((shape, torch.cuda.get_device_name(), trt_version)).encode())
    return digest.hexdigest()[:16]


def _build_engine(
    trt: Any, backbone: nn.Module, shape: tuple[int, ...], device: torch.device, path: Path
) -> None:
    """Export the backbone in fp16 to ONNX and build a strongly typed engine for `shape` at `path`."""
    model = _LastHiddenState(copy.deepcopy(backbone).to(device=device, dtype=torch.float16).eval())
    example = torch.randn(shape, device=device, dtype=torch.float16)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        onnx_path = Path(tmp) / "backbone.onnx"
        torch.onnx.export(
            model,
            (example,),
            str(onnx_path),
            input_names=["pixel_values"],
            output_names=["last_hidden_state"],
            dynamo=True,
            external_data=True,
        )
        if not parser.parse_from_file(str(onnx_path)):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT could not parse the backbone's ONNX export: {errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build the backbone engine; see the TensorRT log above.")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_bytes(bytes(serialized))
    partial.replace(path)


class TensorRTBackbone:
    """`pixel_values` (N, 3, H, W) -> `last_hidden_state` through a TensorRT engine for one input shape."""

    def __init__(self, backbone: nn.Module, shape: tuple[int, ...], device: torch.device) -> None:
        """Load the cached engine for `backbone` and `shape`, building it first when there is none."""
        try:
            import tensorrt as trt
        except ImportError as error:
            raise ImportError(
                "`vision_runtime='tensorrt'` needs TensorRT: `uv sync --extra rtpolicy --extra rtpolicy_tensorrt`."
            ) from error
        with torch.cuda.device(device):
            path = engine_cache_dir() / f"backbone_{_engine_key(backbone, shape, trt.__version__)}.engine"
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            engine = runtime.deserialize_cuda_engine(path.read_bytes()) if path.exists() else None
            if engine is None:
                print(f"Building the TensorRT backbone engine for {shape} (once per GPU), cached at {path}")
                _build_engine(trt, backbone, shape, device, path)
                engine = runtime.deserialize_cuda_engine(path.read_bytes())
                if engine is None:
                    raise RuntimeError(f"TensorRT failed to deserialize the rebuilt engine at {path}.")
            self._engine = engine  # the context needs the engine alive
            self._context = engine.create_execution_context()
            # Buffers in the engine's own I/O dtypes: the input is fp16, the output fp32 (the last norm upcasts).
            dtypes = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32}
            self._input = torch.empty(
                shape, dtype=dtypes[engine.get_tensor_dtype("pixel_values")], device=device
            )
            self._output = torch.empty(
                tuple(engine.get_tensor_shape("last_hidden_state")),
                dtype=dtypes[engine.get_tensor_dtype("last_hidden_state")],
                device=device,
            )
            self._context.set_tensor_address("pixel_values", self._input.data_ptr())
            self._context.set_tensor_address("last_hidden_state", self._output.data_ptr())
            self._stream = torch.cuda.Stream(device)
        self._device = device

    def __call__(self, pixel_values: Tensor) -> Tensor:
        """Run the engine on its own stream, ordered after and before the caller's stream."""
        current = torch.cuda.current_stream(self._device)
        self._input.copy_(pixel_values)
        self._stream.wait_stream(current)
        if not self._context.execute_async_v3(self._stream.cuda_stream):
            raise RuntimeError("TensorRT backbone engine failed to run.")
        current.wait_stream(self._stream)
        return self._output.clone()
