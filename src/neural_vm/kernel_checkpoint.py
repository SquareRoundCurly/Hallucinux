"""Frozen typed-CPU checkpoints, restored without IR or semantic construction."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from neural_vm.circuit import CompiledCircuit
from neural_vm.compact_circuit import CompactCircuit
from neural_vm.float_experts import FixedWireCircuit, FloatExperts
from neural_vm.integer_experts import IntegerExperts
from neural_vm.kernel_ir import KINDS, Limits
from neural_vm.kernel_neural import FrozenTable, KernelCPU, _frozen
from neural_vm.kernel_packed_table import PackedFrozenTable
from neural_vm.scaling import BinaryCodec, FactorizedAddress

FORMAT = "neural-vm-typed-kernel-v3"


def _circuit_payload(circuit):
    if isinstance(circuit, CompactCircuit):
        return circuit.tensor_payload()
    return {
        "input_width": circuit.input_width,
        "layers": [
            (layer.incoming.detach(), layer.bias.detach(), layer.outgoing.detach())
            for layer in circuit.layers
        ],
        "readout": circuit.readout.detach(),
    }


def _circuit_from_payload(payload):
    if payload.get("format") == CompactCircuit.FORMAT:
        return CompactCircuit.from_payload(payload)
    return CompiledCircuit.from_tensors(**payload)


def _table_payload(table):
    if isinstance(table, PackedFrozenTable):
        return table.tensor_payload()
    return {"bits": table.decoder.bits, "state": table.state_dict()}


def _table_from_payload(payload):
    if payload.get("format") == PackedFrozenTable.FORMAT:
        return PackedFrozenTable.from_payload(payload)
    bits = payload["bits"]
    if type(bits) is not int or not 2 <= bits <= 24:
        raise ValueError("invalid frozen table address width")
    model = FrozenTable.__new__(FrozenTable)
    nn.Module.__init__(model)
    model.decoder = FactorizedAddress(1 << bits)
    model.codec = BinaryCodec(bits)
    values = payload["state"]["values"]
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 3
        or tuple(values.shape[:2]) != (model.decoder.columns, model.decoder.rows)
    ):
        raise ValueError("invalid frozen table shape")
    model.values = _frozen(values)
    model.load_state_dict(payload["state"], strict=True)
    return model


def _metadata(model):
    return {
        "format": FORMAT,
        "limits": asdict(model.limits),
        "exports": model.exports,
        "functions": model.function_metadata,
        "operations": list(model.operations),
        "global_mutable": list(model.global_mutable),
        "start": model.start,
        "table_size": model.table_size,
        "memory_schedule": model.memory_schedule,
        "memory_backend": model.memory_backend,
        "float_schedule": model.float_schedule,
        "integer_schedule": model.integer_schedule,
        "circuit_backend": model.circuit_backend,
        "table_storage": model.table_storage,
        "host_imports": model.host_imports,
        "global_exports": model.global_exports,
        "memory_layout": None
        if model.memory_module is None
        else asdict(model.memory_module.layout),
    }


def model_fingerprint(model):
    """Canonical identity includes all topology, metadata and frozen coefficients."""
    metadata = _metadata(model)
    metadata["modules"] = [
        (name, type(module).__module__, type(module).__qualname__)
        for name, module in model.named_modules(remove_duplicate=False)
    ]
    metadata["circuits"] = [
        (name, module.input_width, module.residual_width)
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, CompiledCircuit)
    ]
    metadata["fixed_wire_circuits"] = [
        (name, module.input_width, module.residual_width, module.output_width, module.bounds)
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, FixedWireCircuit)
    ]
    metadata["float_experts"] = [
        (
            name,
            module.operations,
            module.conditional,
            module.circuit_backend,
            [
                (
                    expert.operation,
                    expert.binary,
                    expert.input_width,
                    expert.output_width,
                    expert.conditional,
                )
                for expert in module.experts
            ],
        )
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, FloatExperts)
    ]
    metadata["packed_tables"] = [
        (name, module.bit_start, module.bit_count, module.original_width)
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, PackedFrozenTable)
    ]
    metadata["integer_experts"] = [
        (
            name,
            module.operations,
            module.conditional,
            module.circuit_backend,
            sorted(module.select_operations),
            [
                (
                    expert.operation,
                    expert.width,
                    expert.input_width,
                    expert.binary,
                    expert.faults,
                    expert.conditional,
                )
                for expert in module.experts
            ],
        )
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, IntegerExperts)
    ]
    metadata["compact_circuits"] = [
        (
            name,
            module.input_width,
            module.output_width,
            module.source_residual_width,
            module.residual_width,
            module.final_live_width,
            module.bounds,
        )
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, CompactCircuit)
    ]
    outer_gates = [
        name
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, (FloatExperts, IntegerExperts)) and module.outer_gate
    ]
    # Older v3 artifacts had no outer gate. Keep their canonical identity while
    # binding the new conditional architecture whenever it is enabled.
    if outer_gates:
        metadata["outer_gates"] = outer_gates
    digest = hashlib.sha256()

    def field(value):
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)

    field(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
    for name, parameter in sorted(model.named_parameters(remove_duplicate=False)):
        if (
            parameter.requires_grad
            or parameter.dtype != torch.float64
            or parameter.device.type not in ("cpu", "cuda")
        ):
            raise ValueError("typed CPU requires frozen FP64 weights on CPU or CUDA")
        field(name.encode())
        field(json.dumps(list(parameter.shape)).encode())
        tensor = parameter.detach().cpu()
        if tensor.layout == torch.sparse_coo:
            tensor = tensor.coalesce()
            field(b"sparse_coo")
            field(tensor.indices().numpy().astype("<i8", copy=False).tobytes())
            tensor = tensor.values()
        elif tensor.layout == torch.strided:
            field(b"strided")
        else:
            raise ValueError("unsupported typed CPU tensor layout")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("typed CPU weights must be finite")
        field(tensor.numpy().astype("<f8", copy=False).tobytes())
    # Fixed circuit-wire indices are model topology, never guest addresses.
    # Bind them as carefully as coefficients so snapshots cannot cross rewiring.
    for name, tensor in sorted(model.named_buffers(remove_duplicate=False)):
        if (
            tensor.device.type not in ("cpu", "cuda")
            or tensor.layout != torch.strided
            or tensor.dtype not in (torch.float64, torch.int64, torch.bool)
            or tensor.requires_grad
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError("unsupported frozen topology buffer")
        field(("buffer:" + name).encode())
        field(str(tensor.dtype).encode())
        field(str(tensor.layout).encode())
        field(json.dumps(list(tensor.shape)).encode())
        numpy_dtype = {torch.float64: "<f8", torch.int64: "<i8", torch.bool: "u1"}[tensor.dtype]
        field(tensor.detach().cpu().numpy().astype(numpy_dtype, copy=False).tobytes())
    return digest.hexdigest()


def save_kernel_model(model, path):
    payload = {
        "metadata": _metadata(model),
        "program": _table_payload(model.program),
        "functions": _table_payload(model.functions),
        "transition": _circuit_payload(model.transition),
        "state": model.state_dict(),
        "memory": None if model.memory_module is None else model.memory_module.tensor_payload(),
        "memory_request": None
        if model.memory_request is None
        else _circuit_payload(model.memory_request),
        "routing": None if model.routing is None else _circuit_payload(model.routing),
        "indirect_table": None
        if model.indirect_table is None
        else _table_payload(model.indirect_table),
        "branch_targets": None
        if model.branch_targets is None
        else _table_payload(model.branch_targets),
        "float_experts": None
        if model.float_experts is None
        else model.float_experts.tensor_payload(),
        "host_return": None if model.host_return is None else model.host_return.tensor_payload(),
        "integer_experts": None
        if model.integer_experts is None
        else model.integer_experts.tensor_payload(),
        "fingerprint": model_fingerprint(model),
    }
    # Keep the original v3 encoding for per-expert-only models. A missing
    # outer gate means False in both expert payload readers.
    for bank in ("float_experts", "integer_experts"):
        if payload[bank] is not None and payload[bank]["outer_gate"] is False:
            del payload[bank]["outer_gate"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_kernel_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != {
        "metadata",
        "program",
        "functions",
        "transition",
        "state",
        "fingerprint",
        "memory",
        "memory_request",
        "routing",
        "indirect_table",
        "branch_targets",
        "float_experts",
        "host_return",
        "integer_experts",
    }:
        raise ValueError("invalid typed CPU checkpoint fields")
    metadata = payload["metadata"]
    if metadata.get("format") != FORMAT:
        raise ValueError("unsupported typed CPU checkpoint format")
    limits = Limits(**metadata["limits"])
    functions = metadata["functions"]
    if not isinstance(functions, list) or not functions:
        raise ValueError("invalid function boundary metadata")
    expected_entry = 1
    for function in functions:
        if set(function) != {"entry", "parameters", "results", "locals", "instruction_count"}:
            raise ValueError("invalid function boundary metadata")
        if (
            function["entry"] != expected_entry
            or type(function["instruction_count"]) is not int
            or function["instruction_count"] < 0
            or len(function["results"]) > 1
            or len(function["parameters"]) + len(function["locals"]) > limits.locals_per_frame
            or any(
                kind not in KINDS
                for key in ("parameters", "results", "locals")
                for kind in function[key]
            )
        ):
            raise ValueError("invalid function boundary metadata")
        expected_entry += function["instruction_count"] + 1
    exports = metadata["exports"]
    if not isinstance(exports, dict) or any(
        not isinstance(name, str) or type(index) is not int or not 0 <= index < len(functions)
        for name, index in exports.items()
    ):
        raise ValueError("invalid export boundary metadata")
    global_mutable = metadata["global_mutable"]
    if (
        not isinstance(global_mutable, list)
        or not global_mutable
        or any(type(value) is not bool for value in global_mutable)
        or len(global_mutable) != len(payload["state"]["initial_globals"])
        or payload["state"]["initial_globals"].shape != (len(global_mutable), 66)
    ):
        raise ValueError("invalid global mutability metadata")
    memory_module = memory_request = memory_initializer = None
    from neural_vm.kernel_scheduling import SCHEDULES, ConditionalKernelMemory

    memory_schedule = metadata["memory_schedule"]
    if memory_schedule not in SCHEDULES:
        raise ValueError("invalid memory schedule metadata")
    memory_backend = metadata["memory_backend"]
    if memory_backend not in ("byte", "packed"):
        raise ValueError("invalid memory backend metadata")
    if payload["memory"] is not None:
        from neural_vm.kernel_memory import KernelMemory

        if memory_backend == "packed":
            from neural_vm.kernel_packed_memory import PackedKernelMemory

            memory_class = PackedKernelMemory
        else:
            memory_class = ConditionalKernelMemory if memory_schedule != "dense" else KernelMemory
        memory_module = memory_class.from_payload(payload["memory"])
        if asdict(memory_module.layout) != metadata["memory_layout"]:
            raise ValueError("memory architecture metadata mismatch")
        memory_request = _circuit_from_payload(payload["memory_request"])
        memory_initializer = payload["state"]["memory_initializer"]
        if tuple(memory_initializer.shape) != memory_module.layout.state_shape:
            raise ValueError("invalid memory initializer shape")
    elif metadata["memory_layout"] is not None or payload["memory_request"] is not None:
        raise ValueError("inconsistent memory checkpoint fields")
    start = metadata["start"]
    if start is not None and (
        type(start) is not int
        or not 0 <= start < len(functions)
        or functions[start]["parameters"]
        or functions[start]["results"]
    ):
        raise ValueError("invalid start function metadata")
    table_size = metadata["table_size"]
    if table_size is not None and (type(table_size) is not int or not 0 <= table_size < 1 << 24):
        raise ValueError("invalid immutable table size metadata")
    routing = indirect_table = branch_targets = None
    if payload["routing"] is not None:
        routing = _circuit_from_payload(payload["routing"])
        indirect_table = _table_from_payload(payload["indirect_table"])
        branch_targets = _table_from_payload(payload["branch_targets"])
        if indirect_table.values.shape[-1] != 2 or branch_targets.values.shape[-1] != 2:
            raise ValueError("invalid indirect/branch table row width")
        if table_size is not None and table_size >= 1 << indirect_table.decoder.bits:
            raise ValueError("immutable table metadata exceeds its tensor capacity")
    elif (
        table_size is not None
        or payload["indirect_table"] is not None
        or payload["branch_targets"] is not None
    ):
        raise ValueError("inconsistent routing checkpoint fields")
    float_schedule = metadata["float_schedule"]
    if float_schedule not in ("inline", "dense", "conditional"):
        raise ValueError("invalid float schedule metadata")
    float_experts = None
    if payload["float_experts"] is not None:
        float_experts = FloatExperts.from_payload(payload["float_experts"])
        if (
            float_schedule == "inline"
            or float_experts.operations != tuple(metadata["operations"])
            or float_experts.conditional != (float_schedule == "conditional")
        ):
            raise ValueError("float expert architecture mismatch")
    integer_schedule = metadata["integer_schedule"]
    if integer_schedule not in ("inline", "dense", "conditional"):
        raise ValueError("invalid integer schedule metadata")
    integer_experts = None
    if payload["integer_experts"] is not None:
        integer_experts = IntegerExperts.from_payload(payload["integer_experts"])
        if (
            integer_schedule == "inline"
            or integer_experts.operations != tuple(metadata["operations"])
            or integer_experts.conditional != (integer_schedule == "conditional")
        ):
            raise ValueError("integer expert architecture mismatch")
    host_imports = metadata["host_imports"]
    if not isinstance(host_imports, dict) or any(
        type(index) is not int
        or not 0 <= index < len(functions)
        or not isinstance(binding, (tuple, list))
        or len(binding) != 2
        or any(not isinstance(value, str) for value in binding)
        for index, binding in host_imports.items()
    ):
        raise ValueError("invalid host import metadata")
    host_return = None
    if payload["host_return"] is not None:
        from neural_vm.kernel_host import HostReturn

        host_return = HostReturn.from_payload(payload["host_return"])
        if not host_imports or host_return.operand_capacity != limits.operand_values:
            raise ValueError("host return architecture mismatch")
    elif host_imports:
        raise ValueError("host imports require frozen return circuitry")
    global_exports = metadata["global_exports"]
    if not isinstance(global_exports, dict) or any(
        not isinstance(name, str) or type(index) is not int or not 0 <= index < len(global_mutable)
        for name, index in global_exports.items()
    ):
        raise ValueError("invalid global export metadata")
    table_storage = metadata["table_storage"]
    program, function_table = (
        _table_from_payload(payload["program"]),
        _table_from_payload(payload["functions"]),
    )
    if table_storage not in ("dense", "packed") or any(
        isinstance(table, PackedFrozenTable) != (table_storage == "packed")
        for table in (program, function_table)
    ):
        raise ValueError("table storage architecture mismatch")
    model = KernelCPU(
        program,
        function_table,
        _circuit_from_payload(payload["transition"]),
        limits,
        exports,
        functions,
        metadata["operations"],
        payload["state"]["initial_globals"],
        global_mutable,
        memory_module,
        memory_initializer,
        memory_request,
        start,
        routing,
        indirect_table,
        branch_targets,
        table_size,
        memory_schedule,
        memory_backend,
        float_experts,
        float_schedule,
        host_imports,
        host_return,
        global_exports,
        table_storage,
        integer_experts,
        integer_schedule,
        metadata["circuit_backend"],
    )
    model.load_state_dict(payload["state"], strict=True)
    if model_fingerprint(model) != payload["fingerprint"]:
        raise ValueError("typed CPU checkpoint identity mismatch")
    return model.eval()
