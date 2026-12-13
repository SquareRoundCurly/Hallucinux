"""Conservative call reachability for the pinned, immutable-table unkernel module.

This is an inventory, not a binary rewriter or a proof that a configuration boots.
It includes every type-compatible initialized-table target at an indirect call.
The host contract must forbid replacing table entries or calling unlisted roots.
Modules that mutate tables, import tables, or use reference calls fail closed.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from neural_vm.wasm_audit import decode_instructions, parse_audit_module


def analyze(binary):
    module = parse_audit_module(binary)
    imports = [row for row in module.imports if row["kind"] == "function"]
    functions = {row.index: row for row in module.functions}
    counts = Counter()
    for function in module.functions:
        counts.update(function.opcode_counts)
    forbidden = {
        name: count
        for name, count in counts.items()
        if name.startswith(("table.", "ref.", "call_ref", "return_call_ref"))
    }
    if forbidden or any(row["kind"] == "table" for row in module.imports):
        raise ValueError(f"analysis requires immutable, defined tables: {forbidden}")
    if any("function_indices" not in row for row in module.elements):
        raise ValueError("analysis requires function-index element segments")

    def signature(type_index):
        row = module.types[type_index]
        return tuple(row["parameters"]), tuple(row["results"])

    types = {index: signature(row["type_index"]) for index, row in enumerate(imports)}
    types.update({index: signature(row.type_index) for index, row in functions.items()})
    table_targets = defaultdict(set)
    for element in module.elements:
        if element["flags"] not in (0, 2):
            raise ValueError("analysis requires active element segments")
        table_targets[element["table_index"]].update(element["function_indices"])
    compatible = defaultdict(set)
    for table, targets in table_targets.items():
        for index in targets:
            compatible[table, types[index]].add(index)

    direct, indirect = {}, {}
    for index, function in functions.items():
        direct[index], indirect[index] = set(), set()
        for item in decode_instructions(function.code_bytes):
            if item.name in ("call", "return_call"):
                direct[index].add(item.immediates[0])
            elif item.name in ("call_indirect", "return_call_indirect"):
                type_index, table = item.immediates
                indirect[index].add((table, signature(type_index)))

    def closure(roots, *, include_indirect):
        reached, pending, expanded = set(), list(roots), set()
        while pending:
            index = pending.pop()
            if index in reached:
                continue
            reached.add(index)
            pending.extend(direct.get(index, ()))
            if include_indirect:
                for key in indirect.get(index, ()):
                    if key not in expanded:
                        expanded.add(key)
                        pending.extend(compatible[key])
        opcode_counts = Counter()
        for index in reached & functions.keys():
            opcode_counts.update(functions[index].opcode_counts)
        return {
            "root_indices": sorted(roots),
            "defined_functions": len(reached & functions.keys()),
            "imported_functions": len(reached - functions.keys()),
            "instruction_count": sum(opcode_counts.values()),
            "opcode_counts": dict(sorted(opcode_counts.items())),
            "imports": [
                {"index": index, **imports[index]} for index in sorted(reached - functions.keys())
            ],
            "function_indices": sorted(reached),
        }

    exports = {row["name"]: row["index"] for row in module.exports if row["kind"] == 0}
    startup = set() if module.start is None else {module.start}
    roots = {"module_start": startup}
    roots.update({f"export:{name}": {index} for name, index in exports.items()})
    roots["startup_and_all_exports"] = startup | set(exports.values())
    roots["startup_exports_and_all_table_targets"] = roots["startup_and_all_exports"] | set().union(
        *table_targets.values()
    )
    return {
        "sha256": hashlib.sha256(binary).hexdigest(),
        "module_bytes": len(binary),
        "defined_functions": len(functions),
        "instruction_count": sum(counts.values()),
        "table_targets": {str(table): len(indices) for table, indices in table_targets.items()},
        "contract": (
            "All branches are possible; each call_indirect includes every initialized table "
            "target with structurally equal parameter/result types. No host table writes, "
            "table calls outside the declared root set, imported tables, reference calls, "
            "or table mutation. This overapproximation is not dynamic execution evidence. "
            "The all-table-targets root set also preserves every publicly visible table entry."
        ),
        "closures": {
            name: closure(indices, include_indirect=True) for name, indices in roots.items()
        },
        "entry_direct_calls_only_not_sound": (
            closure({exports["_start"]}, include_indirect=False) if "_start" in exports else None
        ),
        "start_instructions": (
            [
                {"name": item.name, "immediates": item.immediates}
                for item in decode_instructions(functions[module.start].code_bytes)
            ]
            if module.start in functions
            else []
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.module.read_bytes())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "sha256": report["sha256"],
                "closures": {
                    name: {
                        key: row[key]
                        for key in ("defined_functions", "imported_functions", "instruction_count")
                    }
                    for name, row in report["closures"].items()
                },
                "start_instructions": report["start_instructions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
