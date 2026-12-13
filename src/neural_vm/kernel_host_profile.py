"""Read-only dynamic statistics from the independently verified reference prefix."""

from collections import Counter, defaultdict

from neural_vm.kernel_host_replay import replay_reference_bytes


class ReferenceHotProfile:
    """Observe reference instructions; never supply a VM transition or neural state."""

    def __init__(self):
        self.module = None
        self.pending_host_call = 0
        self.transitions = 0
        self.functions = Counter()
        self.inclusive_functions = Counter()
        self.function_operations = defaultdict(Counter)
        self.sites = Counter()
        self.calls = Counter()
        self.phase_operations = defaultdict(Counter)
        self.phase_functions = defaultdict(Counter)
        self.bulk = []

    def __call__(self, module, state, operation):
        self.module = module
        self.transitions += 1
        frame = state.frames[-1]
        index, pc = frame.function_index, frame.pc
        phase = -1 if state.frames[0].function_index == module.start else self.pending_host_call
        self.functions[index] += 1
        for active in set(item.function_index for item in state.frames):
            self.inclusive_functions[active] += 1
        self.function_operations[index][operation] += 1
        self.sites[index, pc] += 1
        self.phase_operations[phase][operation] += 1
        self.phase_functions[phase][index] += 1
        if operation in ("call", "call_indirect"):
            instruction = module.functions[index].instructions[pc]
            if operation == "call":
                target = instruction.immediate
            else:
                position = state.operands[-1].bits
                target = (
                    module.table_elements[position]
                    if module.table_elements is not None and position < len(module.table_elements)
                    else None
                )
            self.calls[index, pc, target, operation] += 1
        if operation in ("memory.copy", "memory.fill"):
            destination, source, length = (value.bits for value in state.operands[-3:])
            self.bulk.append(
                {
                    "transition": self.transitions,
                    "before_host_call": phase,
                    "function_index": index,
                    "pc": pc,
                    "operation": operation,
                    "destination": destination,
                    "source_or_fill_value": source,
                    "length": length,
                    "overlap": operation == "memory.copy"
                    and length > 0
                    and max(destination, source) < min(destination + length, source + length),
                }
            )
        if operation == "host.call":
            self.pending_host_call += 1

    def function_name(self, index):
        if index is None:
            return None
        function = self.module.functions[index]
        if function.host_import is not None:
            return ".".join(function.host_import)
        return function.name or f"function_{index}"

    @staticmethod
    def bulk_summary(events):
        return {
            operation: {
                "calls": len(selected := [e for e in events if e["operation"] == operation]),
                "total_requested_bytes": sum(e["length"] for e in selected),
                "zero_length_calls": sum(e["length"] == 0 for e in selected),
                "overlapping_calls": sum(e["overlap"] for e in selected),
                "lengths": dict(sorted(Counter(e["length"] for e in selected).items())),
            }
            for operation in ("memory.copy", "memory.fill")
        }

    def report(self, top=40):
        return {
            "schema": "neural-vm.reference-hot-profile.v1",
            "scope": "read-only independent-reference observations; not neural performance timings",
            "transitions": self.transitions,
            "executed_functions": len(self.functions),
            "bulk": self.bulk_summary(self.bulk),
            "hot_functions": [
                {
                    "function_index": index,
                    "name": self.function_name(index),
                    "exclusive_transitions": count,
                    "inclusive_transitions": self.inclusive_functions[index],
                    "opcodes": dict(self.function_operations[index].most_common()),
                    "bulk": self.bulk_summary(
                        [e for e in self.bulk if e["function_index"] == index]
                    ),
                }
                for index, count in self.functions.most_common(top)
            ],
            "hot_instruction_sites": [
                {
                    "function_index": index,
                    "name": self.function_name(index),
                    "pc": pc,
                    "operation": self.module.functions[index].instructions[pc].op
                    if pc < len(self.module.functions[index].instructions)
                    else "return",
                    "executions": count,
                }
                for (index, pc), count in self.sites.most_common(top)
            ],
            "hot_call_sites": [
                {
                    "function_index": index,
                    "name": self.function_name(index),
                    "pc": pc,
                    "target_index": target,
                    "target_name": self.function_name(target),
                    "operation": operation,
                    "executions": count,
                }
                for (index, pc, target, operation), count in self.calls.most_common(top)
            ],
            "phases": [
                {
                    "before_host_call": phase,
                    "guest_transitions": sum(operations.values()),
                    "opcodes": dict(operations.most_common()),
                    "hot_functions": [
                        {
                            "function_index": index,
                            "name": self.function_name(index),
                            "exclusive_transitions": count,
                        }
                        for index, count in self.phase_functions[phase].most_common(top)
                    ],
                    "bulk": self.bulk_summary(
                        [e for e in self.bulk if e["before_host_call"] == phase]
                    ),
                }
                for phase, operations in sorted(self.phase_operations.items())
            ],
            "bulk_events": self.bulk,
        }


def profile_reference(binary, recording, **options):
    observer = ReferenceHotProfile()
    replay = replay_reference_bytes(binary, recording, transition_observer=observer, **options)
    profile = observer.report()
    profile["kernel_sha256"] = replay["kernel_sha256"]
    profile["verified_replay"] = replay
    return profile
