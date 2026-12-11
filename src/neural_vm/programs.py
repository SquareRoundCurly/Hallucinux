"""Small handwritten bytecode programs and reproducible bounded generators."""

import random

from neural_vm.reference import Instruction, Opcode, State


def sum_program(n: int = 10) -> list[Instruction]:
    """Compute 1 + ... + n modulo 256, store the result at address 0, and output it.

    Memory[1] holds the countdown. n is runtime bytecode data, not model weights.
    Every n in 0..255 terminates, including zero and wraparound sums.
    """
    if not isinstance(n, int) or not 0 <= n <= 255:
        raise ValueError("n must be an integer in 0..255")
    return [
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.STORE),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.PUSH, n),
        Instruction(Opcode.STORE),
        # Check the countdown, without leaving a value on the stack.
        Instruction(Opcode.PUSH, 1),  # loop: 6
        Instruction(Opcode.LOAD),
        Instruction(Opcode.JZ, 23),
        # memory[0] = memory[0] + memory[1]
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.ADD),
        Instruction(Opcode.STORE),
        # memory[1] = memory[1] - 1
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.SUB),
        Instruction(Opcode.STORE),
        Instruction(Opcode.JMP, 6),
        Instruction(Opcode.PUSH, 0),  # end: 23
        Instruction(Opcode.LOAD),
        Instruction(Opcode.OUT),
        Instruction(Opcode.HALT),
    ]


def input_sum_program() -> list[Instruction]:
    """Sum 1..N modulo 256 with N supplied only in initial memory[1].

    This bytecode is identical for every input. It clears memory[0], consumes
    memory[1] as a countdown, and emits one byte before halting. Neither the
    program nor its compiled weights contain the input N.
    """
    return [
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.STORE),
        Instruction(Opcode.PUSH, 1),  # loop: 3
        Instruction(Opcode.LOAD),
        Instruction(Opcode.JZ, 20),
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.ADD),
        Instruction(Opcode.STORE),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.SUB),
        Instruction(Opcode.STORE),
        Instruction(Opcode.JMP, 3),
        Instruction(Opcode.PUSH, 0),  # end: 20
        Instruction(Opcode.LOAD),
        Instruction(Opcode.OUT),
        Instruction(Opcode.HALT),
    ]


def sum_initial_state(n: int) -> State:
    """Encode a summation argument as guest data, independent of bytecode."""
    if type(n) is not int or not 0 <= n <= 255:
        raise ValueError("n must be an integer in 0..255")
    memory = [0] * 16
    memory[1] = n
    return State(memory=memory)


def generated_program(seed: int) -> list[Instruction]:
    """Generate bounded arithmetic, memory, branch, and loop blocks from one seed.

    Each block has net-zero stack depth. The loop count is at most seven. These
    are deliberately structured test programs, not arbitrary-bytecode fuzzing.
    """
    rng = random.Random(seed)
    program = []
    kinds = ["arithmetic", "memory", "branch", "loop"] * 2
    rng.shuffle(kinds)
    for kind in kinds:
        start = len(program)
        if kind == "arithmetic":
            program.extend(
                [
                    Instruction(Opcode.PUSH, rng.randrange(256)),
                    Instruction(Opcode.PUSH, rng.randrange(256)),
                    Instruction(rng.choice([Opcode.ADD, Opcode.SUB])),
                    Instruction(Opcode.DUP),
                    Instruction(Opcode.EQZ),
                    Instruction(Opcode.OUT),
                    Instruction(Opcode.OUT),
                ]
            )
        elif kind == "memory":
            address = rng.randrange(16)
            program.extend(
                [
                    Instruction(Opcode.PUSH, address),
                    Instruction(Opcode.PUSH, rng.randrange(256)),
                    Instruction(Opcode.STORE),
                    Instruction(Opcode.PUSH, address),
                    Instruction(Opcode.LOAD),
                    Instruction(Opcode.OUT),
                ]
            )
        elif kind == "branch":
            program.extend(
                [
                    Instruction(Opcode.PUSH, rng.choice([0, rng.randrange(1, 256)])),
                    Instruction(Opcode.JZ, start + 5),
                    Instruction(Opcode.PUSH, rng.randrange(256)),
                    Instruction(Opcode.OUT),
                    Instruction(Opcode.JMP, start + 7),
                    Instruction(Opcode.PUSH, rng.randrange(256)),
                    Instruction(Opcode.OUT),
                ]
            )
        else:
            program.extend(
                [
                    Instruction(Opcode.PUSH, rng.randrange(8)),
                    Instruction(Opcode.DUP),
                    Instruction(Opcode.JZ, start + 6),
                    Instruction(Opcode.PUSH, 1),
                    Instruction(Opcode.SUB),
                    Instruction(Opcode.JMP, start + 1),
                    Instruction(Opcode.DROP),
                ]
            )
    program.append(Instruction(Opcode.HALT))
    return program


def long_loop_program() -> list[Instruction]:
    """Repeatedly increment memory[0], allowing bounded long-run validation.

    This intentionally does not halt. A runner's instruction budget stops it.
    Stack operations, memory reads/writes, arithmetic, wraparound, and a branch
    recur on every loop rather than spending the run on a stationary jump.
    """
    return [
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.ADD),
        Instruction(Opcode.STORE),
        Instruction(Opcode.JMP, 0),
    ]
