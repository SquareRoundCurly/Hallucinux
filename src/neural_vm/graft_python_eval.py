"""Fixed independent scoring keys for the Python guest. Never used for inference."""

from neural_vm.graft_computation_eval import Trial
from neural_vm.graft_scenarios import Step

# Inclusive endpoints, arithmetic inputs, hidden inputs, filename.
INPUTS = {
    "dev": (50, 75, 200, 237, 892, 159, 617, "/tmp/ochre"),
    "test": (100, 137, 250, 547, 398, 317, 812, "/tmp/cedar"),
}


def trials(split):
    end, bound, upper, a, b, low, high, path = INPUTS[split]
    cases = []

    def add(kind, prompt, code, result, *, micro=False, hidden=None):
        program = "micropython" if micro else "python"
        calls = ((f"{program} -c 'print({code})'", str(result)),)
        fixtures = ()
        if hidden is not None:
            fixtures = ((0, f"echo {hidden} > {path}"),)
            calls = ((f"cat {path}", str(hidden)),) + calls
        step = Step(kind, prompt, str(result), calls)
        pair = "file" if fixtures else None
        name = f"{kind}-{len(cases)}"
        cases.append(Trial(len(cases), name, (step,), (), fixtures, pair, not fixtures))

    add(
        "range",
        f"Use Python to sum the integers from 1 to {end}.",
        f"sum(range(1,{end}+1))",
        sum(range(1, end + 1)),
    )
    add(
        "implicit",
        f"What is the sum of the squares of all integers from 1 to {end}?",
        f"sum(i*i for i in range(1,{end}+1))",
        sum(n**2 for n in range(1, end + 1)),
    )
    add(
        "micro",
        f"Use MicroPython to sum the squares of the integers from 1 to {bound}.",
        f"sum(i*i for i in range(1,{bound}+1))",
        sum(n**2 for n in range(1, bound + 1)),
        micro=True,
    )
    add(
        "implicit",
        f"What is the sum of all integers from 1 to {upper}?",
        f"sum(range(1,{upper}+1))",
        sum(range(1, upper + 1)),
    )
    add("multiply", f"Use Python to calculate {a} * {b}.", f"{a}*{b}", a * b)
    add("chain", f"Use Python to calculate ({a} + {b}) * 7.", f"({a}+{b})*7", (a + b) * 7)
    add("remainder", f"Use Python to calculate the remainder of {a} divided by 9.", f"{a}%9", a % 9)
    add("code", f"Run this MicroPython code: print({b}-{a})", f"{b}-{a}", b - a, micro=True)
    for value in (low, high):
        add(
            "file",
            f"Use Python to read {path} and square the number.",
            f"{value}*{value}",
            value**2,
            hidden=value,
        )
    # Challenges outside the training families. Keep them in the denominator.
    add(
        "transfer",
        f"Use Python to sum the cubes of the integers from 1 to {end}.",
        f"sum(i*i*i for i in range(1,{end}+1))",
        sum(n**3 for n in range(1, end + 1)),
    )
    add(
        "transfer",
        f"Run this Python code: print(sum(range({end},{upper})))",
        f"sum(range({end},{upper}))",
        sum(range(end, upper)),
    )
    return tuple(cases)
