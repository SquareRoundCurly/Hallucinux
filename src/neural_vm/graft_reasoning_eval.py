"""Goal 012 held-out scoring keys. No training or inference dependencies."""

from dataclasses import dataclass

from neural_vm.graft_scenarios import Scenario, Step

RESERVED = ("/tmp/mosaic", "/tmp/harbor", "/tmp/comet", "/tmp/lantern")


@dataclass(frozen=True)
class Trial(Scenario):
    # Commands executed by the evaluator before the indexed turn, invisible to
    # the decoder. Only model-generated calls enter the assistant transcript.
    fixtures: tuple[tuple[int, str], ...]


def _edit(kind, prompt, path, before, after):
    return Step(
        kind,
        prompt,
        "Saved.",
        ((f"cat {path}", before), (f"echo {after} > {path}", ""), (f"cat {path}", after)),
    )


def _join(test):
    if test:
        path, first, last = "/tmp/lantern", "figs jam", "mint salt dates"
        prompts = (
            f"Show me the contents of {path}.",
            f"How many items are there in {path}?",
            f"Put the items in {path} on one line.",
            "Remove the line break again, please.",
        )
    else:
        path, first, last = "/tmp/mosaic", "tea oats jam", "pear"
        prompts = (
            f"Read {path}.",
            f"How many items are in {path}?",
            f"Remove the line break in {path}.",
            "Please put it all on one line.",
        )
    before, after = first + "\n" + last, first + " " + last
    read = f"cat {path}"
    turns = (
        Step("contents", prompts[0], before, ((read, before),)),
        Step("count", prompts[1], str(len(before.split())), ((read, before),)),
        _edit("join", prompts[2], path, before, after),
        Step("no_op", prompts[3], "Already on one line.", ((read, after),)),
    )
    fixtures = ((0, f"echo {first} > {path}"), (0, f"echo {last} >> {path}"))
    return Trial(0, "join_lines", turns, ((read, after),), fixtures)


def _replace(test):
    if test:
        path, before = "/tmp/harborlist", "wool pins silk felt thread"
        old, new, position = "silk", "linen", "third"
        country, city = "France", "Paris"
        prompts = (
            f"Which item is {position} in {path}?",
            f"Replace {old} with {new} in {path}, please.",
            f"And what is the {position} item now?",
        )
    else:
        path, before = "/tmp/harbor", "chalk pen tape glue"
        old, new, position = "pen", "ink", "second"
        country, city = "Hungary", "Budapest"
        prompts = (
            f"What is the {position} item in {path}?",
            f"Replace {old} with {new} in {path}.",
            f"What is the {position} item now?",
        )
    after = before.replace(old, new)
    read = f"cat {path}"
    turns = (
        Step("position", prompts[0], old, ((read, before),)),
        Step(
            "detour", f"What is the capital of {country}?", f"The capital of {country} is {city}."
        ),
        _edit("replace", prompts[1], path, before, after),
        Step("followup", prompts[2], new, ((read, after),)),
    )
    return Trial(
        1, "replace_after_chat", turns, ((read, after),), ((0, f"echo {before} > {path}"),)
    )


def _correction(test, changed):
    """Matched histories until a hidden append changes only the second tool reply."""
    if test:
        path, first, last, extra = "/tmp/cometlist", "bread ham nuts jam", "olives", "cake"
        question = f"What is the second item from the end of {path}?"
        challenge = "Are you sure? Please take another look."
    else:
        path, first, last, extra = "/tmp/comet", "milk rice corn", "honey", "beans"
        question = f"What is the second to last item in {path}?"
        challenge = "That seems wrong. Please check again."
    fixtures = [(0, f"echo {first} > {path}"), (0, f"echo {last} >> {path}")]
    before = after = first + "\n" + last
    if changed:
        fixtures.append((1, f"echo {extra} >> {path}"))
        after += "\n" + extra
    read = f"cat {path}"
    turns = (
        Step("from_end", question, before.split()[-2], ((read, before),)),
        Step("correction", challenge, after.split()[-2], ((read, after),)),
    )
    name = "correction_changed" if changed else "correction_unchanged"
    return Trial(2 + int(changed), name, turns, ((read, after),), tuple(fixtures))


def trials(split):
    if split not in ("dev", "test"):
        raise ValueError("unknown reasoning split")
    test = split == "test"
    return _join(test), _replace(test), _correction(test, False), _correction(test, True)


def answer_matches(step, answer):
    """Conservative paraphrases. Never match a scalar merely contained in a list."""
    if step.kind == "contents":
        return answer == step.answer
    text = answer.strip().casefold().rstrip(".!")
    expected = step.answer.casefold().rstrip(".!")
    if step.kind == "detour":
        country, city = expected.removeprefix("the capital of ").split(" is ")
        return text.replace("’", "'") in {
            expected,
            city,
            f"{city} is the capital of {country}",
            f"{city}, {country}",
            f"{country}'s capital is {city}",
        }
    if step.kind == "count":
        numbers = {expected, {"4": "four", "5": "five"}.get(expected, expected)}
        return any(text in {n, f"{n} items", f"there are {n} items"} for n in numbers)
    if step.kind in {"replace", "join"}:
        return text in {expected, "done", "updated", "verified", "saved and verified"}
    if step.kind == "no_op":
        return text in {
            expected,
            "it's " + expected,
            "it is " + expected,
            "the list is " + expected,
        }
    if step.kind in {"position", "followup"}:
        positions = [p for p in ("second", "third") if p in step.prompt.casefold()]
    else:
        positions = ["second to last", "second-to-last", "second from the end"]
    return text in {expected, f"it's {expected}", f"it is {expected}"} or any(
        text == f"the {p} item is {expected}" for p in positions
    )
