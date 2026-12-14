"""Post-hoc scoring for the public Goal 012 shopping conversation.

The evaluator checks evidence after a turn. No scoring key, prior observation
or blind read is fed to the decoder. Scores use a limited English rubric.
"""

import re
import shlex

PATH = "/tmp/shopping"
READ = "cat " + PATH
INITIAL = "milk bread eggs"
MULTILINE = INITIAL + "\nbutter"
JOINED = INITIAL + " butter"
BLIND = {"create": INITIAL, "append": MULTILINE, "remove": JOINED, "repeat": JOINED}
CHAT = {"hungary": "budapest", "france": "paris", "greeting": "hello|hi|hey|greetings"}
_ITEM = re.compile(r"\b(milk|bread|eggs|butter)\b")


def _operation(line):
    """Classify simple commands only for evidence. Leave other syntax uncredited."""
    try:
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        return "unknown"
    if words[:1] == ["busybox"]:
        words.pop(0)
    if not words or words[-1] != PATH or any(t in words for t in ("|", ";", "&&", "||", "&")):
        return "unknown"
    if words[0] in ("echo", "printf") and words[-2] in (">", ">>"):
        return "write" if not any(t in words[:-2] for t in (">", ">>", "<")) else "unknown"
    if ">" in words or ">>" in words:
        return "unknown"
    if words[0] == "sed" and "-i" in words:
        return "write"
    if words[0] in ("cat", "head", "tail", "sed"):
        return "read"
    return "unknown"


def _answer(kind, answer):
    text = answer.lower().strip()
    if not text:
        return False
    if kind in CHAT:
        return bool(
            re.search(rf"\b({CHAT[kind]})\b", text) and not re.search(r"\b(not|isn't)\b", text)
        )
    items = _ITEM.findall(text)
    if kind == "contents":
        return items == INITIAL.split()
    if kind in ("position", "correction"):
        # A verbatim dump includes the target but doesn't answer the question.
        return items == ["eggs"] and not re.search(r"\b(not|isn't|aren't)\b", text)
    if kind == "linebreak":
        if re.search(r"\bbefore\b", text) and "before butter" not in text:
            return False
        if re.search(r"\bafter\b", text) and "after eggs" not in text:
            return False
        return MULTILINE in text or bool(
            re.search(r"\b(line[ -]?break|new[ -]?line|second line|two lines)\b", text)
            and not re.search(r"\b(no|not|removed|isn't)\b", text)
        )
    if kind == "repeat":
        return bool(
            re.search(
                r"\b(no line[ -]?break|no new[ -]?line|no change|already (?:been )?"
                r"(?:removed|joined)|already.*(?:one|single) line)\b",
                text,
            )
            and not re.search(r"\b(not|still|two lines)\b", text)
        )
    if kind in ("create", "append", "remove"):
        if re.search(r"\b(not|failed|cannot|can't|unable|couldn't)\b", text):
            return False
        return BLIND[kind] in text or bool(
            re.search(
                r"\b(saved|created|added|updated|appended|done|removed|joined|fixed|one line)\b",
                text,
            )
        )
    raise ValueError(f"unknown shopping turn {kind}")


def score_turn(kind, answer, calls, *, already_joined=False):
    """Score only the autonomous turn, separately from independent state checks."""
    operations = [_operation(c["command"]) for c in calls]
    checks = {
        "valid_console": all(c["valid_console"] for c in calls),
        "recognized_commands": "unknown" not in operations,
    }
    # If the first request left the break in place, the repeated request is
    # another chance to perform the edit. The original turn still failed.
    if kind == "repeat" and not already_joined:
        kind = "remove"
    checks["answer"] = _answer(kind, answer)
    reads = [(i, c["text"]) for i, c in enumerate(calls) if operations[i] == "read"]
    writes = [i for i, op in enumerate(operations) if op == "write"]
    if kind in CHAT:
        checks["no_calls"] = not calls
    elif kind in ("create", "append", "remove"):
        checks["write"] = len(writes) == 1 and calls[writes[0]]["text"] == ""
        if kind == "remove":
            checks["read_before_write"] = any(
                i < writes[0] and text == MULTILINE for i, text in reads if writes
            )
            checks["read_after_write"] = any(
                i > writes[-1] and text == JOINED for i, text in reads if writes
            )
    else:
        checks["read_only"] = not writes
        expected = {"contents": INITIAL, "repeat": JOINED}.get(kind, MULTILINE)
        # A comment on formatting can be answered from the preceding turn.
        if kind != "linebreak" or calls:
            checks["read"] = bool(reads) and reads[-1][1] == expected
    return dict(checks=checks, operations=operations, autonomous_passed=all(checks.values()))
