"""Compare typed records from test and inspection tools without discarding changes in their results."""
import re

_RUST = re.compile(r"^test \S+ \.\.\. (?:ok|FAILED|ignored(?:, .*)?)$")
_PYTEST = re.compile(r"^\S+::\S+\s+(?:PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)(?:\s+\[\s*\d+%\])?$")
_UNIT = re.compile(r"^test\S* \([^)]+\) \.\.\. (?:ok|FAIL|ERROR|skipped .+|expected failure|unexpected success)$")
_GO = re.compile(r"^(\s*--- (?:PASS|FAIL|SKIP): \S+) \(\d+(?:\.\d+)?s\)$")
_ENTITY = re.compile(r"^sg: entity\|file\|[^|\n]+: .+$")
_LS = re.compile(r"^([bcdlps-][rwxStTs-]{9}[.+@]?)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)\s+"
                 r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+"
                 r"(?:\d{2}:\d{2}|\d{4})\s+(.+)$")
_DIFF_MTIME = re.compile(r"^((?:---|\+\+\+) [^\t]+)\t\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)? [+-]\d{4}$")


# Only normalize reporter metadata whose grammar identifies the field; values from the program stay intact.
_JEST_CASE = re.compile(r"^(\s*[✓✔✕✖×○]\s+.+?)(?: \(\d+(?:\.\d+)?\s*m?s\))?$")
_JEST_SUITE = re.compile(r"^((?:PASS|FAIL)\s+(?:\S+/)+\S+?)(?:\s+\(\d+(?:\.\d+)?\s*s\))?$")
_JEST_TIME = re.compile(r"^(\s*Time:\s*)\d+(?:\.\d+)?\s*s(?:,\s*estimated\s+\d+(?:\.\d+)?\s*s)?\s*$")
_GO_PACKAGE = re.compile(r"^((?:ok|FAIL)[ \t]+\S+)[ \t]+\d+(?:\.\d+)?s\s*$")
_TF_LOG = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3,9}: ([IWEF] [\w./+-]+\.(?:cc|cpp|h|c):\d+\]\s.*)$")
_ROOT_SINGLE = re.compile(r"(?:^|&&|;|\|)\s*ls\s+(?:-[a-zA-Z]+\s+)+/(?:\s*(?:&&|;|\||$)|\s+\d*[<>])")


def go_case_records(lines):
    """Keep each named case and its diagnostics together inside one complete Go package report."""
    cases = []
    for index, line in enumerate(lines):
        if line.startswith("--- ") and _GO.fullmatch(line):
            cases.append([line])
            continue
        if cases and line.startswith((" ", "\t")):
            cases[-1].append(line)
            continue
        if cases:
            footer = _GO_PACKAGE.fullmatch(lines[index + 1]) if index + 1 < len(lines) else None
            package_status = footer[1].split()[0] if footer else None
            if (line, package_status) in (("PASS", "ok"), ("FAIL", "FAIL")):
                # Preserve multiplicity, complete diagnostic text and its association with the named case.
                records = ["\n".join([_GO.fullmatch(case[0])[1], *case[1:]]) for case in cases]
                yield from sorted(records)
            else:
                for case in cases:
                    yield from case
            cases.clear()
        yield line
    for case in cases:
        yield from case


def canonical_output(text, command):
    tests = bool(re.search(r"\b(?:cargo\s+test|pytest|unittest|go\s+test)\b",command))
    jest = bool(re.search(r"\bjest\b",command))
    entities = "--inspect entity" in command
    listing = bool(re.search(r"\bls\s+-[A-Za-z]*l[A-Za-z]*(?:\s|$)",command))
    diff = bool(re.search(r"\bdiff(?:\s|$)",command))
    framework_logs = bool(re.search(r"\b(?:python[23]?|pytest|tensorflow|keras)\b",command))
    if not any((tests,jest,entities,listing,diff,framework_logs)):
        return text
    output, block = [], []
    kind = ""
    root_listing = bool(_ROOT_SINGLE.search(command))
    object_ids = {}
    def display_identity(match):
        key = match[2]
        label = object_ids.setdefault(key,len(object_ids)+1)
        return "<" + match[1] + " object #" + str(label) + ">"
    lines = text.split("\n")
    go_test = bool(re.search(r"\bgo\s+test\b", command))
    for line in go_case_records(lines) if go_test else lines:
        # Pytest's argument display contains allocator addresses. Preserve type and alias relationships,
        # never transform numbers printed by an application or a failing assertion.
        if "pytest" in command and re.match(r"^\s*[a-zA-Z_]\w*\s*=\s*<",line):
            line = re.sub(r"<([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*) object at (0x[0-9a-fA-F]+)>",display_identity,line)
        record = ""
        if framework_logs and (log := _TF_LOG.fullmatch(line)):
            line = log[1]
        if jest and (suite_time := _JEST_TIME.fullmatch(line)):
            line = suite_time[1] + "<duration>"
        if jest and (case := _JEST_CASE.fullmatch(line)):
            record = "jest test"
            line = case[1]
        elif jest and (suite := _JEST_SUITE.fullmatch(line)):
            record = "jest suite"
            line = suite[1]
        elif go_test and (package := _GO_PACKAGE.fullmatch(line)):
            record = "go package"
            line = package[1]
        elif tests and _RUST.fullmatch(line):
            record = "rust"
        elif tests and _PYTEST.fullmatch(line):
            # Percent is the position in the runner's output. Test ID and status are retained.
            record = "pytest"
            line = re.sub(r"\s+\[\s*\d+%\]$","",line)
        elif tests and _UNIT.fullmatch(line):
            record = "unittest"
        elif tests and (go := _GO.fullmatch(line)):
            record = "go"
            line = go[1]
        elif entities and _ENTITY.fullmatch(line):
            record = "file-trace"
        if record != kind:
            output.extend(sorted(block))
            block.clear()
            kind = record
        if record:
            block.append(line)
            continue
        if listing:
            if line.endswith(":") and not line.startswith((" ", "\t")):
                root_listing = line == "/:"
            match = _LS.fullmatch(line)
            if match:
                mode, links, owner, group, size, name = match.groups()
                # procfs reports a live link count. All fields of ordinary entries remain significant.
                if root_listing and name == "proc" and mode.startswith("d") and size == "0":
                    links = "<procfs>"
                line = " ".join((mode,links,owner,group,size,"<mtime>",name))
        if diff:
            line = _DIFF_MTIME.sub(r"\1\t<mtime>",line)
        output.append(line)
    output.extend(sorted(block))
    return "\n".join(output)


def legacy_window_match(first, second):
    """Old PTY readers retained a variable tail after clipping; compare the entire common suffix."""
    marker = "\n[... output clipped ...]\n"
    if first.count(marker) != 1 or second.count(marker) != 1:
        return False
    head, tail = first.split(marker)
    new_head, new_tail = second.split(marker)
    if head != new_head or min(len(head.encode()), len(tail.encode()), len(new_tail.encode())) < 28000:
        return False
    return tail.endswith(new_tail) or new_tail.endswith(tail)
