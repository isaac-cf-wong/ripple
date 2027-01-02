"""Arrange the generated code of ``lane_source`` for a GPU.

A setup is one long list of statements, and each of them runs once for a point. On a GPU such code mostly waits for its
instructions. ``source`` merges the setups of all structures and divides the statements into phases. In a phase each
worker has its own statements, and it needs only values from itself or from earlier phases.
It also computes each repeated expression once.
"""

import re

LINE = re.compile(r"^(\s*)const (V|M) (v\d+) = (.*);$")
NAME = re.compile(r"\bv\d+\b")
SWAPS = re.compile(r"^(v\d+) ([*+|&]) (v\d+)$")
TURN = re.compile(r"^(sin|cos)\((v\d+)\)$")


def _renamed(text, names):
    """Replace the names of variables."""
    return NAME.sub(lambda m: names.get(m[0], m[0]), text)


def _shifted(text, variables, kept):
    """Add a number to those of the variables and of the kept values."""
    text = NAME.sub(lambda m: f"v{int(m[0][1:]) + variables}", text)
    return re.sub(r"kept\[(\d+)\]", lambda m: f"kept[{int(m[1]) + kept}]", text)


def tidy(code):
    """Return the code with each expression computed once, and each sine together with its cosine."""
    out, names, known, turns = [], {}, {}, {}
    both = {}
    for line in code.splitlines():
        if "static void" in line:
            names, known, turns = {}, {}, {}
        found = LINE.match(line)
        if not found:
            out.append(_renamed(line, names))
            continue
        space, kind, name, value = found.groups()
        value = _renamed(value, names)
        swap = SWAPS.match(value)
        if swap and swap[3] < swap[1]:
            value = f"{swap[3]} {swap[2]} {swap[1]}"
        if value in known:
            names[name] = known[value]
            continue
        known[value] = name
        turn = TURN.match(value)
        if turn:
            at = turns.setdefault(turn[2], len(out))
            if at != len(out):
                both[at] = turn[2]
        out.append(f"{space}const {kind} {name} = {value};")
    # The second function of the same angle takes its value from the first place.
    lines, seen = [], {}
    for at, line in enumerate(out):
        found = LINE.match(line)
        turn = found and TURN.match(found[4])
        if "static void" in line:
            seen = {}
        if at in both:
            seen[both[at]] = True
            lines.append(
                f"    V sin_{both[at]}, cos_{both[at]}; sincos({both[at]}, sin_{both[at]}, cos_{both[at]});"
            )
        if turn and turn[2] in seen:
            line = f"    const V {found[3]} = {turn[1]}_{turn[2]};"
        lines.append(line)
    return "\n".join(lines) + "\n"


COSTS = {
    "cbrt": 25, "exp": 20, "log": 20, "sqrt": 12, "atan": 25, "atan2": 35, "sin": 20, "cos": 20, "sincos": 35,
    "tan": 40, "acos": 30, "asin": 30, "ellint_F": 400, "rem": 30, "tanh": 30,
}  # fmt: skip


def cost(line):
    """Return about how long a statement takes, in multiplications."""
    solve = re.search(r"solve<(\d)>", line)
    if solve:
        n = int(solve[1])
        return n**3 // 3 + n * n + 6 * n * (n + 1)
    return (
        1
        + 10 * line.count(" / ")
        + sum(COSTS.get(x, 0) for x in re.findall(r"\b(\w+)\(", line))
    )


def _find(pattern: str, text: str) -> re.Match[str]:
    """Return the first match, which the generated code always has."""
    found = re.search(pattern, text)
    if found is None:
        raise ValueError(f"The generated code has no part like {pattern!r}")
    return found


def pieces(code):
    """Return the structures as tuples of name, constants, statements of the setup and the code of the step."""
    found = []
    for part in re.split(r"(?=struct \w+ \{)", code)[1:]:
        name = _find(r"^struct (\w+)", part)[1]
        constants = _find(r"static constexpr .*;", part)[0]
        begin, middle = (
            part.index("static void setup("),
            part.index("static void step("),
        )
        body = part[begin:middle].splitlines()[1:]
        lines = [x for x in body if re.match(r"\s*(const [VM] |V |kept\[)", x)]
        found.append(
            (
                name,
                constants,
                lines,
                part[middle:].replace("__attribute__((flatten)) ", ""),
            )
        )
    return found


def statements(lines):
    """Return each statement with the names it defines, and the names it needs. Parts of one result stay together."""
    made, out = {}, []
    for line in lines:
        text = line.strip()
        first = re.match(r"(?:const )?(V|M) (v\d+)", text)
        if text.startswith("V sin_"):
            argument = _find(r"^V sin_(v\d+)", text)[1]
            made["turn " + argument] = len(out)
            out.append({"text": [text], "defines": {}, "needs": {argument}})
            continue
        turn = re.match(r"const V (v\d+) = (?:sin|cos)_(v\d+);$", text)
        taken = re.match(r"const V (v\d+) = (v\d+)\[\d+\];$", text)
        part = turn or taken
        if part:
            at = made["turn " + part[2] if turn else part[2]]
            out[at]["text"].append(text)
            out[at]["defines"][part[1]] = "V"
            continue
        needs = set(NAME.findall(text))
        if text.startswith("V "):
            name = _find(r"^V (v\d+)", text)[1]
            made[name] = len(out)
            out.append({"text": [text], "defines": {}, "needs": needs - {name}})
        elif first:
            out.append(
                {
                    "text": [text],
                    "defines": {first[2]: first[1]},
                    "needs": needs - {first[2]},
                }
            )
        else:
            out.append({"text": [text], "defines": {}, "needs": needs})
    return out


def schedule(nodes, workers, budget):
    """Give each statement a phase and a worker. Return these and the number of phases."""
    maker = {x: i for i, n in enumerate(nodes) for x in n["defines"]}
    before = [{maker[x] for x in n["needs"]} for n in nodes]
    costs = [sum(cost(x) for x in n["text"]) for n in nodes]
    # The longest chain that follows a statement says how urgent it is.
    after = costs[:]
    for i in range(len(nodes) - 1, -1, -1):
        for j in before[i]:
            after[j] = max(after[j], costs[j] + after[i])
    place, left, lengths = {}, list(range(len(nodes))), []
    while left:
        load, later = [0] * workers, []
        # A statement follows the ones that it needs, because those have longer chains.
        for i in sorted(left, key=lambda i: (-after[i], i)):
            now = {
                place[j][1]
                for j in before[i]
                if j in place and place[j][0] == len(lengths)
            }
            ready = all(j in place for j in before[i])
            worker = (
                min(now, default=None)
                if now
                else min(range(workers), key=load.__getitem__)
            )
            if (
                not ready
                or len(now) > 1
                or load[worker] + costs[i] > max(budget, costs[i])
            ):
                later.append(i)
                continue
            place[i] = (len(lengths), worker)
            load[worker] += costs[i]
        lengths.append(max(load))
        left = later
    return place, len(lengths)


def source(code, workers=16, budget=400):
    """Arrange generated structures for ``lanes_cuda.h``.

    The result has the structures with their steps, and ``setup_part(phase, worker, point, held, kept)`` for one worker
    in one phase. Before the next phase, all workers of a point must have finished.
    The constants of the structures follow each other in ``kept``, in the order of the code.
    The caller defines ``LANES_TOGETHER``, the distance in ``held`` between two values of a point.

    Args:
        code (str): One or more structures from ``lane_source.source``.
        workers (int): Number of threads that share the setup of a point.
        budget (int): Longest phase, in units of about one multiplication, unless one statement takes longer.

    Returns:
        str: The code for the GPU.
    """
    found = pieces(code)
    lines, offset = [], 0
    for number, (_, constants, body, _) in enumerate(found):
        for line in body:
            lines.append(_shifted(line, number * 1000000, offset))
        offset += int(_find(r"size = (\d+)", constants)[1])
    lines = tidy("static void\n" + "\n".join(lines)).splitlines()[1:]
    nodes = statements(lines)
    # The parameters are read wherever they are needed.
    given = {
        x: n["text"][0] for n in nodes for x in n["defines"] if "point[" in n["text"][0]
    }
    nodes = [n for n in nodes if "point[" not in n["text"][0]]
    for n in nodes:
        n["given"] = sorted(n["needs"] & set(given))
        n["needs"] -= set(given)
    place, phases = schedule(nodes, workers, budget)
    maker = {x: i for i, n in enumerate(nodes) for x in n["defines"]}
    kind = {x: k for n in nodes for x, k in n["defines"].items()}
    crossing = sorted(
        {
            x
            for i, n in enumerate(nodes)
            for x in n["needs"]
            if place[maker[x]] != place[i]
        },
        key=lambda x: int(x[1:]),
    )
    held = {x: k for k, x in enumerate(crossing)}
    groups = {}
    for i in range(len(nodes)):
        groups.setdefault(place[i], []).append(i)
    out, calls = [], []
    for (phase, worker), members in sorted(groups.items()):
        out.append(
            f"__device__ __noinline__ void part_{phase}_{worker}(const double* point, double* held, double* kept) {{"
        )
        here = {x for i in members for x in nodes[i]["defines"]}
        for x in sorted({x for i in members for x in nodes[i]["given"]}):
            out.append("  " + given[x])
        for x in sorted({x for i in members for x in nodes[i]["needs"]} - here):
            value = f"held[{held[x]} * LANES_TOGETHER]"
            out.append(
                f"  const {kind[x]} {x} = {f'bits({value})' if kind[x] == 'M' else value};"
            )
        for i in members:
            out += ["  " + x for x in nodes[i]["text"]]
            for x in nodes[i]["defines"]:
                if x in held:
                    out.append(
                        f"  held[{held[x]} * LANES_TOGETHER] = {f'real({x})' if kind[x] == 'M' else x};"
                    )
        out.append("}")
        calls.append((phase, worker))
    out.append(
        "__device__ __forceinline__ void setup_part(int phase, int worker, const double* point, double* held, double* kept) {"
    )
    out.append(f"  switch (phase * {workers} + worker) {{")
    out += [
        f"    case {p * workers + w}: return part_{p}_{w}(point, held, kept);"
        for p, w in calls
    ]
    out += [
        "  }",
        "}",
        f"constexpr int setup_workers = {workers}, setup_phases = {phases}, setup_held = {len(held)};",
    ]
    steps = []
    for name, constants, _, step in found:
        steps.append(f"struct {name} {{\n  {constants}\n  __device__ " + tidy(step))
    return "\n".join(steps + out) + "\n"
