"""Pure, deterministic editing of ordered ID lists."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter


class Conflict(ValueError):
    """The proposed expectations cannot hold together."""


class StaleResult(ValueError):
    """The displayed rank no longer identifies the same list."""


@dataclass(frozen=True)
class Rule:
    query: str
    prefer: str
    over: str | None = None
    top_k: int | None = None
    enabled: bool = True
    origin: str = "manual"
    exclusions: tuple = ()
    action: str | None = None

    def __post_init__(self):
        if not isinstance(self.exclusions, (tuple, list)) or any(
            not isinstance(q, str) or not q.strip() for q in self.exclusions
        ):
            raise ValueError("Invalid preview exclusions")
        object.__setattr__(self, "exclusions", tuple(self.exclusions))
        if self.origin not in ("manual", "transfer"):
            raise ValueError("Invalid rule origin")
        if not all(isinstance(x, str) and x.strip() for x in (self.query, self.prefer)):
            raise ValueError("Non-empty query and ID required")
        if type(self.enabled) is not bool:
            raise ValueError("Invalid enabled flag")
        if self.action is not None:
            if (
                self.action not in ("remove", "pin")
                or self.enabled
                or self.over is not None
            ):
                raise ValueError("Invalid display rule")
            if type(self.top_k) is not int or self.top_k < 1:
                raise ValueError("Invalid display rank")
        elif self.over is None:
            if type(self.top_k) is not int or self.top_k < 1 or self.enabled:
                raise ValueError("Containment checks need a positive top_k")
        elif (
            self.top_k is not None
            or not isinstance(self.over, str)
            or not self.over.strip()
            or self.prefer == self.over
        ):
            raise Conflict("Use two different non-empty document IDs")

    @property
    def key(self):
        return (self.query, self.prefer, self.over, self.top_k, self.action)

    def check(self, ids):
        if self.action == "remove":
            return "pass" if self.prefer not in ids else "fail"
        if self.action == "pin":
            return (
                "pass" if ids[self.top_k - 1 : self.top_k] == (self.prefer,) else "fail"
            )
        if self.prefer not in ids or (self.over is not None and self.over not in ids):
            return "missing"
        bound = self.top_k if self.over is None else ids.index(self.over)
        return "pass" if ids.index(self.prefer) < bound else "fail"


def validate(rules):
    """Check all expectations including those retained after pruning."""
    graph = TopologicalSorter()
    fixed = set()
    positions = set()
    for r in rules:
        if r.action:
            key = (r.query, r.prefer)
            slot = (r.query, r.top_k)
            if key in fixed or (r.action == "pin" and slot in positions):
                raise Conflict("Conflicting display rules")
            fixed.add(key)
            if r.action == "pin":
                positions.add(slot)
        if r.over is not None:
            graph.add((r.query, r.over), (r.query, r.prefer))
    try:
        graph.prepare()
    except CycleError as exc:
        nodes = exc.args[1]
        raise Conflict(
            f"{nodes[0][0]!r} cycle: " + " > ".join(n[1] for n in nodes)
        ) from None


def arrange(ids, rules):
    """Emit a blocked item only after its prerequisites, in original order."""
    rules = tuple(rules)
    hidden = {r.prefer for r in rules if r.action == "remove"}
    pins = sorted(
        (r.top_k, r.prefer) for r in rules if r.action == "pin" and r.prefer in ids
    )
    if hidden or pins:
        movable = [d for d in ids if d not in hidden]
        arranged = list(arrange(movable, [r for r in rules if not r.action]))
        for _, d in pins:
            arranged.remove(d)
        for pos, d in pins:
            arranged.insert(pos - 1, d)
        return tuple(arranged)
    rank = {d: i for i, d in enumerate(ids)}
    needs = {}
    for r in rules:
        if r.enabled and r.prefer in rank and r.over in rank:
            needs.setdefault(r.over, []).append(r.prefer)
    if not needs:
        return tuple(ids)
    placed = set()
    out = []
    for d in ids:
        stack = [(d, False)]
        while stack:
            item, done = stack.pop()
            if item in placed:
                continue
            if done:
                placed.add(item)
                out.append(item)
            else:
                stack.append((item, True))
                stack.extend(
                    (s, False)
                    for s in sorted(needs.get(item, ()), key=rank.get, reverse=True)
                )
    return tuple(out)
