"""Sparse branch-local memory for definite assignment and SFG construction."""


class _State:
    """Share a prefix across branches. None masks an inherited assignment."""

    __slots__ = ("changes", "depth", "parent")

    def __init__(self, parent=None):
        self.parent = parent
        self.depth = 0 if parent is None else parent.depth + 1
        self.changes = {}

    def get(self, address):
        state = self
        while state is not None:
            if address in state.changes:
                return state.changes[address]
            state = state.parent
        return None


def _merge(states, combine, *, exclusive):
    """Visit only writes since the paths diverged, not the shared prefix."""
    if len(states) == 1:
        return states[0]
    changed = set()
    frontier = set(states)
    while len(frontier) > 1:
        depth = max(state.depth for state in frontier)
        for state in tuple(frontier):
            if state.depth == depth:
                changed.update(state.changes)
                frontier.remove(state)
                frontier.add(state.parent)
    base = frontier.pop()
    # After all outstanding branches rejoin, it is safe to update the
    # common prefix in place. Sequential diamonds then stay at constant depth.
    result = base if exclusive and base is not None else _State(base)
    for address in sorted(changed):
        result.changes[address] = combine(address, [s.get(address) for s in states])
    return result


class _Flow:
    """Transfer ownership on straight lines and fork only at actual branches."""

    def __init__(self, ir):
        self.ir = ir
        self.pending = {}

    def enter(self, block, predecessors, combine):
        """Consume incoming edges and publish the state's outgoing references."""
        if not predecessors:
            state = _State()
        else:
            states = [self.pending.pop((pred, block)) for pred in predecessors]
            state = _merge(states, combine, exclusive=not self.pending)
        targets = self.ir.successors[block]
        # A return is an edge to a synthetic common exit.
        for target in targets or (None,):
            self.pending[block, target] = _State(state) if len(targets) > 1 else state
        return state

    def exit(self, combine):
        """Combine return states in the same order as the return instructions."""
        return _merge(list(self.pending.values()), combine, exclusive=True)
