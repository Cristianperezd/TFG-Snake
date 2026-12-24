"""An agent that always fills the board, following a cycle that it keeps shortening.

A Hamiltonian cycle goes through every cell and comes back to its start. A snake
that follows one never crashes: the cell ahead is free, or it is the tail's, which
moves away at the same time. But it is slow, because the apple may be a whole lap
away. This agent keeps that guarantee and, before going for each apple, rearranges
the part of the cycle that the snake does not occupy to reach the apple sooner.

An odd board (25 x 25) has no Hamiltonian cycle: moves alternate between the two
colours of a chessboard, and one colour has one more cell than the other. So the
cycle covers every cell but one, the top left corner or its diagonal neighbour.
Both touch the same two cells of the cycle, which can go through either of them,
and it goes through the one with the apple when there is one.
"""

from snake_ai.game import constants
from snake_ai.search.node import Node
from snake_ai.search.search_agent import SearchAgent

ROWS, COLS = constants.GRID_ROWS, constants.GRID_COLS

# The two cells that take turns in the cycle
CORNER, DIAGONAL = 0, COLS + 1

_DIRECTIONS = {-COLS: "UP", COLS: "DOWN", -1: "LEFT", 1: "RIGHT"}


def first_cycle():
    """A cycle through every cell but the corner, as a list of cell numbers.

    It goes down the first column, comes back up in a zigzag of rows and, as the
    number of rows left is odd, ends with a zigzag of columns along the top."""
    cells = [(row, 0) for row in range(1, ROWS)]
    for row in range(ROWS - 1, 2, -1):
        cols = range(1, COLS)
        cells += [(row, col) for col in (cols if row % 2 == 0 else reversed(cols))]
    cells += [(2, col) for col in range(1, COLS)]
    for col in range(COLS - 1, 1, -1):
        cells += [(row, col) for row in ((1, 0) if col % 2 == 0 else (0, 1))]
    cells += [(0, 1), (1, 1)]
    return [row * COLS + col for row, col in cells]


def _starting_cycles():
    """The first cycle and its reflection in the diagonal, in both directions."""
    cycle = first_cycle()
    reflected = [cell % COLS * COLS + cell // COLS for cell in cycle]
    return [cycle, cycle[::-1], reflected, reflected[::-1]]


def start_cycle(body):
    """A cycle that starts at the snake's head and ends with the rest of its body,
    or None if the body does not fit in any of the starting cycles."""
    for cycle in _starting_cycles():
        if body[0] in cycle:
            start = cycle.index(body[0])
            cycle = cycle[start:] + cycle[:start]
            if follows(cycle, body):
                return cycle
    return None


def follows(cycle, body):
    """True if `cycle` starts at the head and the body is right behind it."""
    return cycle[0] == body[0] and cycle[: -len(body) : -1] == list(body[1:])


def shorten(cycle, length, food):
    """Rearrange `cycle` to reach `food` in fewer moves, while it can be done.

    `cycle` starts at the head of a snake of `length` blocks, whose body is the
    end of the list and does not change. Return the new cycle."""
    distance = cycle.index(food)
    while True:
        change = _best_change(cycle, length, distance)
        if change is None:
            return cycle
        distance, *edges = change
        cycle = _apply(cycle, *edges)


def _parallel_edges(cycle, length):
    """For each free edge of the cycle, the free edges next to it in the opposite
    direction. Edge i goes from cycle[i] to cycle[i + 1]."""
    size = len(cycle)
    free = size - length + 1  # The last free edge arrives at the tail
    index = {cell: i for i, cell in enumerate(cycle)}
    # The edges of the cell that takes turns with the corner must stay
    turn = index[DIAGONAL] if DIAGONAL in index else index[CORNER]
    fixed = (turn, (turn - 1) % size)
    parallel = []
    for i in range(free):
        beside = []
        if i not in fixed:
            start, end = cycle[i], cycle[(i + 1) % size]
            for offset in (-COLS, COLS) if abs(start - end) == 1 else (-1, 1):
                if abs(offset) == 1 and (start + offset) // COLS != start // COLS:
                    continue
                j = index.get(end + offset)
                if j is None or j >= free or j in fixed:
                    continue
                if cycle[(j + 1) % size] == start + offset:
                    beside.append(j)
        parallel.append(beside)
    return parallel


def _best_change(cycle, length, distance):
    """The change that brings the food closest: (new distance, i, j, k, a), or None.

    Two parallel edges i and j with opposite directions can be swapped for the
    two that cross between them. That separates the cells from i + 1 to j into a
    loop, and doing the same with an edge `a` of the loop and an edge `k` of the
    rest joins them again, somewhere else. The result is a cycle through the same
    cells. The food gets closer when the loop was before it and is moved after
    it, or when the food is in the loop and the loop is moved closer."""
    parallel = _parallel_edges(cycle, length)
    best, best_distance = None, distance
    for i, beside in enumerate(parallel):
        for j in beside:
            if j <= i:
                continue
            loop = j - i
            food_in_loop = i < distance <= j
            if not food_in_loop and i >= distance:
                continue
            for a in range(i + 1, j):
                for k in parallel[a]:
                    if i <= k <= j:
                        continue
                    if food_in_loop:
                        before = k if k < i else k - loop
                        new_distance = before + 1 + (distance - a - 1) % loop
                    else:
                        new_distance = distance - (loop if k >= distance else 0)
                    if new_distance < best_distance:
                        best, best_distance = (new_distance, i, j, k, a), new_distance
    return best


def _apply(cycle, i, j, k, a):
    loop = cycle[a + 1 : j + 1] + cycle[i + 1 : a + 1]
    if k < i:
        return cycle[: k + 1] + loop + cycle[k + 1 : i + 1] + cycle[j + 1 :]
    return cycle[: i + 1] + cycle[j + 1 : k + 1] + loop + cycle[k + 1 :]


class Cycle(SearchAgent):
    """Follows a cycle through the board, shortened before each apple.

    The snake's body is always a stretch of the cycle, so the agent never gets
    trapped and every game ends with the board full. Between searches the cycle
    is kept in `cycle`, as cell numbers from the snake's head at the last search.

    It can only start from a snake that fits in one of the starting cycles, like
    the one at the start of a game; otherwise `search` returns None.
    """

    node_class = Node

    def __init__(self, initial_node):
        self.cycle = None
        super().__init__(initial_node)

    def search(self):
        node = self.initial_node
        body, food = node.body, node.food
        if self.cycle is None or not follows(self.cycle, body):
            self.cycle = start_cycle(body)
            if self.cycle is None:
                return None
        cycle, size, length = self.cycle, len(self.cycle), len(body)

        path = []
        if food not in cycle:
            # The cycle has to go through the food instead of the cell that takes
            # turns with it. If the snake is on that cell, first go round until it
            # has left it (or, with the cycle full, is about to).
            turn = cycle.index(DIAGONAL if food == CORNER else CORNER)
            turn = turn or size  # The head is on it: a whole lap to come back
            wait = turn - 1 if length == size else max(0, turn - (size - length))
            path = cycle[1 : wait + 1]
            cycle = cycle[wait:] + cycle[:wait]
            cycle[(turn - wait) % size] = food

        cycle = shorten(cycle, length, food)
        distance = cycle.index(food)
        path += cycle[1 : distance + 1]
        # From the food, where the next search starts
        self.cycle = cycle[distance:] + cycle[:distance]

        solution, cell = [node.direction], body[0]
        for next_cell in path:
            solution.append(_DIRECTIONS[next_cell - cell])
            cell = next_cell
        return solution
