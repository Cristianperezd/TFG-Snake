"""An A* that does not trap itself.

The A* of the thesis goes for the apple without checking what happens next, and
sooner or later it closes the snake's own way out. This one changes three things:

- The cost: the thesis measures h in pixels and g in moves, so h weighs 20 times
  too much. Here both are in moves, and each step costs one more for every free
  cell around the new one. That makes the snake go along the walls and its own
  body, and keeps the free cells together.
- Time: a cell taken by the body is free by the time the tail has left it.
- Safety: it only eats if there is still a way through free cells from the head to
  the tail. With one, the snake can always follow its tail, so it never gets
  trapped. If eating is not safe yet, it waits: it makes the move that leaves the
  longest way to the tail, until the snake has moved out of the way.

With the board almost full it can wait forever, so after some laps without eating
it goes for the food even if it is not safe. Most games end there, with a few free
cells left.
"""

import heapq

from snake_ai.game import constants
from snake_ai.search.node import NEIGHBOURS as MOVES
from snake_ai.search.node import Node
from snake_ai.search.search_agent import SearchAgent

COLS = constants.GRID_COLS
CELLS = constants.GRID_ROWS * COLS

# Laps (moves / length of the snake) without eating before it stops being careful
PATIENCE = 3

# While it waits, it looks for a path to the food once every this many moves
SEARCH_EVERY = 4

NEIGHBOURS = [tuple(cell for _, cell in moves) for moves in MOVES]
_DIRECTION_TO = {
    (cell, following): direction
    for cell, moves in enumerate(MOVES)
    for direction, following in moves
}

# Sets of cells are integers with one bit per cell, so a whole set moves at once
_BOARD = (1 << CELLS) - 1
_NOT_FIRST_COL = sum(1 << cell for cell in range(CELLS) if cell % COLS != 0)
_NOT_LAST_COL = sum(1 << cell for cell in range(CELLS) if cell % COLS != COLS - 1)


def _bits(cells):
    result = 0
    for cell in cells:
        result |= 1 << cell
    return result


def _around(cells):
    """The cells next to a set of cells."""
    sides = (cells & _NOT_FIRST_COL) >> 1 | (cells & _NOT_LAST_COL) << 1
    return (sides | cells >> COLS | cells << COLS) & _BOARD


def distances(start, targets, free):
    """Moves from `start` to each of `targets` that can be reached through the set of
    `free` cells, as a dict."""
    found = {}
    missing = {cell: 1 << cell for cell in targets}
    reached = 1 << start
    free &= ~reached
    moves = 0
    while missing:
        reached = _around(reached) & free
        if not reached:
            break
        free ^= reached
        moves += 1
        for cell in [cell for cell, bit in missing.items() if reached & bit]:
            found[cell] = moves
            del missing[cell]
    return found


def has_way_out(body):
    """True if there is a way from the head to the tail through free cells."""
    head, tail = body[0], body[-1]
    free = _BOARD & ~_bits(body) | 1 << head
    return head in distances(tail, (head,), free)


class SafeAStar(SearchAgent):
    """A* that only eats when the snake can still reach its tail afterwards.

    `search` returns the path to the food, or a single move when it is better to
    wait. It returns None when no move is safe any more.
    """

    node_class = Node

    def __init__(self, initial_node):
        self.waited = 0  # Moves since the last apple that were not towards the next one
        super().__init__(initial_node)

    def search(self):
        node = self.initial_node
        body, food = list(node.body), node.food
        path = self._next_cells(body, food)
        if path is None:
            return None
        solution = [node.direction]
        for cell, following in zip([body[0], *path], path):
            solution.append(_DIRECTION_TO[cell, following])
        return solution

    def _next_cells(self, body, food):
        patient = self.waited <= PATIENCE * len(body)
        if self.waited % SEARCH_EVERY == 0 or not patient:
            path = self.find_path(body, food)
            if path is not None:
                after = (path[::-1] + body)[: len(body) + 1]
                if not patient or len(after) == CELLS or has_way_out(after):
                    self.waited = 0
                    return path
        self.waited += 1
        cell = self.wait(body, food)
        if cell == food:
            self.waited = 0
        return None if cell is None else [cell]

    def find_path(self, body, food):
        """A cheap path to the food as a list of cells, or None.

        It keeps one way to reach each cell, the cheapest. As cells become free with
        time, a slower way could sometimes go on to a cheaper path, or to the only
        one. Keeping them all would make the search much larger, so it is left out."""
        # Moves until the snake has left each cell
        free_at = [0] * CELLS
        for i, cell in enumerate(body):
            free_at[cell] = len(body) - i
        food_row, food_col = divmod(food, COLS)
        h = [abs(cell // COLS - food_row) + abs(cell % COLS - food_col) for cell in range(CELLS)]

        start = body[0]
        cost = {start: 0}
        moves = {start: 0}
        parent = {}
        done = set()
        order = 0  # Cells with the same cost leave the queue in the order they entered it
        queue = [(h[start], order, start)]
        while queue:
            cell = heapq.heappop(queue)[2]
            if cell in done:
                continue
            done.add(cell)
            self.mark_expanded(cell)
            if cell == food:
                path = []
                while cell != start:
                    path.append(cell)
                    cell = parent[cell]
                return path[::-1]
            time = moves[cell] + 1
            for following in NEIGHBOURS[cell]:
                if following in done or free_at[following] > time:
                    continue
                total = cost[cell] + 1
                for around in NEIGHBOURS[following]:
                    if free_at[around] <= time:
                        total += 1
                if total < cost.get(following, CELLS * 5):
                    cost[following] = total
                    moves[following] = time
                    parent[following] = cell
                    order += 1
                    heapq.heappush(queue, (total + h[following], order, following))
        return None

    def wait(self, body, food):
        """The move that leaves the longest way to the tail, or None if none leaves one."""
        # The tail moves away, so the way has to reach the block before it
        free = _BOARD & ~_bits(body[:-1])
        moves = [cell for cell in NEIGHBOURS[body[0]] if cell != food and free >> cell & 1]
        to_tail = distances(body[-2], moves, free)
        if to_tail:
            return max((cell for cell in moves if cell in to_tail), key=to_tail.get)
        # Eating may be the only move left
        if food in NEIGHBOURS[body[0]] and has_way_out([food, *body]):
            return food
        return None
