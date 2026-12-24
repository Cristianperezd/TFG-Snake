from pygame.math import Vector2

from snake_ai.game import constants
from snake_ai.game.snake import next_position


class SearchAgent:
    """Common logic for the search agents.

    The game asks the agent for a path to the food (`search`), then follows it
    one move per frame. A path can also stop before the food: the game asks for
    another one when it ends. `state` is 0 when a new path is needed and 1 while the
    agent is following `solution`; `counter` is the index of the next move.

    Subclasses set `node_class` to the node type their search is ordered by.

    For drawing only, `expanded` lists the head position of every node the
    last search expanded (it does not affect the search).
    """

    node_class = None

    def __init__(self, initial_node):
        self.reset(initial_node)

    def reset(self, initial_node):
        self.initial_node = initial_node
        self.state = 0
        self.solution = None
        self.counter = 0
        self.expanded = []

    def search(self):
        raise NotImplementedError

    def mark_expanded(self, cell):
        row, col = divmod(cell, constants.GRID_COLS)
        self.expanded.append(Vector2(col * constants.BLOCK, row * constants.BLOCK))

    def get_solution(self, node):
        """List of directions from the root to `node`. The first one is the root's
        current direction, which the game skips."""
        solution = []
        while node is not None:
            solution.append(node.direction)
            node = node.parent
        solution.reverse()
        return solution

    def planned_path(self, head):
        """Cells (pixel positions) the snake will visit from `head` while it
        follows the current path to the food; empty when it has no path."""
        if self.state != 1 or not self.solution:
            return []
        cells = []
        for direction in self.solution[self.counter :]:
            head = next_position(head, direction)
            cells.append(head)
        return cells

    def is_goal(self, node):
        return node.body[0] == node.food
