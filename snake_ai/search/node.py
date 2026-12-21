from snake_ai.game import constants
from snake_ai.game.food import Food
from snake_ai.game.snake import Snake

# Cells are numbered row by row, which is much cheaper to handle than a Vector2
# per block. _NEIGHBOURS[cell] lists the (direction, cell) moves that stay on the
# board, in the order of constants.DIRECTIONS.
_OFFSETS = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


def _neighbours(cell):
    row, col = divmod(cell, constants.GRID_COLS)
    moves = ((d, row + _OFFSETS[d][0], col + _OFFSETS[d][1]) for d in constants.DIRECTIONS)
    return tuple(
        (direction, r * constants.GRID_COLS + c)
        for direction, r, c in moves
        if 0 <= r < constants.GRID_ROWS and 0 <= c < constants.GRID_COLS
    )


_NEIGHBOURS = [_neighbours(cell) for cell in range(constants.GRID_ROWS * constants.GRID_COLS)]


def _cell(position):
    """Cell number of a position in pixels."""
    row, col = int(position.y / constants.BLOCK), int(position.x / constants.BLOCK)
    return row * constants.GRID_COLS + col


class Node:
    """A state in the search tree.

    The state is kept small, because a search creates thousands of nodes:

    body: cell numbers of the snake, head first.
    occupied: the same cells as the bits of an integer. The food does not move
        during a search, so two nodes have the same board exactly when their
        `occupied` is the same.
    direction: the move that led here (in the root, the snake's direction).

    h: Manhattan distance (in pixels) from the snake's head to the food.
    g: number of moves from the root of the search.
    cost: g + h.
    """

    __slots__ = ("body", "occupied", "direction", "food", "parent", "h", "g", "cost")

    def __init__(self, board, snake: Snake, food: Food):
        """Root of a search, from the state of a game. `board` is not needed: the
        snake and the food already say what is in each cell."""
        body = tuple(_cell(block) for block in snake.body)
        occupied = 0
        for cell in body:
            occupied |= 1 << cell
        self._set(body, occupied, snake.direction, _cell(food.pos), None, 1)

    def _set(self, body, occupied, direction, food, parent, g):
        self.body = body
        self.occupied = occupied
        self.direction = direction
        self.food = food
        self.parent = parent
        self.g = g
        self.h = self.calculate_h()
        self.cost = self.h + g

    def calculate_h(self):
        row, col = divmod(self.body[0], constants.GRID_COLS)
        food_row, food_col = divmod(self.food, constants.GRID_COLS)
        return (abs(row - food_row) + abs(col - food_col)) * constants.BLOCK

    def children(self):
        """The states after each move that does not hit a wall or the snake's body."""
        body, occupied = self.body, self.occupied
        rest = body[:-1]
        without_tail = occupied ^ (1 << body[-1])
        children = []
        for direction, cell in _NEIGHBOURS[body[0]]:
            bit = 1 << cell
            if not occupied & bit:
                child = object.__new__(type(self))
                child._set(
                    (cell, *rest), without_tail | bit, direction, self.food, self, self.g + 1
                )
                children.append(child)
        return children
