/** The board: 25 x 25 cells, numbered row by row as in the Python package. */

export const COLS = 25;
export const ROWS = 25;
export const CELLS = COLS * ROWS;
export const START_LENGTH = 3;
export const MAX_SCORE = CELLS - START_LENGTH;

export type Direction = "UP" | "DOWN" | "LEFT" | "RIGHT";

/** In the order of the Python package: the search agents and PPO depend on it. */
export const DIRECTIONS: readonly Direction[] = ["UP", "DOWN", "LEFT", "RIGHT"];

export const OPPOSITE: Record<Direction, Direction> = {
  UP: "DOWN",
  DOWN: "UP",
  LEFT: "RIGHT",
  RIGHT: "LEFT",
};

export const rowOf = (cell: number) => Math.floor(cell / COLS);
export const colOf = (cell: number) => cell % COLS;

/** The cell next to `cell`, or -1 if it is outside the board. */
export function move(cell: number, direction: Direction): number {
  switch (direction) {
    case "UP":
      return cell >= COLS ? cell - COLS : -1;
    case "DOWN":
      return cell < CELLS - COLS ? cell + COLS : -1;
    case "LEFT":
      return colOf(cell) > 0 ? cell - 1 : -1;
    case "RIGHT":
      return colOf(cell) < COLS - 1 ? cell + 1 : -1;
  }
}

/** The direction from a cell to the one next to it. */
export function directionTo(from: number, to: number): Direction {
  if (to === from - COLS) return "UP";
  if (to === from + COLS) return "DOWN";
  return to === from - 1 ? "LEFT" : "RIGHT";
}
