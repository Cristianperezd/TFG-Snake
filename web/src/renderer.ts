import { colOf, COLS, rowOf, ROWS } from "./board";
import type { Agent, Game } from "./game";

type Color = [number, number, number];

interface Theme {
  dot: string;
  apple: string;
  leaf: string;
  eye: string;
  pupil: string;
  head: Color;
  tail: Color;
}

/** Thickness of the snake, in cells. */
const THICKNESS = 0.74;

function parseColor(value: string): Color {
  const hex = value.trim().slice(1);
  return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Color;
}

const rgba = ([r, g, b]: Color, alpha = 1) => `rgba(${r}, ${g}, ${b}, ${alpha})`;

/** Draws a game on a canvas, sharp at any size. The unit is one cell. */
export class Renderer {
  private readonly context: CanvasRenderingContext2D;
  private theme!: Theme;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.context = canvas.getContext("2d")!;
    this.readTheme();
  }

  /** Read the colours from the CSS variables of the canvas. */
  readTheme() {
    const style = getComputedStyle(this.canvas);
    const get = (name: string) => style.getPropertyValue(name).trim();
    this.theme = {
      dot: get("--dot"),
      apple: get("--apple"),
      leaf: get("--leaf"),
      eye: get("--eye"),
      pupil: get("--pupil"),
      head: parseColor(get("--snake-head")),
      tail: parseColor(get("--snake-tail")),
    };
  }

  /** `progress` (0 to 1) is how much of the last move to show. */
  draw(game: Game, progress: number, ate: boolean, agent: Agent | null, showPlan: boolean) {
    const { canvas, context } = this;
    const size = Math.round(canvas.clientWidth * devicePixelRatio);
    if (canvas.width !== size) canvas.width = canvas.height = size;
    const cell = size / COLS;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, size, size);
    context.setTransform(cell, 0, 0, cell, cell / 2, cell / 2); // (0, 0) is the middle of the first cell

    this.drawDots();
    if (showPlan && agent) this.drawPlan(game, agent);
    if (game.end !== "board full") this.drawApple(game.food);
    // The snake gets to the apple at the end of the move
    if (ate && progress < 0.6) this.drawApple(game.body[0]);
    this.drawSnake(game, progress);
  }

  private drawDots() {
    const { context } = this;
    context.fillStyle = this.theme.dot;
    context.beginPath();
    for (let row = 0; row < ROWS; row++) {
      for (let col = 0; col < COLS; col++) context.rect(col - 0.04, row - 0.04, 0.08, 0.08);
    }
    context.fill();
  }

  private trace(cells: readonly number[], closed = false) {
    const { context } = this;
    context.beginPath();
    cells.forEach((cell) => context.lineTo(colOf(cell), rowOf(cell)));
    if (closed) context.closePath();
  }

  private drawPlan(game: Game, agent: Agent) {
    const { context, theme } = this;
    context.lineCap = context.lineJoin = "round";
    context.fillStyle = rgba(theme.head, 0.14);
    for (const cell of new Set(agent.explored)) {
      context.fillRect(colOf(cell) - 0.5, rowOf(cell) - 0.5, 1, 1);
    }
    if (agent.cycle) {
      this.trace(agent.cycle, true);
      context.strokeStyle = rgba(theme.head, 0.3);
      context.lineWidth = 0.08;
      context.stroke();
    }
    if (agent.plan.length > 0) {
      this.trace([game.body[0], ...agent.plan]);
      context.strokeStyle = rgba(theme.head, 0.75);
      context.lineWidth = 0.16;
      context.stroke();
    }
  }

  private drawApple(cell: number) {
    const { context, theme } = this;
    const x = colOf(cell);
    const y = rowOf(cell);
    context.fillStyle = theme.apple;
    context.beginPath();
    context.arc(x, y + 0.04, 0.34, 0, 2 * Math.PI);
    context.fill();
    context.fillStyle = theme.leaf;
    context.beginPath();
    context.ellipse(x + 0.13, y - 0.36, 0.16, 0.08, -0.6, 0, 2 * Math.PI);
    context.fill();
  }

  private drawSnake(game: Game, progress: number) {
    const { context, theme } = this;
    const { body } = game;
    const points = body.map((cell) => [colOf(cell), rowOf(cell)]);
    // The head is still leaving the second block, and the tail its last cell
    const towards = ([fromX, fromY]: number[], [toX, toY]: number[]) => [
      fromX + (toX - fromX) * progress,
      fromY + (toY - fromY) * progress,
    ];
    points[0] = towards(points[1], points[0]);
    points.push(towards([colOf(game.lastTail), rowOf(game.lastTail)], points[points.length - 1]));

    context.lineCap = context.lineJoin = "round";
    context.lineWidth = THICKNESS;
    // The colour fades to the tail in at most 48 strokes: fewer seams between them
    const last = points.length - 1;
    const step = Math.ceil(last / 48);
    for (let i = last; i > 0; i -= step) {
      const t = i / last;
      const color = theme.head.map((c, channel) => Math.round(c + (theme.tail[channel] - c) * t));
      context.strokeStyle = rgba(color as Color);
      context.beginPath();
      for (let j = i; j >= Math.max(0, i - step); j--) context.lineTo(points[j][0], points[j][1]);
      context.stroke();
    }

    const [x, y] = points[0];
    const dx = colOf(body[0]) - colOf(body[1]);
    const dy = rowOf(body[0]) - rowOf(body[1]);
    for (const side of [-1, 1]) {
      const eyeX = x + dx * 0.08 - dy * 0.19 * side;
      const eyeY = y + dy * 0.08 + dx * 0.19 * side;
      context.fillStyle = theme.eye;
      context.beginPath();
      context.arc(eyeX, eyeY, 0.13, 0, 2 * Math.PI);
      context.fill();
      context.fillStyle = theme.pupil;
      context.beginPath();
      context.arc(eyeX + dx * 0.05, eyeY + dy * 0.05, 0.065, 0, 2 * Math.PI);
      context.fill();
    }
  }
}
