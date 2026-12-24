import { type Direction, MAX_SCORE, OPPOSITE } from "./board";
import { type Agent, type EndReason, Game } from "./game";
import type { Player } from "./players";
import { Renderer } from "./renderer";

const END_TEXT: Record<EndReason, string> = {
  collision: "Crashed",
  "no path": "No path to the apple",
  "board full": "Board full",
};

/** How long an agent's result stays before its next game. */
const NEXT_GAME_MS = 3000;

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className: string, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

/** One board: a player, their games one after another, and the results so far. */
export class Match {
  readonly root = element("article", "match");
  readonly canvas = element("canvas", "board");
  private readonly score = element("strong", "score");
  private readonly stats = element("dl", "stats");
  private readonly progressBar = element("div", "progress");
  private readonly message = element("div", "message");
  private readonly renderer: Renderer;
  private readonly results = { games: 0, total: 0, best: 0 };

  private game!: Game;
  private agent!: Agent | null;
  private turns: Direction[] = [];
  private pending = 0; // Moves due, with the part of the next one already shown
  private ate = false;
  private sinceEnd = 0; // Time since the game ended, without the pauses
  private started = false;
  private dirty = true;

  /** `replay` starts the agent's next game on its own. */
  constructor(
    readonly player: Player,
    private readonly replay: boolean,
  ) {
    this.root.dataset.player = player.id;
    this.canvas.setAttribute("role", "img");
    this.canvas.setAttribute("aria-label", `Snake board, played by ${player.name}`);
    this.message.setAttribute("role", "status");

    const head = element("header", "match-head");
    const scoreBox = element("p", "score-box");
    scoreBox.append(this.score, element("span", "", `of ${MAX_SCORE}`));
    head.append(element("h2", "", player.name), scoreBox, this.stats);
    const frame = element("div", "frame");
    frame.append(this.canvas, this.message);
    this.root.append(head, this.progressBar, frame);
    this.renderer = new Renderer(this.canvas);
    this.restart();
  }

  /** Call it once the board is in the page, and when the colours change. */
  refreshTheme() {
    this.renderer.readTheme();
    this.dirty = true;
  }

  redraw() {
    this.dirty = true;
  }

  get isHuman() {
    return this.player.id === "human";
  }

  get finished() {
    return this.game.end !== null;
  }

  restart() {
    this.game = new Game();
    this.agent = this.player.makeAgent();
    this.turns = [];
    this.pending = 0;
    this.ate = false;
    this.started = !this.isHuman;
    this.dirty = true;
    this.message.replaceChildren();
    this.message.classList.toggle("start", !this.started);
    if (!this.started) this.showMessage("Press an arrow key or swipe");
    this.updateStats();
  }

  /** Turn the snake (human player). Two quick turns are kept for the next moves. */
  steer(direction: Direction) {
    if (!this.isHuman || this.finished) return;
    if (!this.started) {
      this.started = true;
      this.message.replaceChildren();
      this.message.classList.remove("start");
    }
    const previous = this.turns[this.turns.length - 1] ?? this.game.direction;
    if (direction === previous || direction === OPPOSITE[previous] || this.turns.length >= 2) return;
    this.turns.push(direction);
  }

  /** Play the moves due after `elapsed` ms, until `deadline` at most, and draw. */
  update(elapsed: number, speed: number, deadline: number, showPlan: boolean) {
    if (this.finished) {
      this.sinceEnd += elapsed;
      if (this.replay && !this.isHuman && this.sinceEnd > NEXT_GAME_MS) this.restart();
    } else if (this.started && elapsed > 0) {
      this.pending += (elapsed / 1000) * speed;
      let moved = false;
      while (this.pending >= 1 && !this.finished) {
        this.pending--;
        this.advance();
        moved = true;
        if (performance.now() > deadline) this.pending %= 1; // Too fast for this computer
      }
      if (moved) this.updateStats();
      this.dirty = true;
    }
    if (!this.dirty) return;
    this.dirty = false;
    const progress = this.finished ? 1 : this.pending;
    this.renderer.draw(this.game, progress, this.ate, this.agent, showPlan);
  }

  private advance() {
    const { game } = this;
    const score = game.score;
    const turn = this.turns.shift();
    if (turn) game.direction = turn;
    game.advance(this.agent);
    this.ate = game.score > score;
    if (!game.end) return;
    this.sinceEnd = 0;
    this.results.games++;
    this.results.total += game.score;
    this.results.best = Math.max(this.results.best, game.score);
    const apples = game.score === 1 ? "1 apple" : `${game.score} apples`;
    this.showMessage(END_TEXT[game.end], apples, true);
  }

  private showMessage(title: string, detail = "", again = false) {
    const card = element("div", "card");
    card.append(element("strong", "", title));
    if (detail) card.append(element("span", "", detail));
    if (again) {
      const button = element("button", "primary", "Play again");
      button.type = "button";
      button.addEventListener("click", () => this.restart());
      card.append(button);
    }
    this.message.replaceChildren(card);
  }

  private updateStats() {
    const { game, results } = this;
    this.score.textContent = String(game.score);
    this.progressBar.style.setProperty("--progress", String(game.score / MAX_SCORE));
    const rows: [string, string][] = [["Moves", game.moves.toLocaleString("en")]];
    if (results.games > 0) {
      const mean = results.total / results.games;
      rows.push(["Best", String(results.best)], ["Average", mean.toFixed(1)]);
    }
    this.stats.replaceChildren(
      ...rows.map(([name, value]) => {
        const row = element("div", "");
        row.append(element("dt", "", name), element("dd", "", value));
        return row;
      }),
    );
  }
}
