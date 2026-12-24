import "@fontsource-variable/instrument-sans";
import "./style.css";
import type { Direction } from "./board";
import { Match } from "./match";
import { AGENTS, type Player, playerById, PLAYERS } from "./players";

/** Moves per second that the slider chooses from. */
const SPEEDS = [4, 6, 8, 10, 14, 20, 40, 80, 150, 300, 600, 1200, 2500];
const HUMAN_SPEED = SPEEDS.indexOf(8);
const AGENT_SPEED = SPEEDS.indexOf(40);

/** Most time per frame for playing moves, so the page stays smooth. */
const FRAME_BUDGET_MS = 10;

/** A finger has to move this far (in pixels) to turn the snake. */
const SWIPE_PX = 22;

const KEYS: Record<string, Direction> = {
  ArrowUp: "UP",
  ArrowDown: "DOWN",
  ArrowLeft: "LEFT",
  ArrowRight: "RIGHT",
  KeyW: "UP",
  KeyS: "DOWN",
  KeyA: "LEFT",
  KeyD: "RIGHT",
};

const find = <T extends HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const boards = find("#boards");
const pauseButton = find<HTMLButtonElement>("#pause");
const speedInput = find<HTMLInputElement>("#speed");
const speedValue = find<HTMLOutputElement>("#speed-value");
const planInput = find<HTMLInputElement>("#plan");
const playerButtons = new Map<string, HTMLButtonElement>();
const viewButtons = document.querySelectorAll<HTMLButtonElement>("[data-view]");

let matches: Match[] = [];
let player: Player = playerById("safe-astar")!;
let paused = false;
let agentSpeed = AGENT_SPEED;
let humanSpeed = HUMAN_SPEED;

const comparing = () => matches.length > 1;
const playing = () => (comparing() ? null : matches[0]);
const isHuman = () => playing()?.isHuman ?? false;

function setPaused(value: boolean) {
  paused = value;
  pauseButton.textContent = paused ? "Resume" : "Pause";
}

function show(players: readonly Player[]) {
  const compare = players.length > 1;
  matches = players.map((each) => new Match(each, !compare));
  boards.replaceChildren(...matches.map((match) => match.root));
  boards.classList.toggle("compare", compare);
  document.body.classList.toggle("comparing", compare);
  matches.forEach((match) => match.refreshTheme());
  if (!compare) matches[0].canvas.classList.toggle("steerable", isHuman());

  for (const [id, button] of playerButtons) {
    button.setAttribute("aria-pressed", String(!compare && id === players[0].id));
  }
  for (const button of viewButtons) {
    button.setAttribute("aria-pressed", String((button.dataset.view === "compare") === compare));
  }
  planInput.disabled = !players.some((each) => each.plans);
  speedInput.value = String(isHuman() ? humanSpeed : agentSpeed);
  updateSpeed();
  setPaused(false);
  history.replaceState(null, "", compare ? "#compare" : `#${players[0].id}`);
}

function choose(next: Player) {
  player = next;
  show([player]);
}

function updateSpeed() {
  const index = Number(speedInput.value);
  if (isHuman()) humanSpeed = index;
  else agentSpeed = index;
  speedValue.textContent = `${SPEEDS[index].toLocaleString("en")} moves/s`;
  speedInput.setAttribute("aria-valuetext", speedValue.textContent);
}

function restart() {
  matches.forEach((match) => match.restart());
  setPaused(false);
}

function buildPlayers() {
  for (const each of PLAYERS) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "player";
    button.dataset.player = each.id;
    const add = (tag: string, className: string, text: string) => {
      const node = document.createElement(tag);
      node.className = className;
      node.textContent = text;
      button.append(node);
    };
    add("span", "name", each.name);
    add("span", "description", each.description);
    if (each.average !== null) add("span", "average", String(each.average));
    button.addEventListener("click", () => choose(each));
    playerButtons.set(each.id, button);
    find("#players").append(button);
  }
}

function listen() {
  for (const button of viewButtons) {
    button.addEventListener("click", () => {
      show(button.dataset.view === "compare" ? AGENTS : [player]);
    });
  }
  pauseButton.addEventListener("click", () => setPaused(!paused));
  find("#restart").addEventListener("click", restart);
  speedInput.max = String(SPEEDS.length - 1);
  speedInput.addEventListener("input", updateSpeed);
  planInput.addEventListener("change", () => matches.forEach((match) => match.redraw()));

  // After using a control with the mouse, the keys go back to the game: Space
  // pauses and the arrows steer. With the keyboard (detail 0) it keeps the focus.
  addEventListener("click", (event) => {
    if (event.detail > 0) setTimeout(() => (document.activeElement as HTMLElement | null)?.blur());
  });

  addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const direction = KEYS[event.code];
    // With the slider focused, the arrow keys change the speed
    const onSlider = event.target === speedInput && event.code.startsWith("Arrow");
    if (direction && isHuman() && !onSlider) {
      event.preventDefault();
      if (!paused) playing()!.steer(direction);
      return;
    }
    // Buttons and the switch already use Space and Enter
    const onControl = event.target instanceof HTMLButtonElement || event.target === planInput;
    if (event.code === "Space" && !onControl) {
      event.preventDefault();
      if (isHuman() && playing()!.finished) restart();
      else setPaused(!paused);
    } else if (event.code === "Enter" && !onControl && isHuman() && playing()!.finished) {
      restart();
    } else if (event.code === "KeyR") {
      restart();
    } else if (event.code === "KeyP" && !planInput.disabled) {
      planInput.click();
    }
  });

  let origin: { x: number; y: number } | null = null;
  boards.addEventListener("pointerdown", (event) => {
    if (isHuman() && event.target === playing()!.canvas) origin = { x: event.clientX, y: event.clientY };
  });
  addEventListener("pointermove", (event) => {
    if (!origin || !isHuman() || paused) return;
    const dx = event.clientX - origin.x;
    const dy = event.clientY - origin.y;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < SWIPE_PX) return;
    playing()!.steer(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? "RIGHT" : "LEFT") : dy > 0 ? "DOWN" : "UP");
    origin = { x: event.clientX, y: event.clientY };
  });
  for (const type of ["pointerup", "pointercancel"]) addEventListener(type, () => (origin = null));

  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    matches.forEach((match) => match.refreshTheme());
  });
  new ResizeObserver(() => matches.forEach((match) => match.redraw())).observe(boards);
}

let previous = performance.now();
function frame(now: number) {
  const elapsed = paused ? 0 : Math.min(now - previous, 100);
  previous = now;
  const speed = SPEEDS[Number(speedInput.value)];
  matches.forEach((match, index) => {
    // Each board has its share of the time that is left
    const start = performance.now();
    const share = (FRAME_BUDGET_MS - (start - now)) / (matches.length - index);
    match.update(elapsed, speed, start + Math.max(1, share), planInput.checked);
  });
  requestAnimationFrame(frame);
}

buildPlayers();
listen();
const hash = location.hash.slice(1);
if (hash === "compare") show(AGENTS);
else choose(playerById(hash) ?? player);
requestAnimationFrame(frame);
