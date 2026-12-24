/**
 * Python's `heapq`, step by step. GBFS puts nodes with the same value in the
 * queue, and which of them comes out first depends on how the heap moves them,
 * so another heap would play different games.
 */
export class Heap<T> {
  private readonly items: T[] = [];

  constructor(private readonly less: (a: T, b: T) => boolean) {}

  get size() {
    return this.items.length;
  }

  push(item: T) {
    this.items.push(item);
    this.siftDown(0, this.items.length - 1);
  }

  pop(): T {
    const last = this.items.pop()!;
    if (this.items.length === 0) return last;
    const first = this.items[0];
    this.items[0] = last;
    this.siftUp(0);
    return first;
  }

  private siftDown(start: number, position: number) {
    const item = this.items[position];
    while (position > start) {
      const parent = (position - 1) >> 1;
      if (!this.less(item, this.items[parent])) break;
      this.items[position] = this.items[parent];
      position = parent;
    }
    this.items[position] = item;
  }

  private siftUp(position: number) {
    const end = this.items.length;
    const start = position;
    const item = this.items[position];
    let child = 2 * position + 1;
    while (child < end) {
      const right = child + 1;
      if (right < end && !this.less(this.items[child], this.items[right])) child = right;
      this.items[position] = this.items[child];
      position = child;
      child = 2 * position + 1;
    }
    this.items[position] = item;
    this.siftDown(start, position);
  }
}
