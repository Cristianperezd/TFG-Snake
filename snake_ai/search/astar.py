import heapq
from itertools import count

from snake_ai.search.node import Node
from snake_ai.search.search_agent import SearchAgent


class AStarNode(Node):
    """Node ordered by total cost g + h."""

    __slots__ = ()

    def __lt__(self, other):
        return self.cost < other.cost


class AStar(SearchAgent):
    """A* search ordered by g + h.

    To avoid exploring redundant paths, the agent remembers the lowest cost
    that has reached each cell and discards children that reach a cell with an
    equal or higher cost.
    """

    node_class = AStarNode

    def reset(self, initial_node):
        super().reset(initial_node)
        self.best_cost = {}

    def search(self):
        # Nodes with the same cost leave the queue in the order they entered it
        order = count()
        queue = [(self.initial_node.cost, next(order), self.initial_node)]
        visited = set()
        while queue:
            node = heapq.heappop(queue)[2]
            self.mark_expanded(node.body[0])
            visited.add(node.occupied)
            if self.is_goal(node):
                return self.get_solution(node)
            for child in self.expand(node):
                if child.occupied not in visited:
                    heapq.heappush(queue, (child.cost, next(order), child))
        return None

    def expand(self, node):
        children = []
        for child in node.children():
            cell = child.body[0]
            if child.cost < self.best_cost.get(cell, float("inf")):
                self.best_cost[cell] = child.cost
                children.append(child)
        return children
