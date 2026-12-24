import heapq

from snake_ai.game import constants
from snake_ai.search.node import Node
from snake_ai.search.search_agent import SearchAgent


class GBFSNode(Node):
    """Node ordered by the heuristic h only."""

    __slots__ = ()

    def __lt__(self, other):
        return self.h < other.h


class GBFS(SearchAgent):
    """Greedy Best-First Search: always expands the node closest to the food."""

    node_class = GBFSNode

    def search(self):
        # The heap compares the nodes themselves: how it orders nodes with the
        # same h is part of the thesis results
        queue = [self.initial_node]
        visited = set()
        explored = 0
        while queue:
            node = heapq.heappop(queue)
            self.mark_expanded(node.body[0])
            visited.add(node.occupied)
            if explored == constants.MAX_EXPANDED_NODES:
                return "END"
            if self.is_goal(node):
                return self.get_solution(node)
            for child in node.children():
                if child.occupied not in visited:
                    heapq.heappush(queue, child)
            explored += 1
        return None
