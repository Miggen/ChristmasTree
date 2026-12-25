from collections import Counter, deque
import random
import numpy as np
from scipy.spatial import distance


snake_color = (255, 255, 255)
food_color = (255, 0, 0)
no_color = (0, 0, 0)


class Snake:
    def __init__(
        self,
        lights_pos,
        light_control,
        snake_color=snake_color,
        food_color=food_color,
    ):
        self.light_control = light_control
        self.lights_pos = lights_pos
        self.snake_color = tuple(snake_color)
        self.food_color = tuple(food_color)
        n_lights = lights_pos.shape[0]

        self.distances = distance.squareform(distance.pdist(lights_pos, "euclidean"))
        closest = np.argsort(self.distances, axis=1)

        adj = [set() for _ in range(n_lights)]
        max_dist = 0.35
        min_neighbors = 4

        for src in range(n_lights):
            # Gabriel-pruned neighbors within max_dist
            kept = []
            for dst in closest[src, 1:]:
                d = self.distances[src, dst]
                if d > max_dist and len(kept) >= min_neighbors:
                    break
                closer_neighbor = any(
                    self.distances[nb, dst] < d for nb in kept
                )
                if not closer_neighbor or len(kept) < min_neighbors:
                    kept.append(int(dst))
                if len(kept) >= 8:
                    break

            for dst in kept:
                adj[src].add(dst)
                adj[dst].add(src)

        self.neighbors = [sorted(s) for s in adj]
        self.reset()

    def reset(self):
        self.light_control.set_all(*no_color)
        self.snake = []
        self.visit_count = Counter()
        self.steps_since_food = 0
        self.snake.append(self.get_new_idx())
        self.light_control.set(self.snake[0], *self.snake_color)
        self.create_food()

    def create_food(self):
        idx = self.get_new_idx()
        if idx is None:
            self.reset()
            return
        self.food = idx
        self.visit_count.clear()
        self.steps_since_food = 0
        self.light_control.set(idx, *self.food_color)

    def get_new_idx(self):
        occupied = set(self.snake)
        available = [i for i in range(self.lights_pos.shape[0]) if i not in occupied]
        if not available:
            return None
        return random.choice(available)

    def _bfs_next_step(self, start, target, blocked):
        """Returns first step along shortest path from start to target avoiding blocked."""
        if start == target:
            return None
        queue = deque([(start, None)])
        visited = {start}
        while queue:
            node, first_step = queue.popleft()
            for nb in self.neighbors[node]:
                if nb in visited or (nb in blocked and nb != target):
                    continue
                step_node = nb if first_step is None else first_step
                if nb == target:
                    return step_node
                visited.add(nb)
                queue.append((nb, step_node))
        return None

    def _reachable_stats(self, start, blocked, tail):
        """Returns (reachable_count, can_reach_tail) from start avoiding blocked."""
        queue = deque([start])
        visited = {start}
        can_reach_tail = start == tail
        while queue:
            node = queue.popleft()
            for nb in self.neighbors[node]:
                if nb == tail:
                    can_reach_tail = True
                if nb in visited or nb in blocked:
                    continue
                visited.add(nb)
                queue.append(nb)
        return len(visited), can_reach_tail

    def next_snake_idx(self):
        head = self.snake[0]
        tail = self.snake[-1]
        # Tail will vacate unless we eat food on this step
        body_no_tail = set(self.snake[:-1])

        candidates = [nb for nb in self.neighbors[head] if nb not in body_no_tail]
        if not candidates:
            return head

        # 1. Try shortest BFS path to food, verifying it doesn't trap us
        bfs_step = self._bfs_next_step(head, self.food, body_no_tail)
        if bfs_step is not None:
            will_grow = bfs_step == self.food
            next_blocked = set(self.snake) if will_grow else set(self.snake[:-1])
            next_blocked.add(bfs_step)
            reach_cnt, reaches_tail = self._reachable_stats(bfs_step, next_blocked, tail)
            if reaches_tail or reach_cnt >= len(self.snake) + 2:
                return bfs_step

        # 2. Otherwise pick safe move that reaches tail, maximizes free space, and avoids loops
        best_nb = candidates[0]
        best_score = (-1, -1, -1e9, -1e9)
        for nb in candidates:
            next_blocked = set(self.snake[:-1]) | {nb}
            reach_cnt, reaches_tail = self._reachable_stats(nb, next_blocked, tail)
            score = (
                1 if reaches_tail else 0,
                reach_cnt,
                -self.visit_count[nb],
                -self.distances[nb, self.food],
            )
            if score > best_score:
                best_score = score
                best_nb = nb
        return best_nb

    def move_snake(self):
        next_idx = self.next_snake_idx()
        if next_idx in self.snake[:-1] or next_idx == self.snake[0]:
            self.reset()
            return

        self.visit_count[next_idx] += 1
        self.snake.insert(0, next_idx)
        self.light_control.set(next_idx, *self.snake_color)
        if next_idx == self.food:
            self.create_food()
        else:
            outgoing_idx = self.snake.pop()
            if outgoing_idx != next_idx:
                self.light_control.set(outgoing_idx, *no_color)
            self.steps_since_food += 1
            if self.steps_since_food > 120:
                self.light_control.set(self.food, *no_color)
                self.create_food()

    def step(self):
        self.move_snake()
