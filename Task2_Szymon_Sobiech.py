#!/usr/bin/env python3
from typing import List, Set
from dataclasses import dataclass
import pygame
from enum import Enum, unique
import sys
import random


FPS = 10

INIT_LENGTH = 4

WIDTH = 480
HEIGHT = 480
GRID_SIDE = 24
GRID_WIDTH = WIDTH // GRID_SIDE
GRID_HEIGHT = HEIGHT // GRID_SIDE

BRIGHT_BG = (103, 223, 235)
DARK_BG = (78, 165, 173)

SNAKE_COL = (6, 38, 7)
FOOD_COL = (224, 160, 38)
OBSTACLE_COL = (209, 59, 59)
VISITED_COL = (24, 42, 142)


@unique
class Direction(tuple, Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)

    def reverse(self):
        x, y = self.value
        return Direction((x * -1, y * -1))


@dataclass
class Position:
    x: int
    y: int

    def check_bounds(self, width: int, height: int):
        return (self.x >= width) or (self.x < 0) or (self.y >= height) or (self.y < 0)

    def draw_node(self, surface: pygame.Surface, color: tuple, background: tuple):
        r = pygame.Rect(
            (int(self.x * GRID_SIDE), int(self.y * GRID_SIDE)), (GRID_SIDE, GRID_SIDE)
        )
        pygame.draw.rect(surface, color, r)
        pygame.draw.rect(surface, background, r, 1)

    def __eq__(self, o: object) -> bool:
        if isinstance(o, Position):
            return (self.x == o.x) and (self.y == o.y)
        else:
            return False

    def __str__(self):
        return f"X{self.x};Y{self.y};"

    def __hash__(self):
        return hash(str(self))


class GameNode:
    nodes: Set[Position] = set()

    def __init__(self):
        self.position = Position(0, 0)
        self.color = (0, 0, 0)

    def randomize_position(self):
        try:
            GameNode.nodes.remove(self.position)
        except KeyError:
            pass

        condidate_position = Position(
            random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1),
        )

        if condidate_position not in GameNode.nodes:
            self.position = condidate_position
            GameNode.nodes.add(self.position)
        else:
            self.randomize_position()

    def draw(self, surface: pygame.Surface):
        self.position.draw_node(surface, self.color, BRIGHT_BG)


class Food(GameNode):
    def __init__(self):
        super(Food, self).__init__()
        self.color = FOOD_COL
        self.randomize_position()


class Obstacle(GameNode):
    def __init__(self):
        super(Obstacle, self).__init__()
        self.color = OBSTACLE_COL
        self.randomize_position()


class Snake:
    def __init__(self, screen_width, screen_height, init_length):
        self.color = SNAKE_COL
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.init_length = init_length
        self.reset()

    def reset(self):
        self.length = self.init_length
        self.positions = [Position((GRID_SIDE // 2), (GRID_SIDE // 2))]
        self.direction = random.choice([e for e in Direction])
        self.score = 0
        self.hasReset = True

    def get_head_position(self) -> Position:
        return self.positions[0]

    def turn(self, direction: Direction):
        if self.length > 1 and direction.reverse() == self.direction:
            return
        else:
            self.direction = direction

    def move(self):
        self.hasReset = False
        cur = self.get_head_position()
        x, y = self.direction.value
        new = Position(cur.x + x, cur.y + y,)
        if self.collide(new):
            self.reset()
        else:
            self.positions.insert(0, new)
            while len(self.positions) > self.length:
                self.positions.pop()

    def collide(self, new: Position):
        return (new in self.positions) or (new.check_bounds(GRID_WIDTH, GRID_HEIGHT))

    def eat(self, food: Food):
        if self.get_head_position() == food.position:
            self.length += 1
            self.score += 1
            while food.position in self.positions:
                food.randomize_position()

    def hit_obstacle(self, obstacle: Obstacle):
        if self.get_head_position() == obstacle.position:
            self.length -= 1
            self.score -= 1
            if self.length == 0:
                self.reset()

    def draw(self, surface: pygame.Surface):
        for p in self.positions:
            p.draw_node(surface, self.color, BRIGHT_BG)


class Player:
    def __init__(self) -> None:
        self.visited_color = VISITED_COL
        self.visited: Set[Position] = set()
        self.chosen_path: List[Direction] = []

    def move(self, snake: Snake) -> bool:
        try:
            next_step = self.chosen_path.pop(0)
            snake.turn(next_step)
            return False
        except IndexError:
            return True

    def search_path(self, snake: Snake, food: Food, *obstacles: Set[Obstacle]):
        """
        Do nothing, control is defined in derived classes
        """
        pass

    def turn(self, direction: Direction):
        """
        Do nothing, control is defined in derived classes
        """
        pass

    def draw_visited(self, surface: pygame.Surface):
        for p in self.visited:
            p.draw_node(surface, self.visited_color, BRIGHT_BG)


class SnakeGame:
    def __init__(self, snake: Snake, player: Player) -> None:
        pygame.init()
        pygame.display.set_caption("AIFundamentals - SnakeGame")

        self.snake = snake
        self.food = Food()
        self.obstacles: Set[Obstacle] = set()
        for _ in range(40):
            ob = Obstacle()
            while any([ob.position == o.position for o in self.obstacles]):
                ob.randomize_position()
            self.obstacles.add(ob)

        self.player = player

        self.fps_clock = pygame.time.Clock()

        self.screen = pygame.display.set_mode(
            (snake.screen_height, snake.screen_width), 0, 32
        )
        self.surface = pygame.Surface(self.screen.get_size()).convert()
        self.myfont = pygame.font.SysFont("monospace", 16)

    def drawGrid(self):
        for y in range(0, int(GRID_HEIGHT)):
            for x in range(0, int(GRID_WIDTH)):
                p = Position(x, y)
                if (x + y) % 2 == 0:
                    p.draw_node(self.surface, BRIGHT_BG, BRIGHT_BG)
                else:
                    p.draw_node(self.surface, DARK_BG, DARK_BG)

    def run(self):
        while not self.handle_events():
            self.fps_clock.tick(FPS)
            self.drawGrid()
            if self.player.move(self.snake) or self.snake.hasReset:
                self.player.search_path(self.snake, self.food, self.obstacles)
                self.player.move(self.snake)
            self.snake.move()
            self.snake.eat(self.food)
            for ob in self.obstacles:
                self.snake.hit_obstacle(ob)
            for ob in self.obstacles:
                ob.draw(self.surface)
            self.player.draw_visited(self.surface)
            self.snake.draw(self.surface)
            self.food.draw(self.surface)
            self.screen.blit(self.surface, (0, 0))
            text = self.myfont.render(
                "Score {0}".format(self.snake.score), 1, (0, 0, 0)
            )
            self.screen.blit(text, (5, 10))
            pygame.display.update()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                if event.key == pygame.K_UP:
                    self.player.turn(Direction.UP)
                elif event.key == pygame.K_DOWN:
                    self.player.turn(Direction.DOWN)
                elif event.key == pygame.K_LEFT:
                    self.player.turn(Direction.LEFT)
                elif event.key == pygame.K_RIGHT:
                    self.player.turn(Direction.RIGHT)
        return False


class HumanPlayer(Player):
    def __init__(self):
        super(HumanPlayer, self).__init__()

    def turn(self, direction: Direction):
        self.chosen_path.append(direction)


# ----------------------------------
# DO NOT MODIFY CODE ABOVE THIS LINE
# ----------------------------------


class SearchBasedPlayer(Player):
    """
    Algorytmy:
      - 'bfs'      (▲ UP)
      - 'dfs'      (▼ DOWN)
      - 'dijkstra' (◄ LEFT)
      - 'astar'    (► RIGHT)
    """
    def __init__(self):
        super(SearchBasedPlayer, self).__init__()
        self.algo = 'astar'  # domyślnie A*
        self._OBSTACLE_PENALTY = 10  # koszt przejścia przez "złe" pole

    # Strzałki służą tu do WYBORU algorytmu, nie do sterowania ruchem.
    def turn(self, direction: Direction):
        if direction == Direction.UP:
            self.algo = 'bfs'
        elif direction == Direction.DOWN:
            self.algo = 'dfs'
        elif direction == Direction.LEFT:
            self.algo = 'dijkstra'
        elif direction == Direction.RIGHT:
            self.algo = 'astar'
        # po zmianie algorytmu bieżąca ścieżka może przestać być pożądana
        self.chosen_path.clear()

    # ---- narzędzia wspólne ----
    def _in_bounds(self, p: Position) -> bool:
        return (0 <= p.x < GRID_WIDTH) and (0 <= p.y < GRID_HEIGHT)

    def _neighbors(self, p: Position):
        for d in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
            nx, ny = p.x + d.value[0], p.y + d.value[1]
            yield Position(nx, ny), d

    def _reconstruct(self, parent, start: Position, goal: Position) -> List[Direction]:
        if goal not in parent:
            return []
        path_dirs: List[Direction] = []
        cur = goal
        while cur != start:
            prev = parent[cur]
            dx = cur.x - prev.x
            dy = cur.y - prev.y
            path_dirs.append(Direction((dx, dy)))
            cur = prev
        path_dirs.reverse()
        return path_dirs

    def _blocked_cells(self, snake: Snake) -> Set[Position]:
        # Blokujemy CAŁE ciało węża (uproszczenie – bez symulacji ogona w czasie)
        return set(snake.positions)

    def _obstacle_positions(self, obstacles: Set[Obstacle]) -> Set[Position]:
        return {ob.position for ob in obstacles}

    # ---- ALGORYTMY ----
    def _bfs(self, start: Position, goal: Position, blocked: Set[Position],
             obstacles_pos: Set[Position]) -> (List[Direction], Set[Position]):
        from collections import deque
        q = deque([start])
        parent = {start: start}
        visited_order: Set[Position] = set()
        while q:
            cur = q.popleft()
            # nie kolorujemy przeszkód na niebiesko
            if cur not in obstacles_pos:
                visited_order.add(cur)
            if cur == goal:
                break
            for npos, _ in self._neighbors(cur):
                if not self._in_bounds(npos):
                    continue
                if (npos in blocked) and (npos != goal):
                    continue
                if npos in obstacles_pos:  # BFS unika czerwonych
                    continue
                if npos in parent:
                    continue
                parent[npos] = cur
                q.append(npos)
        return self._reconstruct(parent, start, goal), visited_order

    def _dfs(self, start: Position, goal: Position, blocked: Set[Position],
             obstacles_pos: Set[Position]) -> (List[Direction], Set[Position]):
        stack = [start]
        parent = {start: start}
        visited_order: Set[Position] = set()
        while stack:
            cur = stack.pop()
            if cur in visited_order:
                continue
            # nie kolorujemy przeszkód na niebiesko
            if cur not in obstacles_pos:
                visited_order.add(cur)
            if cur == goal:
                break
            for npos, _ in self._neighbors(cur):
                if not self._in_bounds(npos):
                    continue
                if (npos in blocked) and (npos != goal):
                    continue
                if npos in obstacles_pos:  # DFS unika czerwonych
                    continue
                if npos in parent:
                    continue
                parent[npos] = cur
                stack.append(npos)
        return self._reconstruct(parent, start, goal), visited_order

    def _dijkstra(self, start: Position, goal: Position, blocked: Set[Position],
                  obstacles_pos: Set[Position]) -> (List[Direction], Set[Position]):
        import heapq
        from itertools import count
        INF = 10**9
        tie = count()  # unikamy porównań Position przy remisach

        g = {start: 0}
        parent = {start: start}
        pq = [(0, next(tie), start)]  # (cost, tie, node)
        visited_order: Set[Position] = set()

        while pq:
            cost, _, cur = heapq.heappop(pq)
            if cur in visited_order:
                continue
            # nie kolorujemy przeszkód na niebiesko
            if cur not in obstacles_pos:
                visited_order.add(cur)
            if cur == goal:
                break
            for npos, _ in self._neighbors(cur):
                if not self._in_bounds(npos):
                    continue
                if (npos in blocked) and (npos != goal):
                    continue
                step = self._OBSTACLE_PENALTY if (npos in obstacles_pos) else 1
                new_cost = cost + step
                if new_cost < g.get(npos, INF):
                    g[npos] = new_cost
                    parent[npos] = cur
                    heapq.heappush(pq, (new_cost, next(tie), npos))
        return self._reconstruct(parent, start, goal), visited_order

    def _astar(self, start: Position, goal: Position, blocked: Set[Position],
               obstacles_pos: Set[Position]) -> (List[Direction], Set[Position]):
        import heapq
        from itertools import count

        def h(p: Position) -> int:
            # Manhattan, admissible przy ruchu 4-kierunkowym
            return abs(p.x - goal.x) + abs(p.y - goal.y)

        INF = 10**9
        tie = count()  # unikamy porównań Position przy remisach

        g = {start: 0}
        parent = {start: start}
        pq = [(h(start), next(tie), 0, start)]  # (f, tie, g, node)
        visited_order: Set[Position] = set()

        while pq:
            f, _, cost, cur = heapq.heappop(pq)
            if cur in visited_order:
                continue
            # nie kolorujemy przeszkód na niebiesko
            if cur not in obstacles_pos:
                visited_order.add(cur)
            if cur == goal:
                break
            for npos, _ in self._neighbors(cur):
                if not self._in_bounds(npos):
                    continue
                if (npos in blocked) and (npos != goal):
                    continue
                step = self._OBSTACLE_PENALTY if (npos in obstacles_pos) else 1
                tentative_g = g[cur] + step
                if tentative_g < g.get(npos, INF):
                    g[npos] = tentative_g
                    parent[npos] = cur
                    heapq.heappush(pq, (tentative_g + h(npos), next(tie), tentative_g, npos))
        return self._reconstruct(parent, start, goal), visited_order

    # ---- API wywoływane z pętli gry ----
    def search_path(self, snake: Snake, food: Food, *obstacles: Set[Obstacle]):
        # odbiór zbioru przeszkód (przychodzi jako pierwszy argument varargs)
        obstacles_set: Set[Obstacle] = obstacles[0] if obstacles else set()
        obstacles_pos = self._obstacle_positions(obstacles_set)

        start = snake.get_head_position()
        goal = food.position

        # reset wizualizacji visited i dotychczasowej ścieżki
        self.visited.clear()
        self.chosen_path.clear()

        blocked = self._blocked_cells(snake)

        if self.algo == 'bfs':
            path, visited_order = self._bfs(start, goal, blocked, obstacles_pos)
        elif self.algo == 'dfs':
            path, visited_order = self._dfs(start, goal, blocked, obstacles_pos)
        elif self.algo == 'dijkstra':
            path, visited_order = self._dijkstra(start, goal, blocked, obstacles_pos)
        else:
            path, visited_order = self._astar(start, goal, blocked, obstacles_pos)

        # pokoloruj odwiedzone (na niebiesko) — bez pól-przeszkód
        self.visited |= visited_order

        # zapisz ścieżkę do odtworzenia
        self.chosen_path.extend(path)
        # brak ścieżki => chosen_path puste => move() zwróci True i nie zmieni kierunku,
        # czyli algorytm „zatrzymuje się” (nie dodajemy żadnych ruchów).


if __name__ == "__main__":
    snake = Snake(WIDTH, WIDTH, INIT_LENGTH)
    # Sterowanie AI (domyślnie A*, strzałkami wybierasz algorytm: ▲BFS, ▼DFS, ◄Dijkstra, ►A*)
    player = SearchBasedPlayer()
    # Aby grać ręcznie, zamień na:
    # player = HumanPlayer()
    game = SnakeGame(snake, player)
    game.run()
