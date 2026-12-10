"""Map-based recovery used only when the optional demo mode gets stuck."""

from heapq import heappop, heappush
from math import atan2, cos, degrees, dist, hypot, radians, sin

from pysimbotlib.core.Global import SIMBOTMAP_SIZE

CELL = 10
NEIGHBORS = tuple(
    (dx, dy)
    for dx in (-CELL, 0, CELL)
    for dy in (-CELL, 0, CELL)
    if dx or dy
)


def projected_position(robot, move, turn=0):
    heading = radians(-(robot._direction + turn))
    return robot.x + move * cos(heading), robot.y + move * sin(heading)


class RouteRecovery:
    def __init__(self):
        self.nodes = None
        self.route = []
        self.goal = None
        self.detour_heading = None

    @staticmethod
    def can_move(robot, move):
        return robot._is_valid_position(projected_position(robot, move))

    def find_route(self, robot, goal):
        if self.nodes is None:
            width, height = SIMBOTMAP_SIZE
            self.nodes = {
                (x, y)
                for x in range(CELL, width - CELL, CELL)
                for y in range(CELL, height - CELL, CELL)
                if robot._is_valid_position((x, y))
            }

        start = min(self.nodes, key=lambda point: dist(point, robot.pos))
        target = min(self.nodes, key=lambda point: dist(point, goal))
        frontier = [(0, start)]
        costs = {start: 0}
        parent = {}
        while frontier:
            _, point = heappop(frontier)
            if point == target:
                path = [target]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                return path[-2::-1]
            x, y = point
            for dx, dy in NEIGHBORS:
                neighbor = (x + dx, y + dy)
                if neighbor not in self.nodes:
                    continue
                if dx and dy and ((x + dx, y) not in self.nodes or (x, y + dy) not in self.nodes):
                    continue
                cost = costs[point] + hypot(dx, dy)
                if cost < costs.get(neighbor, float("inf")):
                    costs[neighbor] = cost
                    parent[neighbor] = point
                    heappush(frontier, (cost + dist(neighbor, target), neighbor))
        return []

    def choose_action(self, robot, distances):
        objective = robot._sm.objectives[0]
        goal = (objective.center_x - robot.width / 2, objective.center_y - robot.height / 2)
        if goal != self.goal or robot.stuck or (self.route and dist(robot.pos, self.route[0]) > 23):
            self.goal = goal
            self.detour_heading = None
            self.route = self.find_route(robot, goal)

        if robot.stuck:
            if self.can_move(robot, -5):
                return "B"

        while self.route and dist(robot.pos, self.route[0]) <= 6:
            self.route.pop(0)
        x, y = self.route[0] if self.route else goal
        heading = degrees(atan2(robot.y - y, x - robot.x))
        steer = (heading - robot._direction + 180) % 360 - 180
        tolerance = 12
        if self.detour_heading is not None:
            steer = (self.detour_heading - robot._direction + 180) % 360 - 180
            tolerance = 2.5
        if abs(steer) > tolerance:
            return "R" if steer > 0 else "L"
        if self.can_move(robot, 5):
            self.detour_heading = None
            return "F"

        # At a corner the closest heading can be blocked even when the waypoint is valid.
        # Turn toward the nearest traversable heading, using the same 5-degree actions.
        offsets = sorted(range(-175, 181, 5), key=lambda turn: (abs(turn - steer), abs(turn)))
        for turn in offsets:
            if turn and robot._is_valid_position(projected_position(robot, 5, turn)):
                self.detour_heading = (robot._direction + turn) % 360
                return "R" if turn > 0 else "L"
        return "R" if distances[1] > distances[7] else "L"
