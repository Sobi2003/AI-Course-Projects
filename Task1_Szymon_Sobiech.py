#!/usr/bin/env python3
# Based on https://python101.readthedocs.io/pl/latest/pygame/pong/#
import pygame
from typing import Type
import skfuzzy as fuzz
import skfuzzy.control as fuzzcontrol

FPS = 30


class Board:
    def __init__(self, width: int, height: int):
        self.surface = pygame.display.set_mode((width, height), 0, 32)
        pygame.display.set_caption("AIFundamentals - PongGame")

    def draw(self, *args):
        background = (0, 0, 0)
        self.surface.fill(background)
        for drawable in args:
            drawable.draw_on(self.surface)

        pygame.display.update()


class Drawable:
    def __init__(self, x: int, y: int, width: int, height: int, color=(255, 255, 255)):
        self.width = width
        self.height = height
        self.color = color
        self.surface = pygame.Surface(
            [width, height], pygame.SRCALPHA, 32
        ).convert_alpha()
        self.rect = self.surface.get_rect(x=x, y=y)

    def draw_on(self, surface):
        surface.blit(self.surface, self.rect)


class Ball(Drawable):
    def __init__(
        self,
        x: int,
        y: int,
        radius: int = 20,
        color=(255, 10, 0),
        speed: int = 3,
    ):
        super(Ball, self).__init__(x, y, radius, radius, color)
        pygame.draw.ellipse(self.surface, self.color, [0, 0, self.width, self.height])
        self.x_speed = speed
        self.y_speed = speed
        self.start_speed = speed
        self.start_x = x
        self.start_y = y
        self.start_color = color
        self.last_collision = 0

    def bounce_y(self):
        self.y_speed *= -1

    def bounce_x(self):
        self.x_speed *= -1

    def bounce_y_power(self):
        self.color = (
            self.color[0],
            self.color[1] + 10 if self.color[1] < 255 else self.color[1],
            self.color[2],
        )
        pygame.draw.ellipse(self.surface, self.color, [0, 0, self.width, self.height])
        self.x_speed *= 1.1
        self.y_speed *= 1.1
        self.bounce_y()

    def reset(self):
        self.rect.x = self.start_x
        self.rect.y = self.start_y
        self.x_speed = self.start_speed
        self.y_speed = self.start_speed
        self.color = self.start_color
        self.bounce_y()

    def move(self, board: Board, *args):
        self.rect.x += round(self.x_speed)
        self.rect.y += round(self.y_speed)

        if self.rect.x < 0 or self.rect.x > (
            board.surface.get_width() - self.rect.width
        ):
            self.bounce_x()

        if self.rect.y < 0 or self.rect.y > (
            board.surface.get_height() - self.rect.height
        ):
            self.reset()

        timestamp = pygame.time.get_ticks()
        if timestamp - self.last_collision < FPS * 4:
            return

        for racket in args:
            if self.rect.colliderect(racket.rect):
                self.last_collision = pygame.time.get_ticks()
                if (self.rect.right < racket.rect.left + racket.rect.width // 4) or (
                    self.rect.left > racket.rect.right - racket.rect.width // 4
                ):
                    self.bounce_y_power()
                else:
                    self.bounce_y()


class Racket(Drawable):
    def __init__(
        self,
        x: int,
        y: int,
        width: int = 80,
        height: int = 20,
        color=(255, 255, 255),
        max_speed: int = 10,
    ):
        super(Racket, self).__init__(x, y, width, height, color)
        self.max_speed = max_speed
        self.surface.fill(color)

    def move(self, x: int, board: Board):
        delta = x - self.rect.x
        delta = self.max_speed if delta > self.max_speed else delta
        delta = -self.max_speed if delta < -self.max_speed else delta
        delta = 0 if (self.rect.x + delta) < 0 else delta
        delta = (
            0
            if (self.rect.x + self.width + delta) > board.surface.get_width()
            else delta
        )
        self.rect.x += delta


class Player:
    def __init__(self, racket: Racket, ball: Ball, board: Board) -> None:
        self.ball = ball
        self.racket = racket
        self.board = board

    def move(self, x: int):
        self.racket.move(x, self.board)

    def move_manual(self, x: int):
        """
        Do nothing, control is defined in derived classes
        """
        pass

    def act(self, x_diff: int, y_diff: int):
        """
        Do nothing, control is defined in derived classes
        """
        pass


class PongGame:
    def __init__(
        self, width: int, height: int, player1: Type[Player], player2: Type[Player]
    ):
        pygame.init()
        self.board = Board(width, height)
        self.fps_clock = pygame.time.Clock()
        self.ball = Ball(width // 2, height // 2)

        self.opponent_paddle = Racket(x=width // 2, y=0)
        self.oponent = player1(self.opponent_paddle, self.ball, self.board)

        self.player_paddle = Racket(x=width // 2, y=height - 20)
        self.player = player2(self.player_paddle, self.ball, self.board)

    def run(self):
        while not self.handle_events():
            self.ball.move(self.board, self.player_paddle, self.opponent_paddle)
            self.board.draw(
                self.ball,
                self.player_paddle,
                self.opponent_paddle,
            )
            self.oponent.act(
                self.oponent.racket.rect.centerx - self.ball.rect.centerx,
                self.oponent.racket.rect.centery - self.ball.rect.centery,
            )
            self.player.act(
                self.player.racket.rect.centerx - self.ball.rect.centerx,
                self.player.racket.rect.centery - self.ball.rect.centery,
            )
            self.fps_clock.tick(FPS)

    def handle_events(self):
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                return True
        keys = pygame.key.get_pressed()
        if keys[pygame.constants.K_LEFT]:
            self.player.move_manual(0)
        elif keys[pygame.constants.K_RIGHT]:
            self.player.move_manual(self.board.surface.get_width())
        return False


class NaiveOponent(Player):
    def __init__(self, racket: Racket, ball: Ball, board: Board):
        super(NaiveOponent, self).__init__(racket, ball, board)

    def act(self, x_diff: int, y_diff: int):
        x_cent = self.ball.rect.centerx
        self.move(x_cent)


class HumanPlayer(Player):
    def __init__(self, racket: Racket, ball: Ball, board: Board):
        super(HumanPlayer, self).__init__(racket, ball, board)

    def move_manual(self, x: int):
        self.move(x)


# ----------------------------------
# DO NOT MODIFY CODE ABOVE THIS LINE
# ----------------------------------
# put these near the top of the file

import numpy as np
import skfuzzy as fuzz
import skfuzzy.control as fuzzcontrol


# --- Fuzzy mode selector ---
# Choose 'mamdani' or 'tsk'
FUZZY_MODE = 'tsk'

def _reflect_1d(pos, delta, limit_min, limit_max):
    """Reflect motion 'delta' within [limit_min, limit_max] (triangle-wave)."""
    width = limit_max - limit_min
    if width <= 0:
        return limit_min, 0.0
    p = pos - limit_min
    period = 2 * width
    m = (p + delta) % period
    if m < 0:
        m += period
    if m <= width:
        return limit_min + m, 1.0
    else:
        return limit_min + (period - m), -1.0


class FuzzyPlayer(Player):
    def __init__(self, racket: Racket, ball: Ball, board: Board):
        super().__init__(racket, ball, board)

        if not hasattr(self.racket, "max_speed"):
            self.racket.max_speed = 10
        self.vmax = float(self.racket.max_speed)
        self.vgain = 1.35

        # Universes
        self.x_univ = np.arange(-400, 401, 1)     # signed error (paddle.centerx - target_x)
        self.t_univ = np.arange(0,   401, 1)      # frames-to-impact
        self.v_univ = np.arange(-self.vmax, self.vmax + 1, 1)

        # Fuzzy variables
        self.x_err = fuzzcontrol.Antecedent(self.x_univ, "x_err")
        self.t_imp = fuzzcontrol.Antecedent(self.t_univ, "t_imp")
        self.vel   = fuzzcontrol.Consequent(self.v_univ, "vel")

        # Memberships — horizontal error
        self.x_err["far_left"]  = fuzz.trapmf(self.x_univ, [-400, -400, -220,  -90])
        self.x_err["left"]      = fuzz.trimf (self.x_univ, [ -180,  -80,    0])
        self.x_err["center"]    = fuzz.trimf (self.x_univ, [  -70,    0,   70])  # wider deadband
        self.x_err["right"]     = fuzz.trimf (self.x_univ, [    0,   80,  180])
        self.x_err["far_right"] = fuzz.trapmf(self.x_univ, [   90,  220,  400, 400])

        # Memberships — urgency (smaller frames = more urgent)
        self.t_imp["near"] = fuzz.trapmf(self.t_univ, [0, 0, 6, 12])
        self.t_imp["mid"]  = fuzz.trimf (self.t_univ, [10, 20, 30])
        self.t_imp["far"]  = fuzz.trapmf(self.t_univ, [25, 40, 400, 400])

        # Memberships — velocity
        self.vel["strong_left"]  = fuzz.trapmf(self.v_univ, [-self.vmax, -self.vmax, -9, -6])
        self.vel["left"]         = fuzz.trimf (self.v_univ, [-8, -4, -1])
        self.vel["stop"]         = fuzz.trimf (self.v_univ, [-1,  0,  1])
        self.vel["right"]        = fuzz.trimf (self.v_univ, [ 1,  4,  8])
        self.vel["strong_right"] = fuzz.trapmf(self.v_univ, [ 6,  9,  self.vmax, self.vmax])
        
        # Rules (directions match sign: x_err<0 -> need +vel; x_err>0 -> need -vel)
        rules = [
            fuzzcontrol.Rule(self.x_err["far_left"],  self.vel["strong_right"]),
            fuzzcontrol.Rule(self.x_err["left"],      self.vel["right"]),
            fuzzcontrol.Rule(self.x_err["center"],    self.vel["stop"]),
            fuzzcontrol.Rule(self.x_err["right"],     self.vel["left"]),
            fuzzcontrol.Rule(self.x_err["far_right"], self.vel["strong_left"]),
            # urgency boosters
            fuzzcontrol.Rule(self.x_err["left"]  & self.t_imp["near"], self.vel["strong_right"]),
            fuzzcontrol.Rule(self.x_err["right"] & self.t_imp["near"], self.vel["strong_left"]),
            # edge-seeking nudges when almost aligned
            fuzzcontrol.Rule(self.x_err["center"] & self.t_imp["near"], self.vel["right"]),
            fuzzcontrol.Rule(self.x_err["center"] & self.t_imp["mid"],  self.vel["left"]),
        ]
        self.system = fuzzcontrol.ControlSystem(rules)

        self._edge_flip = 1  # used only when vx≈0

    # ---------- prediction ----------
    def _predict_cross_x(self) -> tuple[float, float, float]:
        """Return (x_at_paddle, frames_to_impact, vx_now)."""
        x = float(self.ball.rect.centerx)
        y = float(self.ball.rect.centery)
        vx = float(self.ball.x_speed)
        vy = float(self.ball.y_speed)
        target_y = float(self.racket.rect.top)

        # Ball not going down to the paddle yet → say 'far'
        if vy <= 0 or target_y <= y:
            return x, 999.0, vx

        dy = target_y - y
        if vy == 0:
            return x, 999.0, vx
        frames = dy / vy

        # reflect predicted x across side walls
        half_w = self.ball.rect.width / 2.0
        left_bound  = half_w
        right_bound = self.board.surface.get_width() - half_w
        x_pred, _ = _reflect_1d(x, vx * frames, left_bound, right_bound)
        return float(x_pred), float(frames), vx

    def _edge_target(self, base_x: float, vx: float, t_frames: float) -> float:
        """
        Choose edge based on vx: if ball moving right, aim right edge; left -> left edge.
        Stronger offset when impact is soon.
        """
        w = float(self.racket.width)
        # urgency-scaled offset: near -> ~45% width, mid -> ~35%, far -> small nudge
        if t_frames < 10:
            mag = 0.45
        elif t_frames < 20:
            mag = 0.35
        else:
            mag = 0.15

        if abs(vx) < 0.01:
            # if horizontal speed is tiny, alternate to stay unpredictable
            side = self._edge_flip
            self._edge_flip *= -1
        else:
            side = 1 if vx > 0 else -1

        return base_x + side * mag * w

    # ---------- TSK (Sugeno zero-order) helpers ----------
    def _tri(self, x, a, b, c):
        if x <= a or x >= c:
            return 0.0
        if x == b:
            return 1.0
        if x < b:
            return (x - a) / (b - a + 1e-9)
        return (c - x) / (c - b + 1e-9)

    def _tsk_memberships(self, err: float, t_frames: float):
        # Triangular approximations mirroring Mamdani sets
        xμ = {
            "far_left":  max(self._tri(err, -400, -400, -220), self._tri(err, -220, -90, -90)),
            "left":      self._tri(err, -180, -80, 0),
            "center":    self._tri(err, -70, 0, 70),
            "right":     self._tri(err, 0, 80, 180),
            "far_right": max(self._tri(err, 90, 220, 400), self._tri(err, 90, 90, 220)),
        }
        tμ = {
            "near": max(self._tri(t_frames, 0, 0, 6), self._tri(t_frames, 0, 6, 12)),
            "mid":  self._tri(t_frames, 10, 20, 30),
            "far":  max(self._tri(t_frames, 25, 40, 400), self._tri(t_frames, 40, 400, 400)),
        }
        return xμ, tμ

    def _tsk_infer(self, err: float, t_frames: float) -> float:
        xμ, tμ = self._tsk_memberships(err, t_frames)
        # Consequent constants (scaled to vmax-ish)
        C = {
            "strong_left":  -9.0,
            "left":         -4.0,
            "stop":          0.0,
            "right":         4.0,
            "strong_right":  9.0,
        }
        # Rules mirror Mamdani directions and urgency
        rules = []
        rules += [(xμ["far_right"], "strong_left")]
        rules += [(xμ["right"],     "left")]
        rules += [(xμ["center"],    "stop")]
        rules += [(xμ["left"],      "right")]
        rules += [(xμ["far_left"],  "strong_right")]
        # urgency boosters (near -> stronger push)
        rules += [(min(xμ["left"],  tμ["near"]), "strong_right")]
        rules += [(min(xμ["right"], tμ["near"]), "strong_left")]
        # edge-seeking nudges when almost aligned
        rules += [(min(xμ["center"], tμ["near"]), "right")]
        rules += [(min(xμ["center"], tμ["mid"]),  "left")]

        num = 0.0
        den = 0.0
        for w, label in rules:
            num += float(w) * C[label]
            den += float(w)

        # jeśli żadna reguła nie „zapali” → lekki proporcjonalny ruch w stronę celu (anty-zawieszka)
        return (-0.12 * err) if den == 0.0 else num / (den + 1e-9)

    # ---------- main ----------
    def act(self, _x_diff: int, _y_diff: int):
        x_cross, t_frames, vx = self._predict_cross_x()

        # pick target (edge-biased if soon)
        if t_frames < 22:
            target_x = self._edge_target(x_cross, vx, t_frames)
        else:
            target_x = x_cross

        # signed error (paddle.centerx - target_x)
        err = float(self.racket.rect.centerx) - float(target_x)

        # --- TSK branch first to avoid double-move ---
        if FUZZY_MODE.lower().strip() == 'tsk':
            e  = float(np.clip(err, -400, 400))
            tf = float(np.clip(t_frames, 0, 400))
            v_tsk = self._tsk_infer(e, tf)
            if not np.isfinite(v_tsk):
                v_tsk = -0.12 * e      # err = paddle.centerx - target_x → znak minus „goni” cel
            if tf > 120 and abs(e) > 5:
                v_tsk = v_tsk - 0.08 * e
            v = float(v_tsk) * self.vgain
            v = max(-self.vmax, min(self.vmax, v))  # clamp
            self.move(self.racket.rect.x + v)
            return

        # --- Mamdani (scikit-fuzzy) ---
        # new sim each frame
        sim = fuzzcontrol.ControlSystemSimulation(self.system)
        sim.input["x_err"] = float(np.clip(err, -400, 400))
        sim.input["t_imp"] = float(np.clip(t_frames, 0, 400))
        sim.compute()

        v = float(sim.output["vel"]) * self.vgain
        v = max(-self.vmax, min(self.vmax, v))  # clamp
        self.move(self.racket.rect.x + v)


if __name__ == "__main__":
    # game = PongGame(800, 400, NaiveOponent, HumanPlayer)
    game = PongGame(800, 400, NaiveOponent, FuzzyPlayer)
    game.run()
