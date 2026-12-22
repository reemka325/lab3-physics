"""2D AABB physics: discrete vs multi-rate vs CCD.

Run:        python scene.py
Benchmark:  python scene.py --bench
Keys:       1 discrete, 2 multi-rate, 3 CCD, S slow motion, R reset
"""
import sys
import time

import pygame

# ---- parameters (easy to change during the defense) ----
NORMAL_HZ = 60          # physics rate of normal objects
FAST_HZ = 240           # physics rate of projectiles in multi-rate mode
SPEED = 2000.0          # projectile speed, px/s
RESTITUTION = 0.8       # bounce factor for projectiles
GRAVITY = 900.0         # px/s^2, normal objects only
ITERATIONS = 20         # solver iterations (stack stability)
FRICTION = 0.5          # friction between normal boxes

WIDTH, HEIGHT = 800, 500
MODES = {1: "discrete", 2: "multi-rate", 3: "CCD"}


class Box:
    def __init__(self, x, y, w, h, vx=0.0, vy=0.0, mass=0.0):
        self.x, self.y = x, y                  # center
        self.hw, self.hh = w / 2, h / 2        # half sizes
        self.vx, self.vy = vx, vy
        self.inv_mass = 1.0 / mass if mass else 0.0   # 0 = static


def make_scene():
    statics = [
        Box(505, 100, 10, 140),                 # thin wall, 10 px
        Box(400, HEIGHT + 40, WIDTH + 200, 100),  # floor (top = 490)
        Box(-50, 250, 100, 700),                # left border
        Box(WIDTH + 50, 250, 100, 700),         # right border
        Box(400, -50, 1000, 100),               # ceiling
        Box(170, 430, 10, 120),                 # divider protecting the stack
    ]
    for x, y in ((250, 300), (400, 250), (550, 300), (700, 220)):
        statics.append(Box(x, y, 40, 40))       # obstacles, 2x normal size

    normals = [Box(100, 480 - 20 * i, 20, 20, mass=1) for i in range(5)]  # stack
    for i in range(15):                         # loose boxes
        normals.append(Box(230 + 35 * i, 330 + 40 * (i % 3), 20, 20,
                           vx=60.0 if i % 2 else -60.0, mass=1))

    fast = [
        Box(120, 100, 6, 6, vx=SPEED, mass=0.2),    # tunneling test
        Box(300, 200, 6, 6, vx=SPEED, mass=0.2),
        Box(780, 420, 6, 6, vx=-SPEED, mass=0.2),
    ]
    return statics, normals, fast


def overlap(a, b):
    """Return (nx, ny, depth) with the normal pointing from a to b, or None."""
    dx, dy = b.x - a.x, b.y - a.y
    ox = a.hw + b.hw - abs(dx)
    oy = a.hh + b.hh - abs(dy)
    if ox <= 0 or oy <= 0:
        return None
    if ox < oy:
        return (1.0 if dx >= 0 else -1.0), 0.0, ox
    return 0.0, (1.0 if dy >= 0 else -1.0), oy


def apply_impulse(a, b, nx, ny, j):
    a.vx -= j * nx * a.inv_mass
    a.vy -= j * ny * a.inv_mass
    b.vx += j * nx * b.inv_mass
    b.vy += j * ny * b.inv_mass


def normal_speed(a, b, nx, ny):
    return (b.vx - a.vx) * nx + (b.vy - a.vy) * ny


def step_normals(statics, normals, dt):
    """Gravity + sequential impulses + position correction."""
    for b in normals:
        b.vy += GRAVITY * dt

    contacts = []
    for i, a in enumerate(normals):
        for b in normals[i + 1:] + statics:
            hit = overlap(a, b)
            if hit:
                nx, ny, _ = hit
                vn = normal_speed(a, b, nx, ny)
                bounce = -0.3 * vn if vn < -60 else 0.0   # no bounce when resting
                contacts.append([a, b, nx, ny, bounce, 0.0, 0.0])

    for _ in range(ITERATIONS):
        for c in contacts:
            a, b, nx, ny, bounce, total, friction = c
            j = (bounce - normal_speed(a, b, nx, ny)) / (a.inv_mass + b.inv_mass)
            new_total = max(total + j, 0.0)               # contacts only push
            apply_impulse(a, b, nx, ny, new_total - total)
            c[5] = new_total
            tx, ty = -ny, nx                              # friction (tangent)
            jt = -normal_speed(a, b, tx, ty) / (a.inv_mass + b.inv_mass)
            limit = FRICTION * new_total
            new_friction = max(-limit, min(friction + jt, limit))
            apply_impulse(a, b, tx, ty, new_friction - friction)
            c[6] = new_friction

    for b in normals:
        b.x += b.vx * dt
        b.y += b.vy * dt

    for a, b, *_ in contacts:                             # remove penetration
        hit = overlap(a, b)
        if hit:
            nx, ny, depth = hit
            corr = max(depth - 0.1, 0.0) * 0.4 / (a.inv_mass + b.inv_mass)
            a.x -= corr * nx * a.inv_mass
            a.y -= corr * ny * a.inv_mass
            b.x += corr * nx * b.inv_mass
            b.y += corr * ny * b.inv_mass


def collide(p, b, nx, ny):
    """Impulse between projectile p and box b (normal from p to b)."""
    vn = normal_speed(p, b, nx, ny)
    if vn < 0:
        j = -(1 + RESTITUTION) * vn / (p.inv_mass + b.inv_mass)
        apply_impulse(p, b, nx, ny, j)


def resolve_overlaps(p, boxes):
    for b in boxes:
        hit = overlap(p, b)
        if hit:
            nx, ny, depth = hit
            collide(p, b, nx, ny)
            p.x -= nx * depth
            p.y -= ny * depth


def step_fast_discrete(p, boxes, dt):
    p.x += p.vx * dt
    p.y += p.vy * dt
    resolve_overlaps(p, boxes)


def time_of_impact(p, b, dt):
    """Swept AABB: return (t, axis) of the first contact inside dt, or None."""
    enter, leave = [], []
    for pos, vel, center, half in ((p.x, p.vx, b.x, p.hw + b.hw),
                                   (p.y, p.vy, b.y, p.hh + b.hh)):
        lo, hi = center - half, center + half
        if vel == 0:
            if not lo < pos < hi:
                return None
            enter.append(float("-inf"))
            leave.append(float("inf"))
        else:
            t1, t2 = (lo - pos) / vel, (hi - pos) / vel
            enter.append(min(t1, t2))
            leave.append(max(t1, t2))
    t = max(enter)
    if t >= min(leave) or t < -1e-9 or t > dt:
        return None
    return max(t, 0.0), enter.index(t)


def step_fast_ccd(p, boxes, dt):
    resolve_overlaps(p, boxes)          # a box may have moved into p
    remaining = dt
    for _ in range(4):                  # several hits in one step
        first = None
        for b in boxes:
            hit = time_of_impact(p, b, remaining)
            if hit and (first is None or hit[0] < first[0]):
                first = (hit[0], hit[1], b)
        if first is None:
            p.x += p.vx * remaining
            p.y += p.vy * remaining
            return
        t, axis, b = first
        p.x += p.vx * t                 # move to the contact moment
        p.y += p.vy * t
        if axis == 0:
            collide(p, b, 1.0 if b.x > p.x else -1.0, 0.0)
        else:
            collide(p, b, 0.0, 1.0 if b.y > p.y else -1.0)
        remaining -= t


class Simulation:
    def __init__(self, mode):
        self.mode = mode
        self.statics, self.normals, self.fast = make_scene()
        self.ratio = FAST_HZ // NORMAL_HZ if mode == 2 else 1
        self.dt = 1.0 / (NORMAL_HZ * self.ratio)   # smallest step
        self.tick = 0
        self.fast_steps = 0

    def step(self):
        if self.tick % self.ratio == 0:            # normal set
            step_normals(self.statics, self.normals, self.dt * self.ratio)
        boxes = self.statics + self.normals        # fast set
        for p in self.fast:
            if self.mode == 3:
                step_fast_ccd(p, boxes, self.dt)
            else:
                step_fast_discrete(p, boxes, self.dt)
        self.fast_steps += 1
        self.tick += 1


def test_shot(mode):
    """One projectile against the thin wall. True if it tunneled."""
    sim = Simulation(mode)
    sim.normals, sim.fast = [], sim.fast[:1]
    for _ in range(int(0.25 / sim.dt)):
        sim.step()
    return sim.fast[0].x > 510


def benchmark():
    print(f"{'mode':12}{'ms/frame':>10}{'fast steps/frame':>18}"
          f"{'deterministic':>15}{'tunneling':>11}{'stack drift px':>16}")
    for mode, name in MODES.items():
        results = []
        for _ in range(2):                          # two identical runs
            sim = Simulation(mode)
            frames = 600                            # 10 s at 60 FPS
            start = time.perf_counter()
            for _ in range(frames * sim.ratio * NORMAL_HZ // 60):
                sim.step()
            ms = (time.perf_counter() - start) * 1000 / frames
            state = [(b.x, b.y, b.vx, b.vy) for b in sim.normals + sim.fast]
            results.append(state)
        drift = max(abs(b.x - 100) for b in sim.normals[:5])
        print(f"{name:12}{ms:10.3f}{sim.fast_steps / frames:18.1f}"
              f"{str(results[0] == results[1]):>15}"
              f"{str(test_shot(mode)):>11}{drift:16.2f}")


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    keys = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3}
    mode, slow = 1, True
    sim, acc, ms = Simulation(mode), 0.0, 0.0
    clock.tick()
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_s:
                    slow = not slow
                if e.key in keys or e.key == pygame.K_r:
                    mode = keys.get(e.key, mode)
                    sim, acc = Simulation(mode), 0.0

        frame = min(clock.tick(60) / 1000, 0.05)
        acc += frame * (0.05 if slow else 1.0)
        start, steps = time.perf_counter(), 0
        while acc >= sim.dt:                        # accumulator
            sim.step()
            acc -= sim.dt
            steps += 1
        if steps:
            ms = (time.perf_counter() - start) * 1000

        screen.fill((20, 20, 20))
        for boxes, color in ((sim.statics, (170, 170, 170)),
                             (sim.normals, (80, 160, 255)),
                             (sim.fast, (255, 80, 80))):
            for b in boxes:
                pygame.draw.rect(screen, color,
                                 (b.x - b.hw, b.y - b.hh, 2 * b.hw, 2 * b.hh))
        text = (f"{MODES[mode]} | physics {ms:.2f} ms | steps this frame {steps}"
                f" | slow {'on' if slow else 'off'} (S) | 1 2 3, R")
        screen.blit(font.render(text, True, (255, 255, 0)), (10, 8))
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    benchmark() if "--bench" in sys.argv else main()
