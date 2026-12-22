import pygame

pygame.init()
screen = pygame.display.set_mode((800, 400))
clock = pygame.time.Clock()

WALL = pygame.Rect(500, 100, 10, 200)  # 10 px thick
HALF = 3               # projectile half size (6x6)
SPEED = 2000.0         # px/s
RESTITUTION = 1.0      # bounce factor
SLOW = 0.05            # slow motion, display only

MODES = {pygame.K_1: (60, False), pygame.K_2: (240, False), pygame.K_3: (60, True)}


def sweep(x, y, vx, vy, wall, dt):
    """Swept AABB: return (time of impact, axis) or None."""
    enter, leave = [], []
    for p, v, lo, hi in ((x, vx, wall.left - HALF, wall.right + HALF),
                         (y, vy, wall.top - HALF, wall.bottom + HALF)):
        if v == 0:
            if not lo < p < hi:
                return None
            enter.append(float("-inf"))
            leave.append(float("inf"))
        else:
            t1, t2 = (lo - p) / v, (hi - p) / v
            enter.append(min(t1, t2))
            leave.append(max(t1, t2))
    t = max(enter)
    if t > min(leave) or t < 0 or t > dt:
        return None
    return t, enter.index(t)  # axis: 0 = x, 1 = y


def step_discrete(x, y, vx, vy, dt):
    x, y = x + vx * dt, y + vy * dt
    if pygame.FRect(x - HALF, y - HALF, 2 * HALF, 2 * HALF).colliderect(WALL):
        vx = -vx * RESTITUTION
    return x, y, vx, vy


def step_ccd(x, y, vx, vy, dt, contacts):
    remaining = dt
    for _ in range(4):  # allow several hits in one step
        hit = sweep(x, y, vx, vy, WALL, remaining)
        if hit is None:
            return x + vx * remaining, y + vy * remaining, vx, vy
        t, axis = hit
        x, y = x + vx * t, y + vy * t  # move to the contact moment
        contacts.append((x, y))
        if axis == 0:
            vx = -vx * RESTITUTION
        else:
            vy = -vy * RESTITUTION
        remaining -= t  # simulate the rest of the step
    return x, y, vx, vy


def reset():
    return 120.0, 200.0, SPEED, 0.0, [], []


def draw_box(pos, color, width=0):
    pygame.draw.rect(screen, color, (pos[0] - HALF, pos[1] - HALF, 2 * HALF, 2 * HALF), width)


x, y, vx, vy, trail, contacts = reset()
hz, ccd = MODES[pygame.K_1]
acc = 0.0
running = True

while running:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            running = False
        if e.type == pygame.KEYDOWN and e.key in MODES:
            hz, ccd = MODES[e.key]
            x, y, vx, vy, trail, contacts = reset()
            acc = 0.0

    dt = 1 / hz
    acc += clock.tick(60) / 1000 * SLOW
    while acc >= dt:  # fixed timestep
        if ccd:
            x, y, vx, vy = step_ccd(x, y, vx, vy, dt, contacts)
        else:
            x, y, vx, vy = step_discrete(x, y, vx, vy, dt)
        trail.append((x, y))
        acc -= dt

    screen.fill((20, 20, 20))
    pygame.draw.rect(screen, (200, 200, 200), WALL)
    for p in trail[-200:]:
        draw_box(p, (90, 90, 90), 1)
    for p in contacts:
        draw_box(p, (255, 220, 0))  # CCD contact point
    draw_box((x, y), (255, 80, 80))
    name = "CCD" if ccd else "discrete"
    pygame.display.set_caption(f"{hz} Hz {name}   (keys: 1, 2, 3)")
    pygame.display.flip()

pygame.quit()