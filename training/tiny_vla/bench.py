"""bench.py - the badge bench, the world our tiny VLA lives in (module 3, "Build the badge bench").

A camera looks straight down at a bench: four enamel badges, two trays (one striped, one dotted) and a brass
magnet that a robot moves. "Put the coral star in the striped tray" means: bring the magnet over the coral star,
switch it on, carry the star to the striped tray, switch it off.

Every number here is a whole number: positions, commands, colours and blends. There is one rounding rule,
round_div (half away from zero), and the TypeScript twin (src/specimen/tiny-vla/engine/bench.ts) does exactly
the same arithmetic, so the training run and the browser see the same world, byte for byte.

The rules (SPEC section 1):
  - The camera is 96 x 96 pixels and one world unit is one pixel; x runs right, y runs down.
  - The magnet's centre, and every badge centre, stays in [9, 86] on both axes: the reachable area.
  - A scene holds exactly four badges: two colours x two shapes. Every badge then has one neighbour of its own
    colour and one of its own shape, so the layout never gives the target away and neither word alone is enough.
  - One tick (10 Hz): (1) move by (dx, dy), each in [-4, 4], clamped to the reachable area; (2) set the magnet;
    (3) an empty magnet that is on takes the nearest badge within 5 on both axes; a magnet that is off drops
    what it holds, where it is.
  - Success: the named badge rests within 8 (x) and 6 (y) of the named tray's centre, no other badge was ever
    picked up, within 80 ticks.

Where things are, exactly. An object "at (x, y)" covers whole pixels around pixel (x, y):
  - a badge: columns x-7 .. x+7 and rows y-7 .. y+7 (its 15 x 15 sprite);
  - a tray:  columns x-14 .. x+13 and rows y-12 .. y+11 (28 x 24 has no middle pixel, so the centre sits on the
    corner between four pixels);
  - the magnet: a ring drawn around pixel (x, y).

Choices this file makes that the spec leaves open (each is the lead's to overrule):
  1. "Nearest" badge means the smallest squared distance (dx^2 + dy^2); a tie goes to the lowest index (spec).
  2. Bumps (the disturbances of SPEC section 2) are added to the command before clamping to the area; the bumped
     move is not clipped to [-4, 4], since a bump is a push from outside, not a command.
  3. A dropped badge may be picked up again: only another badge being picked ends a run early (it can never
     succeed after that), and success ends it. At tick 80 an unfinished run gets one failure class:
       never picked   - the named badge was never held;
       never released - the named badge is still held with the magnet inside the named tray's window
                        (the machine that refuses to let go);
       time           - the named badge is still held somewhere else;
       wrong tray     - the named badge rests in the other tray's window;
       missed drop    - the named badge rests anywhere else.
  4. Layouts: trays keep 1 pixel inside the frame and 3 pixels from each other; a badge keeps 1 pixel of bench
     between its sprite and any tray; the magnet starts at least 17 from every badge (so it never starts on top
     of one, and the rule is the same for all four badges, so it says nothing about which one is the target).
  5. The badge moved event (exam check 6) fires at the end of the first tick in which the magnet is within 12 on
     both axes of a target that has never been picked up. The operator moves 4 a tick, so it always sees the
     jump before it arrives.

Ruling 1 (the lead, 12-17): the operator acts within ACT = 2 of its goal on both axes, not only exactly over it.
A bump of up to 3 on top still lands inside the pickup reach (5) and the drop window (8 and 6).
"""
from dataclasses import dataclass, replace

SIZE = 96                 # the camera: 96 x 96 pixels
LO, HI = 9, 86            # the reachable area, for the magnet and for badge centres
STEP = 4                  # the largest command per axis, per tick
REACH = 5                 # an empty magnet takes a badge within 5 on both axes
ACT = 2                   # the operator switches on, or lets go, once within 2 on both axes (ruling 1)
WINDOW_X, WINDOW_Y = 8, 6 # a drop counts when the badge centre is this close to the tray centre
MAX_TICKS = 80            # 8 seconds at 10 Hz
SPACING = 17              # badge centres are at least 17 apart on one axis (sprites are 15 wide)
JUMP_TRIGGER = 12         # exam check 6: the target jumps when the magnet comes this close (both axes)

COLOURS = ("coral", "cobalt", "gold", "mint", "plum", "ink")
SHAPES = ("star", "disc", "square", "triangle")
TRAYS = ("striped", "dotted")

BADGE_HALF = 7                 # a 15 x 15 sprite reaches 7 pixels each side of its centre
TRAY_LEFT, TRAY_RIGHT = 14, 13 # a 28-wide tray: 14 columns left of its centre, 13 right (and the centre column)
TRAY_UP, TRAY_DOWN = 12, 11    # a 24-tall tray
TRAY_X = (15, 81)              # tray centres keep the whole tray 1 pixel inside the frame
TRAY_Y = (13, 83)
TRAY_GAP = 3                   # pixels of bench between the two trays
BADGE_TRAY_GAP = 1             # pixels of bench between a badge sprite and a tray, at the start
PLACE_TRIES = 60               # random spots tried for one object before the layout starts again
LAYOUT_TRIES = 500

# How a run ends. RUNNING means it has not ended yet.
RUNNING, SUCCESS, WRONG_BADGE, WRONG_TRAY, NEVER_PICKED, NEVER_RELEASED, MISSED_DROP, TIME = range(8)
OUTCOMES = ("running", "success", "wrong badge", "wrong tray", "never picked", "never released",
            "missed drop", "time")


def round_div(a, b):
    """a / b rounded to a whole number, halves away from zero: the world's only rounding rule.

    Python's own round() sends halves to the even neighbour and // rounds down; JavaScript's Math.round sends
    halves up. Neither agrees with the other on negative halves, so both versions use this.
    """
    q = (2 * abs(a) + abs(b)) // (2 * abs(b))
    return q if (a >= 0) == (b > 0) else -q


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def kind(colour, shape):
    """One number per badge kind: 6 colours x 4 shapes = 24 kinds, numbered colour-major."""
    return colour * len(SHAPES) + shape


def kind_name(k):
    return f"{COLOURS[k // len(SHAPES)]} {SHAPES[k % len(SHAPES)]}"


# --- what a scene is --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Layout:
    """A scene before the first tick: four badges, two trays and where the magnet starts."""
    kinds: tuple      # 4 kind numbers, badge 0..3
    badges: tuple     # 4 (x, y) centres
    trays: tuple      # 2 (x, y) centres: tray 0 is striped, tray 1 is dotted
    magnet: tuple     # (x, y)


@dataclass(frozen=True)
class Order:
    """What the words ask for: badge index, tray index, and which sentence template says it (words.py)."""
    badge: int
    tray: int
    template: int = 0


@dataclass(frozen=True)
class Jump:
    """Exam check 6: when the magnet comes within JUMP_TRIGGER of the target, the target jumps to `to`."""
    to: tuple


@dataclass(frozen=True)
class Episode:
    """One exam (or validation) item: a layout, one order (two for the swap check), and any mid-task event.

    `odd` is the index of the odd badge in checks 2 and 3 (the unseen kind, or the badge in the unseen corner),
    otherwise -1. `control` is, for checks 2 and 3, a second order that names another badge: run it to see how
    often a policy goes for the odd badge anyway.
    """
    layout: Layout
    orders: tuple
    event: Jump = None
    odd: int = -1
    control: Order = None
    check: str = ""
    index: int = 0


@dataclass(frozen=True)
class State:
    """Everything the bench knows at one moment. The camera shows all of it except `picked` and `tick`.

    `picked` is a bit mask of every badge ever picked up (bookkeeping for the outcome); `lamp` is the countdown
    lamp of the release experiment (SPEC section 8): -1 when there is no lamp, else how many pips are lit.
    """
    kinds: tuple
    badges: tuple
    trays: tuple
    magnet: tuple
    on: int = 0
    held: int = -1
    picked: int = 0
    tick: int = 0
    lamp: int = -1


def start(layout, lamp=-1):
    """The state before the first tick: magnet off and empty."""
    return State(layout.kinds, layout.badges, layout.trays, layout.magnet, lamp=lamp)


# --- one tick -----------------------------------------------------------------------------------------------------------

def nearest_within(badges, x, y):
    """The badge an empty magnet at (x, y) would take: within REACH on both axes, nearest, lowest index on a tie."""
    best, best_d = -1, None
    for k, (bx, by) in enumerate(badges):
        if abs(bx - x) <= REACH and abs(by - y) <= REACH:
            d = (bx - x) ** 2 + (by - y) ** 2
            if best_d is None or d < best_d:
                best, best_d = k, d
    return best


def tick(s, command, bump=(0, 0)):
    """One tick at 10 Hz, in the spec's order: move, set the magnet, then take or drop. Returns a new state.

    command is (dx, dy, magnet): dx and dy are clamped to [-4, 4], and the magnet is on when its value is above 0.
    bump is the disturbance of a demonstration (SPEC section 2): it is added to the move, so the label can stay
    clean while the recorded path wanders and recovers.
    """
    dx, dy, magnet = command
    x = clamp(s.magnet[0] + clamp(dx, -STEP, STEP) + bump[0], LO, HI)
    y = clamp(s.magnet[1] + clamp(dy, -STEP, STEP) + bump[1], LO, HI)
    badges, held, picked = list(s.badges), s.held, s.picked
    if held >= 0:
        badges[held] = (x, y)             # (1) a held badge rides with the magnet
    on = 1 if magnet > 0 else 0           # (2)
    if on and held < 0:                   # (3) take the nearest badge in reach; it snaps to the magnet
        k = nearest_within(badges, x, y)
        if k >= 0:
            held, badges[k], picked = k, (x, y), picked | (1 << k)
    elif not on and held >= 0:            # (3) or drop it, where it is
        held = -1
    return replace(s, badges=tuple(badges), magnet=(x, y), on=on, held=held, picked=picked, tick=s.tick + 1)


def in_window(badge, tray):
    """Is a badge centre close enough to a tray centre to count as dropped in it?"""
    return abs(badge[0] - tray[0]) <= WINDOW_X and abs(badge[1] - tray[1]) <= WINDOW_Y


def outcome(s, order):
    """How the run stands after a tick: RUNNING, SUCCESS, or the failure class that ended it."""
    t = order.badge
    if s.picked & ~(1 << t):
        return WRONG_BADGE                # another badge was picked up: this run can never succeed
    resting = s.held != t
    if resting and (s.picked >> t) & 1 and in_window(s.badges[t], s.trays[order.tray]):
        return SUCCESS
    if s.tick < MAX_TICKS:
        return RUNNING
    if not (s.picked >> t) & 1:
        return NEVER_PICKED
    if not resting:
        return NEVER_RELEASED if in_window(s.magnet, s.trays[order.tray]) else TIME
    return WRONG_TRAY if in_window(s.badges[t], s.trays[1 - order.tray]) else MISSED_DROP


def apply_event(s, event, order):
    """Exam check 6: if the magnet is near a target that was never picked up, the target jumps. Returns
    (new state, whether it fired). Called once at the end of every tick until it fires."""
    t = order.badge
    bx, by = s.badges[t]
    if (s.picked >> t) & 1 or abs(s.magnet[0] - bx) > JUMP_TRIGGER or abs(s.magnet[1] - by) > JUMP_TRIGGER:
        return s, False
    badges = list(s.badges)
    badges[t] = tuple(event.to)
    return replace(s, badges=tuple(badges)), True


# --- the straight-line move (the operator's, and the layout sampler's path check) ---------------------------------------

def step_toward(x, y, gx, gy):
    """One straight-line step from (x, y) towards (gx, gy): the longer axis moves up to 4, the other in proportion.

    The proportional step is round_div(e * s, m), with m the longer remaining distance and s = min(4, m); on the
    longer axis that is exactly +-s, so a goal within 4 is reached in one step.
    """
    ex, ey = gx - x, gy - y
    m = max(abs(ex), abs(ey))
    if m == 0:
        return 0, 0
    s = min(STEP, m)
    return round_div(ex * s, m), round_div(ey * s, m)


def carry_path(x, y, gx, gy):
    """Every position the magnet passes, after (x, y), on its straight-line way to (gx, gy)."""
    points = []
    while (x, y) != (gx, gy):
        dx, dy = step_toward(x, y, gx, gy)
        x, y = x + dx, y + dy
        points.append((x, y))
    return points


# --- layouts ------------------------------------------------------------------------------------------------------------

def tray_rect(t):
    """The pixels a tray covers, as an inclusive rectangle (x0, y0, x1, y1)."""
    return (t[0] - TRAY_LEFT, t[1] - TRAY_UP, t[0] + TRAY_RIGHT, t[1] + TRAY_DOWN)


def badge_rect(b, pad=0):
    return (b[0] - BADGE_HALF - pad, b[1] - BADGE_HALF - pad, b[0] + BADGE_HALF + pad, b[1] + BADGE_HALF + pad)


def grow(r, pad):
    return (r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad)


def overlaps(r, q):
    return r[0] <= q[2] and q[0] <= r[2] and r[1] <= q[3] and q[1] <= r[3]


def inside(p, r):
    return r is not None and r[0] <= p[0] <= r[2] and r[1] <= p[1] <= r[3]


def apart(p, q, d=SPACING):
    """At least d apart on one axis (the badge spacing rule)."""
    return abs(p[0] - q[0]) >= d or abs(p[1] - q[1]) >= d


def place(rng, x_lo, x_hi, y_lo, y_hi, ok):
    """Try random spots until ok(spot); None after PLACE_TRIES. Always draws x, then y."""
    for _ in range(PLACE_TRIES):
        p = (x_lo + rng.below(x_hi - x_lo + 1), y_lo + rng.below(y_hi - y_lo + 1))
        if ok(p):
            return p
    return None


def paths_clear(badges, trays, keep_out):
    """Can every badge be carried to every tray in a straight line without its centre entering keep_out?

    Asked for all 4 x 2 orders at once, never just the one in play: a rule about the target alone would make some
    orders less likely for some layouts, and the layout would start to predict the order.
    """
    for b in badges:
        for t in trays:
            if any(inside(p, keep_out) for p in carry_path(b[0], b[1], t[0], t[1])):
                return False
    return True


def sample_layout(rng, pairs, keep_out=None, inside_badge=-1):
    """A random scene: one allowed colour-shape pair, two trays, four badges and the magnet's start.

    pairs:        the allowed (colour1, colour2, shape1, shape2) quadruples (splits.py decides which).
    keep_out:     a rectangle (x0, y0, x1, y1) that no badge centre, tray pixel or magnet start may touch, and that
                  no badge may be carried through; None allows the whole bench.
    inside_badge: exam check 3 puts this one badge's centre inside keep_out (the others stay out); -1 for none.

    The four kinds are shuffled, so a badge's index says nothing about its colour or shape, and trays, badges and
    the magnet are drawn in that order by rejection. Every draw comes from rng.below, so the TypeScript twin, fed
    the same generator, makes the same scene.
    """
    for _ in range(LAYOUT_TRIES):
        c1, c2, s1, s2 = pairs[rng.below(len(pairs))]
        kinds = [kind(c1, s1), kind(c1, s2), kind(c2, s1), kind(c2, s2)]
        for i in range(3, 0, -1):                       # Fisher-Yates
            j = rng.below(i + 1)
            kinds[i], kinds[j] = kinds[j], kinds[i]

        trays = []
        for _ in range(2):
            def tray_ok(t):
                r = tray_rect(t)
                return (not any(overlaps(grow(r, TRAY_GAP), tray_rect(u)) for u in trays)
                        and not (keep_out is not None and overlaps(r, keep_out)))
            t = place(rng, TRAY_X[0], TRAY_X[1], TRAY_Y[0], TRAY_Y[1], tray_ok)
            if t is None:
                break
            trays.append(t)
        if len(trays) < 2:
            continue

        badges = []
        for k in range(4):
            def badge_ok(b, k=k):
                if any(overlaps(badge_rect(b, BADGE_TRAY_GAP), tray_rect(t)) for t in trays):
                    return False
                if not all(apart(b, c) for c in badges):
                    return False
                return inside(b, keep_out) if k == inside_badge else not inside(b, keep_out)
            if k == inside_badge:
                b = place(rng, max(LO, keep_out[0]), min(HI, keep_out[2]), max(LO, keep_out[1]),
                          min(HI, keep_out[3]), badge_ok)
            else:
                b = place(rng, LO, HI, LO, HI, badge_ok)
            if b is None:
                break
            badges.append(b)
        if len(badges) < 4:
            continue

        magnet = place(rng, LO, HI, LO, HI,
                       lambda m: not inside(m, keep_out) and all(apart(m, b) for b in badges))
        if magnet is None:
            continue
        if keep_out is not None and inside_badge < 0 and not paths_clear(badges, trays, keep_out):
            continue
        return Layout(tuple(kinds), tuple(badges), tuple(trays), magnet)
    raise RuntimeError("sample_layout: no layout found; the rules leave no room")


# --- compact states: what the manifests store and the renderers draw -------------------------------------------------

# One state as 21 small integers: kinds[4], badge x[4], badge y[4], tray x[2], tray y[2], magnet x, magnet y,
# magnet on, held badge (-1 for none), lamp (-1 for none).
RECORD = 21
K, BX, BY, TX, TY, MX, MY, ON, HELD, LAMP = 0, 4, 8, 12, 14, 16, 17, 18, 19, 20


def to_record(s):
    return (list(s.kinds) + [b[0] for b in s.badges] + [b[1] for b in s.badges]
            + [t[0] for t in s.trays] + [t[1] for t in s.trays]
            + [s.magnet[0], s.magnet[1], s.on, s.held, s.lamp])


def from_record(r, picked=0, tick=0):
    r = [int(v) for v in r]
    return State(tuple(r[K:K + 4]), tuple(zip(r[BX:BX + 4], r[BY:BY + 4])), tuple(zip(r[TX:TX + 2], r[TY:TY + 2])),
                 (r[MX], r[MY]), r[ON], r[HELD], picked, tick, r[LAMP])


def scaled_state(s):
    """The robot state token's three numbers in [-1, 1]: x and y over the reachable area, magnet off -1 / on +1."""
    return ((2 * s.magnet[0] - LO - HI) / (HI - LO), (2 * s.magnet[1] - LO - HI) / (HI - LO), 2.0 * s.on - 1.0)


# --- many runs at once: what a policy is scored on -------------------------------------------------------------------

class BatchBench:
    """n runs side by side, for scoring a policy: reset(episodes), then observe() and step(commands) until all done.

    observe() returns the camera image, the words and the scaled robot state of every run (finished runs keep
    showing their last frame). step() takes int8 commands [n, 3] (dx, dy, magnet 0/1), already rounded; it clamps
    dx and dy to [-4, 4]. After each step, `done`, `outcome` (an OUTCOMES index), `ticks` and `first_pick` (the
    first badge each run picked up, -1 for none) say how every run stands.
    """

    def reset(self, episodes, which=0, lamp=-1):
        """Start every episode with its order `which` (0, or 1 for the second order of the swap check;
        "control" for the odd-badge control order of checks 2 and 3)."""
        import numpy as np
        from . import words

        self.episodes = list(episodes)
        self.orders = [e.control if which == "control" else e.orders[which] for e in self.episodes]
        self.events = [e.event for e in self.episodes]
        self.states = [start(e.layout, lamp) for e in self.episodes]
        n = len(self.states)
        self.words = np.array([words.encode(words.sentence(e.layout.kinds[o.badge], o.tray, o.template))
                               for e, o in zip(self.episodes, self.orders)], dtype=np.int64).reshape(n, words.MAX_WORDS)
        self.done = np.zeros(n, dtype=bool)
        self.outcome = np.zeros(n, dtype=np.int8)
        self.ticks = np.zeros(n, dtype=np.int16)
        self.first_pick = np.full(n, -1, dtype=np.int8)
        return self.observe()

    def observe(self):
        import numpy as np
        from .render import render_batch

        records = np.array([to_record(s) for s in self.states], dtype=np.int16).reshape(-1, RECORD)
        state = np.array([scaled_state(s) for s in self.states], dtype=np.float32).reshape(-1, 3)
        return dict(image=render_batch(records), words=self.words.copy(), state=state)

    def step(self, commands):
        for i, s in enumerate(self.states):
            if self.done[i]:
                continue
            c = commands[i]
            s = tick(s, (int(c[0]), int(c[1]), int(c[2])))
            if self.first_pick[i] < 0 and s.held >= 0:
                self.first_pick[i] = s.held
            if self.events[i] is not None:
                s, fired = apply_event(s, self.events[i], self.orders[i])
                if fired:
                    self.events[i] = None
            self.states[i] = s
            o = outcome(s, self.orders[i])
            self.ticks[i] = s.tick
            if o != RUNNING:
                self.done[i], self.outcome[i] = True, o
        return self.observe()
