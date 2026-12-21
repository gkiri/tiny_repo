"""demonstrator.py - the operator: the scripted expert whose demonstrations the model copies (module 4).

The operator is a pure function of what the camera and the robot show, plus the order: given the same state it
always does the same thing, and it never looks at a clock or at the past. It moves in straight lines
(bench.step_toward), switches the magnet on once it is within 2 of the named badge on both axes (bench.ACT), and
lets go the moment it is within 2 of the named tray's centre. Then it stays still, magnet off.

Why within 2 and not exactly over it (ruling 1): with a bump every tick, an operator that waits to be exactly
centred hovers. At level 3 only 37.2% of the demonstrations finished in 80 ticks
(1,000 runs; content/courses/tiny-vla/facts/make_facts.py owns the number). Within 2, plus a bump of at most 3,
still lands inside the pickup reach (5) and the drop window (8 and 6), so every demonstration can finish, and the
bumps near the goal stay in: the small corrections there are worth learning.

The label for a frame is a chunk of 8 commands: what the operator would do from this exact state in a noise-free
copy of the bench (SPEC section 2). The model learns to plan 8 moves; it carries out some, then looks again.
Once the copy has finished the job the rest of the chunk is "still, off", so every chunk is complete. The chunk
never looks at the clock either: a frame at tick 78 gets the same 8 commands as the same frame at tick 3.

Demonstrations add disturbances: each one draws a level n in {0, 1, 2, 3}, and every tick the executed move gets a
whole-number bump in [-n, n] on each axis. The labels stay clean, so the data shows the operator wandering off and
coming back: recoveries.

Run `python -m training.tiny_vla.demonstrator --oracle` for the oracle run: the operator on every exam check.
"""
from .bench import (ACT, MAX_TICKS, RUNNING, OUTCOMES, in_window, outcome, start, step_toward, tick, apply_event)

CHUNK = 8
STILL_OFF = (0, 0, 0)


def near(p, q):
    """Within ACT (2) of each other on both axes: close enough for the operator to act."""
    return abs(p[0] - q[0]) <= ACT and abs(p[1] - q[1]) <= ACT


def command(s, order):
    """The operator's next command (dx, dy, magnet 0/1) from state s, for this order."""
    target_x, target_y = s.trays[order.tray]
    if s.held == order.badge:
        if near(s.magnet, (target_x, target_y)):
            return STILL_OFF                                  # over the tray: open at once
        dx, dy = step_toward(s.magnet[0], s.magnet[1], target_x, target_y)
        return dx, dy, 1
    if s.held >= 0:
        return STILL_OFF                                      # holding another badge (never in the data): let go
    badge = s.badges[order.badge]
    if in_window(badge, s.trays[order.tray]):
        return STILL_OFF                                      # done: stay still, magnet off
    if near(s.magnet, badge):
        return 0, 0, 1                                        # over the named badge: switch on
    dx, dy = step_toward(s.magnet[0], s.magnet[1], badge[0], badge[1])
    return dx, dy, 0


def chunk(s, order, length=CHUNK):
    """The label: the operator's next `length` commands from s, in a noise-free copy of the bench.

    After the copy has dropped the badge in the tray the operator itself says "still, off", which is the padding.
    """
    out = []
    for _ in range(length):
        c = command(s, order)
        out.append(c)
        s = tick(s, c)
    return out


def bump(rng, level):
    """One disturbance: a whole number in [-level, level] on each axis (no draw at level 0)."""
    if level == 0:
        return 0, 0
    return rng.below(2 * level + 1) - level, rng.below(2 * level + 1) - level


def demonstrate(layout, order, level, rng):
    """One demonstration: the operator runs the order with disturbances of this level, for at most 80 ticks.

    Returns (states, commands, outcome): states[t] is what the camera saw before tick t, commands[t] what the
    operator did (the first slot of that frame's label). It ends at success or at tick 80.
    """
    s = start(layout)
    states, commands = [], []
    result = RUNNING
    while result == RUNNING:
        c = command(s, order)
        states.append(s)
        commands.append(c)
        s = tick(s, c, bump(rng, level))
        result = outcome(s, order)
    return states, commands, result


def run(episode, which=0, policy=None):
    """Run one exam episode with the operator (or any policy(state, order) -> command); returns (outcome, state)."""
    order = episode.control if which == "control" else episode.orders[which]
    policy = policy or command
    s, event, result = start(episode.layout), episode.event, RUNNING
    while result == RUNNING:
        s = tick(s, policy(s, order))
        if event is not None:
            s, fired = apply_event(s, event, order)
            if fired:
                event = None
        result = outcome(s, order)
    return result, s


def jumped_before_pickup(episode):
    """Check 6, with the operator: did the target jump before the magnet got to it?"""
    order, s = episode.orders[0], start(episode.layout)
    while not (s.picked >> order.badge) & 1 and s.tick < MAX_TICKS:
        s = tick(s, command(s, order))
        if (s.picked >> order.badge) & 1:
            return False
        s, fired = apply_event(s, episode.event, order)
        if fired:
            return True
    return False


def wilson(k, n, z=1.959964):
    """The 95% Wilson interval for k successes in n trials, as (low, high)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def oracle(print_report=True):
    """The operator on every exam check (SPEC section 9, run 1: at least 99.5% on each), with failure classes."""
    from collections import Counter
    from .data import exam_layouts

    report = {}
    for check in ("1", "2", "3", "4", "5", "6"):
        episodes = exam_layouts(check)
        fails, wins = Counter(), 0
        for e in episodes:
            results = [run(e, w)[0] for w in range(len(e.orders))]
            if all(r == 1 for r in results):
                wins += 1
            for r in results:
                if r != 1:
                    fails[OUTCOMES[r]] += 1
        lo, hi = wilson(wins, len(episodes))
        report[check] = dict(n=len(episodes), success=wins, rate=wins / len(episodes), wilson=(lo, hi),
                             failures=dict(fails))
    report["6"]["jumps_fired"] = sum(1 for e in exam_layouts("6") if jumped_before_pickup(e))
    for check in ("2", "3"):
        episodes = exam_layouts(check)
        odd = sum(1 for e in episodes if run(e, "control")[1].picked >> e.odd & 1)
        report[f"odd{check}"] = dict(n=len(episodes), went_for_odd=odd)
    if print_report:
        for k, v in report.items():
            if "rate" in v:
                print(f"check {k}: {v['success']}/{v['n']} = {100 * v['rate']:.1f}% "
                      f"(95% Wilson {100 * v['wilson'][0]:.1f}-{100 * v['wilson'][1]:.1f}) failures {v['failures']}"
                      + (f", jumps fired before pickup {v['jumps_fired']}/{v['n']}" if "jumps_fired" in v else ""))
            else:
                print(f"check {k[3:]} control (order names another badge): went for the odd badge "
                      f"{v['went_for_odd']}/{v['n']}")
    return report


if __name__ == "__main__":
    import sys
    if "--oracle" in sys.argv:
        oracle()
