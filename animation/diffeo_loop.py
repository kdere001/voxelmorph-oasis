"""A 17-second looping figure: one field used as a plain displacement, then as a velocity,
on the same row of points.

Plain: each point jumps along its own straight arrow, x |-> x + u(x). Neighbouring straight
paths cross (red marks), the row folds back on itself, and the warped grid folds (red).
Diffeomorphic: the same field is a velocity; each point takes small steps, each along the
field where it has got to, so the steps stack tip to tail, the paths curve and never cross,
and the row winds into a spiral while the grid flows without folding.
Their sum (blue) is the final displacement: x |-> x + int_0^1 v(x_t) dt ~ x + sum_k v(x_k) dt.

Render from the repo root (Manim Community 0.20, CPU):
    manim -qh --fps 30 -r 1080,1080 animation/diffeo_loop.py DiffeoLoop
(animation/plain_vs_diffeo.py is the longer, narrated draft of the same idea.)
"""
import numpy as np
from manim import *

config.background_color = WHITE
config.frame_width = config.frame_height = 8.0

PLAIN, DIFFEO, FOLD = "#f47230", "#257de0", "#d93636"
INK, INK2, GRID_C = "#191919", "#6b6b6b", "#c8c8c8"
Text.set_default(font="Avenir Next")


def Tx(text, font_size=24, **kw):
    """Text rendered 4x larger and scaled down: Pango spaces small glyphs unevenly otherwise."""
    return Text(text, font_size=4 * font_size, **kw).scale(0.25)


# ---- the field: a swirl, in local coordinates q in [-1, 1]^2 ----
SIG, OM = 0.38, 3.0
C, S = np.array([0.0, -0.55, 0.0]), 3.2


def vel(q):
    w = OM * np.exp(-(q ** 2).sum(-1) / (2 * SIG ** 2))
    return np.stack([-w * q[:, 1], w * q[:, 0]], -1)


def plain_map(q, t):
    return q + t * vel(q)


def flow_map(q, t, per_unit=96):
    """Exact flow of dq/dt = vel(q) for time t (RK4)."""
    n = max(1, int(np.ceil(abs(t) * per_unit))); dt = t / n
    for _ in range(n):
        k1 = vel(q); k2 = vel(q + dt / 2 * k1); k3 = vel(q + dt / 2 * k2); k4 = vel(q + dt * k3)
        q = q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return q


def det_plain(q, t=1.0):
    x, y = q[:, 0], q[:, 1]
    w = OM * np.exp(-(x * x + y * y) / (2 * SIG ** 2)); wx, wy = -x / SIG ** 2 * w, -y / SIG ** 2 * w
    return (1 - t * y * wx) * (1 + t * x * wy) + t ** 2 * (w + y * wy) * (w + x * wx)


to_screen = lambda q: np.column_stack([C[0] + S * q[:, 0], C[1] + S * q[:, 1], np.zeros(len(q))])
to_local = lambda p: (p[:, :2] - C[:2]) / S
pt = lambda q: to_screen(np.asarray(q, float).reshape(1, 2))[0]

N_LINES, N_PTS = 19, 160


def _crossings(P):
    """Where the straight paths p -> p + u(p) of two points cross, and the time both have passed it."""
    Q = P + vel(P); out = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            d1, d2, w = Q[i] - P[i], Q[j] - P[j], P[j] - P[i]
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12:
                continue
            s = (w[0] * d2[1] - w[1] * d2[0]) / den; t = (w[0] * d1[1] - w[1] * d1[0]) / den
            if 0 < s < 1 and 0 < t < 1:
                out.append((P[i] + s * d1, max(s, t)))
    return out


# a row of 21 points; five neighbours (highlighted) have straight paths that cross mid-flight
ROW_Y = 0.35
PTS = np.column_stack([np.linspace(-0.9, 0.9, 21), np.full(21, ROW_Y)])
HI = list(range(5, 10))
CURVES = [np.column_stack([np.linspace(-1, 1, 400), np.full(400, ROW_Y)])]
CROSS = _crossings(PTS[HI])
LO = [k for k in range(len(PTS)) if k not in HI]


def point_dots():
    return VGroup(*[Dot(pt(p), radius=0.05 if k in HI else 0.03, color=INK if k in HI else INK2)
                    for k, p in enumerate(PTS)])


def curves(fn=None):
    return VGroup(*[VMobject(stroke_color=PLAIN, stroke_width=3.5).set_points_as_corners(
        to_screen(c if fn is None else fn(c))) for c in CURVES])


def lines(n_pts=N_PTS):
    s = np.linspace(-1, 1, n_pts)
    for a in np.linspace(-1, 1, N_LINES):
        yield np.column_stack([np.full_like(s, a), s])
        yield np.column_stack([s, np.full_like(s, a)])


def grid(color, opacity=0.8, width=1.5):
    return VGroup(*[VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
                    .set_points_as_corners(to_screen(q)) for q in lines()])


def folded_segments():
    """Grid-line pieces where the plain map folds (det J <= 0), already warped."""
    g = VGroup()
    for q in lines(2 * N_PTS):
        bad = np.r_[0, (det_plain(q) <= 0).astype(int), 0]
        e = np.flatnonzero(np.diff(bad))
        for i, j in zip(e[::2], e[1::2]):
            if j - i > 1:
                g.add(VMobject(stroke_color=FOLD, stroke_width=3.2)
                      .set_points_as_corners(to_screen(plain_map(q[i:j], 1.0))))
    return g


def warp(mob, fn, run_time, rate_func=smooth):
    """Animate every point of mob through fn(q, alpha), starting from its current shape."""
    ref = [m.points.copy() for m in mob.family_members_with_points()]

    def update(m, a):
        for sub, r in zip(m.family_members_with_points(), ref):
            sub.points = to_screen(fn(to_local(r), a))
    return UpdateFromAlphaFunc(mob, update, run_time=run_time, rate_func=rate_func)


def arrow(a, b, color, width, tip):
    return Arrow(pt(a), pt(b), buff=0, color=color, stroke_width=width,
                 max_tip_length_to_length_ratio=tip, max_stroke_width_to_length_ratio=20)


class DiffeoLoop(Scene):
    def label(self, name, formula, color):
        g = VGroup(Tx(name, 28, color=color, weight=BOLD), MathTex(formula, font_size=32, color=INK))
        return g.arrange(DOWN, buff=0.14, aligned_edge=LEFT).to_corner(UL, buff=0.28)

    def note(self, text, color):
        return Tx(text, 24, color=color).to_corner(UR, buff=0.32)

    def first_frame(self):
        return grid(PLAIN, opacity=0.45), curves(), point_dots(), self.label("plain", r"x \mapsto x + u(x)", PLAIN)

    def construct(self):
        # ---- plain: every point jumps along its own straight arrow ----
        g, line, dots, lab = self.first_frame()
        self.add(g, line, dots, lab)
        self.wait(0.3)
        ends = plain_map(PTS, 1.0)
        jumps = VGroup(*[Arrow(pt(p), pt(e), buff=0, color=INK if k in HI else GRID_C,
                               stroke_width=2.6 if k in HI else 1.4, tip_length=0.13 if k in HI else 0.09,
                               max_tip_length_to_length_ratio=0.3, max_stroke_width_to_length_ratio=20)
                         for k, (p, e) in enumerate(zip(PTS, ends))])
        self.play(LaggedStart(*[GrowArrow(j) for j in jumps], lag_ratio=0.03), run_time=1.0)

        # move the points along their arrows; a red mark appears wherever two straight paths
        # cross, once both points have passed it
        a_t = ValueTracker(0.0)
        dots.add_updater(lambda m: [d.move_to(pt(p + a_t.get_value() * vel(p[None])[0]))
                                    for d, p in zip(m, PTS)])
        line.add_updater(lambda m: [c.set_points_as_corners(to_screen(plain_map(q, a_t.get_value())))
                                    for c, q in zip(m, CURVES)])
        marks = VGroup(*[Dot(pt(x), radius=0.05, color=FOLD).set_opacity(0) for x, _ in CROSS])
        marks.add_updater(lambda m: [d.set_opacity(1.0 if a_t.get_value() >= tc else 0.0)
                                     for d, (_, tc) in zip(m, CROSS)])
        self.add(marks)
        self.play(a_t.animate.set_value(1.0), run_time=3.0, rate_func=linear)
        for m in (dots, line, marks):
            m.clear_updaters()
        cross_note = self.note("paths cross", FOLD)
        self.play(FadeIn(cross_note), run_time=0.4)
        self.wait(1.0)

        # now the whole grid: where paths cross, the grid folds
        self.play(warp(g, plain_map, 1.6), FadeOut(VGroup(jumps, marks)), run_time=1.6)
        red = folded_segments(); note = self.note("14 % folded", FOLD)
        self.play(Create(red, lag_ratio=0.0), ReplacementTransform(cross_note, note), run_time=0.6)
        self.wait(1.4)

        # ---- back to the undeformed grid, same points ----
        g2 = grid(DIFFEO)
        line2 = curves(); dots2 = point_dots()
        lab2 = self.label("diffeomorphic", r"\textstyle x \mapsto x + \int_0^1 v(x_t)\,dt \;\approx\; x + \sum_k v(x_k)\,\Delta t", DIFFEO)
        self.play(FadeOut(VGroup(g, red, line, dots, note)), FadeIn(VGroup(g2, line2, dots2)),
                  ReplacementTransform(lab, lab2), run_time=0.8)
        self.wait(0.2)

        # ---- diffeomorphic: small steps, tip to tail; the other points trace their curved paths ----
        n, pos, chain = 10, PTS.copy(), VGroup()
        for k in range(n):
            nxt = flow_map(pos, 1.0 / n)
            step = VGroup(*[arrow(pos[i], nxt[i], INK, 3.5, 0.42) for i in HI])
            trail = VGroup(*[Line(pt(pos[i]), pt(nxt[i]), color=INK2, stroke_width=1.4) for i in LO])
            self.play(*[GrowArrow(s) for s in step], *[Create(t) for t in trail],
                      warp(g2, lambda q, a: flow_map(q, a / n), 0.32, rate_func=linear),
                      warp(line2, lambda q, a: flow_map(q, a / n), 0.32, rate_func=linear)
                      if CURVES else Wait(0.32),
                      *[d.animate.move_to(pt(b)) for d, b in zip(dots2, nxt)],
                      run_time=0.32, rate_func=linear)
            chain.add(step, trail); pos = nxt
        net = VGroup(*[arrow(PTS[i], pos[i], DIFFEO, 4.5, 0.14) for i in HI])
        note2 = self.note("0 % folded", INK2)
        self.play(LaggedStart(*[GrowArrow(a) for a in net], lag_ratio=0.1), FadeIn(note2), run_time=0.8)
        self.wait(1.6)

        # ---- fade back to the first frame, so the loop is seamless ----
        g0, line0, dots0, lab0 = self.first_frame()
        self.play(FadeOut(VGroup(g2, line2, chain, net, dots2, note2)), FadeIn(VGroup(g0, line0, dots0)),
                  ReplacementTransform(lab2, lab0), run_time=0.8)
