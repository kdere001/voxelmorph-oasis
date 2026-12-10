"""A 10-second looping figure: one field used as a plain displacement, then as a velocity.

Plain: each point jumps along one straight arrow, x |-> x + u(x); the grid folds (red).
Diffeomorphic: the same field is a velocity; each point takes small steps, each along the
field where it has got to, so the steps stack tip to tail and the grid flows without folding.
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
TRACK = np.array([[0.25 * np.cos(a), 0.25 * np.sin(a)] for a in np.deg2rad([30, 210])] +
                 [[0.52 * np.cos(a), 0.52 * np.sin(a)] for a in np.deg2rad([120, 300])])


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

    def construct(self):
        frame = Square(2 * S, stroke_color=GRID_C, stroke_width=1).move_to(C)

        # ---- plain: one straight jump per point ----
        g = grid(PLAIN)
        dots = VGroup(*[Dot(pt(p), radius=0.055, color=INK) for p in TRACK])
        lab = self.label("plain", r"x \mapsto x + u(x)", PLAIN)
        self.add(g, dots, lab)
        self.wait(0.4)
        jumps = VGroup(*[arrow(p, plain_map(p[None], 1.0)[0], INK, 3.5, 0.13) for p in TRACK])
        self.play(LaggedStart(*[GrowArrow(j) for j in jumps], lag_ratio=0.12), run_time=0.9)
        self.play(warp(g, plain_map, 1.8),
                  UpdateFromAlphaFunc(dots, lambda m, a: [d.move_to(pt(plain_map(p[None], a)[0]))
                                                          for d, p in zip(m, TRACK)],
                                      run_time=1.8, rate_func=smooth))
        red = folded_segments(); note = self.note("14 % folded", FOLD)
        self.play(Create(red, lag_ratio=0.0), FadeIn(note), run_time=0.6)
        self.wait(1.4)

        # ---- back to the undeformed grid ----
        g2 = grid(DIFFEO)
        dots2 = VGroup(*[Dot(pt(p), radius=0.055, color=INK) for p in TRACK])
        lab2 = self.label("diffeomorphic", r"\textstyle x \mapsto x + \int_0^1 v(x_t)\,dt \;\approx\; x + \sum_k v(x_k)\,\Delta t", DIFFEO)
        self.play(FadeOut(VGroup(g, red, jumps, dots, note)), FadeIn(VGroup(g2, dots2)),
                  ReplacementTransform(lab, lab2), run_time=0.8)
        self.wait(0.2)

        # ---- diffeomorphic: small steps, tip to tail ----
        n, pos, chain = 10, TRACK.copy(), VGroup()
        for k in range(n):
            nxt = flow_map(pos, 1.0 / n)
            step = VGroup(*[arrow(a, b, INK, 3.5, 0.42) for a, b in zip(pos, nxt)])
            self.play(*[GrowArrow(s) for s in step],
                      warp(g2, lambda q, a: flow_map(q, a / n), 0.32, rate_func=linear),
                      *[d.animate.move_to(pt(b)) for d, b in zip(dots2, nxt)],
                      run_time=0.32, rate_func=linear)
            chain.add(step); pos = nxt
        net = VGroup(*[arrow(a, b, DIFFEO, 4.5, 0.14) for a, b in zip(TRACK, pos)])
        note2 = self.note("0 % folded", INK2)
        self.play(LaggedStart(*[GrowArrow(a) for a in net], lag_ratio=0.1), FadeIn(note2), run_time=0.8)
        self.wait(1.6)

        # ---- fade back to the first frame, so the loop is seamless ----
        g0 = grid(PLAIN); dots0 = VGroup(*[Dot(pt(p), radius=0.055, color=INK) for p in TRACK])
        lab0 = self.label("plain", r"x \mapsto x + u(x)", PLAIN)
        self.play(FadeOut(VGroup(g2, chain, net, dots2, note2)), FadeIn(VGroup(g0, dots0)),
                  ReplacementTransform(lab2, lab0), run_time=0.8)
