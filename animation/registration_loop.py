"""A short looping figure: what registration does, on one real pair.

The moving and fixed brains side by side, four structures outlined (moving solid, fixed dashed).
The moving image is laid over the fixed one at half opacity: edges double and the outlines miss.
Then it is deformed along the trained diffeomorphic network's flow, phi_a = exp(a v), until its
outlines sit on the fixed ones and the overlay turns sharp.

Needs the frames from animation/registration_data.py. Render from the repo root:
    manim -ql animation/registration_loop.py RegistrationLoop                 # draft
    manim -qh --fps 30 animation/registration_loop.py RegistrationLoop        # final
"""
import pickle

import numpy as np
from manim import *

config.background_color = WHITE

D = pickle.load(open("animation/cache/registration.pkl", "rb"))
INK, INK2 = "#191919", "#6b6b6b"
COLORS = ["#f2c12e", "#2ec4b6", "#b07cff", "#ff6b8b"]    # ventricles, hippocampus, thalamus, putamen
Text.set_default(font="Avenir Next")

x0, x1, z0, z1 = D["crop"]
w, h = x1 - x0, z1 - z0
PH = 5.6                         # panel height
PW = PH * w / h
LEFT_C, MID_C, RIGHT_C = np.array([-3.35, -0.15, 0]), np.array([0, -0.15, 0]), np.array([3.35, -0.15, 0])
OVERLAY = 0.5                    # opacity of the moving image laid over the fixed one


def Tx(text, font_size=24, **kw):
    """Text rendered 4x larger and scaled down: Pango spaces small glyphs unevenly otherwise."""
    return Text(text, font_size=4 * font_size, **kw).scale(0.25)


def image(img_u8, center, opacity=1.0):
    disp = img_u8.T[::-1]                                  # rows: superior at the top
    m = ImageMobject(np.dstack([disp] * 3)).set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
    return m.set(height=PH).move_to(center).set_opacity(opacity)


def to_scene(c, center):
    """Slice-index (x, z) points -> scene coordinates inside a panel."""
    X = center[0] + ((c[:, 0] - x0 + 0.5) / w - 0.5) * PW
    Y = center[1] + ((c[:, 1] - z0 + 0.5) / h - 0.5) * PH
    return np.stack([X, Y, np.zeros_like(X)], 1)


def outlines(outl, center, dashed=False):
    g = VGroup()
    for name, col in zip(D["structures"], COLORS):
        for c in outl[name]:
            p = VMobject(stroke_color=col, stroke_width=3.0).set_points_as_corners(to_scene(c, center))
            g.add(DashedVMobject(p, num_dashes=max(6, len(c) // 5), dashed_ratio=0.55) if dashed else p)
    return g.set_z_index(2 if dashed else 3)       # outlines above both images, moving on top


def frame_at(a):
    return D["frames"][int(round(a * (len(D["frames"]) - 1)))]


def moving(a, center, opacity):
    f = frame_at(a)
    return Group(image(f["img"], center, opacity).set_z_index(1), outlines(f["outlines"], center))


def fixed(center):
    return Group(image(D["fixed_img"], center), outlines(D["fixed_outlines"], center, dashed=True))


def title(text, center):
    t = Tx(text, 26, color=INK, weight=BOLD).align_to(center + LEFT * PW / 2, LEFT)
    return t.shift((center[1] + PH / 2 + 0.2 - t[0].get_bottom()[1]) * UP)   # first glyph on the baseline


def legend():
    swatch = lambda c, dashed=False: (DashedLine if dashed else Line)(ORIGIN, 0.42 * RIGHT, color=c, stroke_width=4,
                                                                      **({"dash_length": 0.07} if dashed else {}))
    regions = VGroup(*[VGroup(swatch(c), Tx(n, 18, color=INK2)).arrange(RIGHT, buff=0.14)
                       for n, c in zip(D["structures"], COLORS)]).arrange(RIGHT, buff=0.5)
    styles = VGroup(VGroup(swatch(INK2), Tx("moving", 18, color=INK2)).arrange(RIGHT, buff=0.14),
                    VGroup(swatch(INK2, True), Tx("fixed", 18, color=INK2)).arrange(RIGHT, buff=0.14)) \
        .arrange(RIGHT, buff=0.5)
    return VGroup(regions, styles).arrange(RIGHT, buff=1.1).to_edge(DOWN, buff=0.28)


class RegistrationLoop(Scene):
    def construct(self):
        mov, fix = moving(0.0, LEFT_C, 1.0), fixed(RIGHT_C)
        t_mov, t_fix = title("moving", LEFT_C), title("fixed", RIGHT_C)
        self.add(fix, mov, t_mov, t_fix, legend())
        self.wait(1.0)

        # lay the moving image over the fixed one
        t_over = title("moving over fixed", MID_C)
        img = mov[0]
        self.play(FadeOut(t_mov), FadeOut(t_fix), run_time=0.3)
        self.play(fix.animate.move_to(MID_C), mov[1].animate.shift(MID_C - LEFT_C),
                  UpdateFromAlphaFunc(img, lambda m, a: m.move_to(LEFT_C + a * (MID_C - LEFT_C))
                                      .set_opacity(1 - a * (1 - OVERLAY))), run_time=1.3, rate_func=smooth)
        self.play(FadeIn(t_over), run_time=0.3)
        self.wait(0.9)

        # deform the moving image along the flow: one cached frame per video frame, eased by hand
        # (an updater-driven redraw lagged behind the tracker and snapped at the end)
        live, n = mov, int(3.0 * config.frame_rate)
        for i in range(1, n + 1):
            nxt = moving(smooth(i / n), MID_C, OVERLAY)
            self.remove(live); self.add(nxt); live = nxt
            self.wait(1 / config.frame_rate)
        d0, d1 = D["dice"]
        note = Tx(f"Dice  {d0:.2f} → {d1:.2f}", 22, color=INK2).align_to(MID_C + RIGHT * (PW / 2 + 0.35), LEFT)
        note.shift((MID_C[1] + PH / 2 + 0.2 - note[0].get_bottom()[1]) * UP)
        self.play(FadeIn(note), run_time=0.4)
        self.wait(1.8)

        # back to the first frame, so the loop is seamless
        start = Group(fixed(RIGHT_C), moving(0.0, LEFT_C, 1.0), title("moving", LEFT_C), title("fixed", RIGHT_C))
        self.play(FadeOut(Group(live, fix, t_over, note)), FadeIn(start), run_time=0.9)
