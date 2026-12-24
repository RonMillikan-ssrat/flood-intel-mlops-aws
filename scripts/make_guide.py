# ruff: noqa: E501  (prose and diagram labels: long lines read better unbroken)
"""Build docs/flood-intel-mlops-explained.pdf: the whole project in plain language.

    make guide        # uv run --with reportlab python scripts/make_guide.py <out.pdf>

Uses the DejaVu fonts (Debian/Ubuntu: fonts-dejavu-core), for characters the PDF base fonts
lack; set GUIDE_FONT_DIR if they are elsewhere. Facts in the text are written by hand: update
them when the project changes.
"""

import os
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

F = os.environ.get("GUIDE_FONT_DIR", "/usr/share/fonts/truetype/dejavu") + "/"
pdfmetrics.registerFont(TTFont("Sans", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Mono", F + "DejaVuSansMono.ttf"))
from reportlab.lib.fonts import addMapping  # noqa: E402

addMapping("Sans", 0, 0, "Sans")
addMapping("Sans", 1, 0, "Sans-Bold")
addMapping("Sans", 0, 1, "Sans")
addMapping("Sans", 1, 1, "Sans-Bold")

INK = colors.HexColor("#1f2937")
MUTED = colors.HexColor("#6b7280")
BLUE = colors.HexColor("#2563eb")
LIGHT = colors.HexColor("#eff6ff")
LINE = colors.HexColor("#cbd5e1")
GREEN = colors.HexColor("#ecfdf5")
AMBER = colors.HexColor("#fffbeb")
GREY = colors.HexColor("#f3f4f6")

title = ParagraphStyle("t", fontName="Sans-Bold", fontSize=26, leading=32, textColor=INK)
subtitle = ParagraphStyle("st", fontName="Sans", fontSize=13, leading=18, textColor=MUTED)
h1 = ParagraphStyle(
    "h1",
    fontName="Sans-Bold",
    fontSize=17,
    leading=22,
    textColor=BLUE,
    spaceBefore=14,
    spaceAfter=6,
)
h2 = ParagraphStyle(
    "h2",
    fontName="Sans-Bold",
    fontSize=12.5,
    leading=16,
    textColor=INK,
    spaceBefore=10,
    spaceAfter=3,
)
body = ParagraphStyle("b", fontName="Sans", fontSize=10.5, leading=15, textColor=INK, spaceAfter=6)
small = ParagraphStyle("s", parent=body, fontSize=9, leading=12.5, textColor=MUTED)
cell = ParagraphStyle("c", parent=body, fontSize=9.2, leading=12.5, spaceAfter=0)
cellb = ParagraphStyle("cb", parent=cell, fontName="Sans-Bold")
boxtext = ParagraphStyle("bx", parent=body, fontSize=10, leading=14, spaceAfter=0)


def P(text: str, style: ParagraphStyle = body) -> Paragraph:
    return Paragraph(text, style)


def callout(text: str, bg: colors.Color = LIGHT, label: str = "") -> Table:
    inner = P((f"<b>{label}</b> " if label else "") + text, boxtext)
    t = Table([[inner]], colWidths=[6.5 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return t


def table(rows: list[list[str]], widths: list[float], head: bool = True) -> Table:
    data = [[P(c, cellb if (head and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1 if head else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if head:
        style.append(("BACKGROUND", (0, 0), (-1, 0), GREY))
    t.setStyle(TableStyle(style))
    return t


class Diagram(Flowable):
    """The big picture: boxes and arrows."""

    W, H = 6.5 * inch, 6.3 * inch

    def wrap(self, *_: object) -> tuple[float, float]:
        return self.W, self.H

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        head: str,
        lines: list[str],
        fill: colors.Color,
    ) -> None:
        c = self.canv
        c.setFillColor(fill)
        c.setStrokeColor(LINE)
        c.roundRect(x, y, w, h, 6, stroke=1, fill=1)
        c.setFillColor(INK)
        c.setFont("Sans-Bold", 9.5)
        c.drawString(x + 7, y + h - 14, head)
        c.setFont("Sans", 8)
        for i, line in enumerate(lines):
            c.drawString(x + 7, y + h - 27 - i * 10.5, line)

    def arrow(self, x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        import math

        c = self.canv
        c.setStrokeColor(BLUE)
        c.setFillColor(BLUE)
        c.setLineWidth(1.3)
        c.line(x1, y1, x2, y2)
        a = math.atan2(y2 - y1, x2 - x1)
        s = 6
        p = c.beginPath()
        p.moveTo(x2, y2)
        p.lineTo(x2 - s * math.cos(a - 0.4), y2 - s * math.sin(a - 0.4))
        p.lineTo(x2 - s * math.cos(a + 0.4), y2 - s * math.sin(a + 0.4))
        p.close()
        c.drawPath(p, fill=1, stroke=0)
        if label:
            c.setFillColor(MUTED)
            c.setFont("Sans", 7.5)
            c.drawString((x1 + x2) / 2 + 4, (y1 + y2) / 2 + 2, label)

    def draw(self) -> None:
        c = self.canv
        bw, bh = 2.0 * inch, 0.95 * inch
        cols = [0, 2.25 * inch, 4.5 * inch]
        rows = [5.25 * inch, 3.85 * inch, 2.45 * inch, 1.05 * inch]
        c.setFont("Sans-Bold", 8)
        c.setFillColor(MUTED)
        for y, name in zip(rows, ["1. DATA", "2. LEARN", "3. USE", "4. WATCH"], strict=True):
            c.drawString(-0.0 * inch, y + bh + 4, name)
        b = self.box
        b(
            cols[0],
            rows[0],
            bw,
            bh,
            "Practice pictures",
            ["Sen1Floods11: radar chips", "with the water already", "drawn in by people"],
            GREEN,
        )
        b(
            cols[1],
            rows[0],
            bw,
            bh,
            "New radar pictures",
            ["ICEYE open data:", "real satellite scenes,", "nobody has drawn on them"],
            GREEN,
        )
        b(
            cols[2],
            rows[0],
            bw,
            bh,
            "River forecasts (next)",
            ["NOAA National Water Model", "+ river gauges", "(phase 10, planned)"],
            GREY,
        )
        b(
            cols[0],
            rows[1],
            bw,
            bh,
            "Train the model",
            ["the U-Net studies the", "practice pictures", "(floodintel train)"],
            LIGHT,
        )
        b(
            cols[1],
            rows[1],
            bw,
            bh,
            "MLflow",
            ["lab notebook: every run", "trophy case: model", "versions, 'champion'"],
            LIGHT,
        )
        b(
            cols[2],
            rows[1],
            bw,
            bh,
            "Promotion gate",
            ["safety check + clearly", "better than the champion?", "then it becomes champion"],
            LIGHT,
        )
        b(
            cols[0],
            rows[2],
            bw,
            bh,
            "Map one scene",
            ["floodintel iceye map:", "check the picture, then", "draw the water"],
            AMBER,
        )
        b(
            cols[1],
            rows[2],
            bw,
            bh,
            "Every day: Airflow",
            ["finds yesterday's scenes,", "maps them with the", "champion, writes a report"],
            AMBER,
        )
        b(
            cols[2],
            rows[2],
            bw,
            bh,
            "Many at once: cloud",
            ["AWS computer +", "Dask workers; maps go", "to an S3 bucket"],
            AMBER,
        )
        b(
            cols[0],
            rows[3],
            bw,
            bh,
            "Reference profile",
            ["what 'normal' looked like", "for 41 past scenes", "(phase 9)"],
            GREY,
        )
        b(
            cols[1],
            rows[3],
            bw,
            bh,
            "Monitoring checks",
            ["odd values? same answer", "for known scenes?", "alert if something's off"],
            GREY,
        )
        b(
            cols[2],
            rows[3],
            bw,
            bh,
            "Rollback",
            ["the undo button: put", "the previous champion", "back"],
            GREY,
        )
        A = self.arrow
        mid = bw / 2
        A(cols[0] + mid, rows[0], cols[0] + mid, rows[1] + bh, "")
        A(cols[0] + bw, rows[1] + bh / 2, cols[1], rows[1] + bh / 2)
        A(cols[1] + bw, rows[1] + bh / 2, cols[2], rows[1] + bh / 2)
        # new radar pictures -> map one scene, down the gap between the first two columns
        gx = bw + 0.125 * inch
        c.setStrokeColor(BLUE)
        c.setLineWidth(1.3)
        c.line(cols[1], rows[0] + bh / 2, gx, rows[0] + bh / 2)
        c.line(gx, rows[0] + bh / 2, gx, rows[2] + bh * 0.78)
        A(gx, rows[2] + bh * 0.78, cols[0] + bw, rows[2] + bh * 0.78)
        A(cols[2] + mid, rows[1], cols[1] + bw - 10, rows[2] + bh, "champion")
        A(cols[0] + bw, rows[2] + bh / 2, cols[1], rows[2] + bh / 2)
        A(cols[1] + bw, rows[2] + bh / 2, cols[2], rows[2] + bh / 2)
        A(cols[1] + mid, rows[2], cols[1] + mid, rows[3] + bh, "map summaries")
        A(cols[0] + bw, rows[3] + bh / 2, cols[1], rows[3] + bh / 2)
        A(cols[1] + bw, rows[3] + bh / 2, cols[2], rows[3] + bh / 2, "")
        c.setFillColor(MUTED)
        c.setFont("Sans", 7.5)
        c.drawString(
            0,
            0.25 * inch,
            "Around all of it: GitHub (code + automatic checks), Docker images (packed lunchboxes),",
        )
        c.drawString(
            0,
            0.25 * inch - 10,
            "Kubernetes + Kubeflow (an assembly line for training), Terraform (a blueprint for the cloud).",
        )


def page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Sans", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(inch, 0.55 * inch, "flood-intel-mlops, explained simply")
    canvas.drawRightString(7.5 * inch, 0.55 * inch, f"page {doc.page}")
    canvas.restoreState()


S: list = []
add = S.append

# ---------------------------------------------------------------- cover
add(Spacer(1, 1.2 * inch))
add(P("flood-intel-mlops", title))
add(P("Finding floods in satellite pictures, explained in plain language", subtitle))
add(Spacer(1, 0.25 * inch))
add(
    P(
        "What every part of the project does, how the parts fit together, and where each one lives. "
        "Status as of December 23, 2026: phases 0 to 9 are done, release v0.3.0 is out, and "
        "phase 10 (prediction) is planned."
    )
)
add(Spacer(1, 0.2 * inch))
add(
    callout(
        "A satellite takes a radar picture of the ground. Our program looks at the picture and "
        "colors in every spot that is water. When a river floods, that colored-in map shows "
        "people where the water is, even at night and through clouds. Everything else in this "
        "project exists to make that program <b>trustworthy</b>: tested, recorded, repeatable, "
        "able to run by itself, and watched so we notice when something goes wrong.",
        label="The whole project in one paragraph:",
    )
)
add(Spacer(1, 0.25 * inch))
add(P("Contents", h2))
for line in [
    "1. The science: how a radar picture shows water",
    "2. The big picture: one diagram of all the parts",
    "3. Each part, one at a time (phases 0 to 9)",
    "4. Where everything lives",
    "5. What's next: prediction (phase 10)",
    "6. Word list",
]:
    add(P(line, body))
add(PageBreak())

# ---------------------------------------------------------------- science
add(P("1. The science: how a radar picture shows water", h1))
add(
    P(
        "<b>Radar is like a flashlight that uses radio waves instead of light.</b> The satellite "
        "shines its radar beam down at an angle and listens for the echo. That is why it works at "
        "night and through clouds, which matters because floods usually come with storms."
    )
)
add(
    P(
        "<b>Calm water acts like a mirror.</b> When you shine a flashlight at a mirror from the side, "
        "the light bounces away and none comes back to you. Radar does the same on calm water: the "
        "echo bounces away, so water looks <b>dark</b> in the picture. Fields, trees and buildings are "
        "rough, so they scatter some echo back and look brighter."
    )
)
add(P("Two ways to find the water:", h2))
add(
    table(
        [
            ["Method", "How it works", "Score on the final exam*"],
            [
                "The threshold (a simple rule)",
                '"Anything darker than this level is water." One number, chosen by trying many.',
                "0.464",
            ],
            [
                "The U-Net (a learned model)",
                "A kind of neural network that studied hundreds of practice pictures where people had already colored in the water. It learns tricks the simple rule can't, like water next to trees, cities, or wind-roughened waves.",
                "0.568",
            ],
        ],
        [1.6, 3.6, 1.3],
    )
)
add(
    P(
        '* The score is <b>IoU</b> ("intersection over union"): the overlap between the drawn water '
        "and the correct water, divided by all the area either one called water. 1.0 is perfect, "
        "0 is no overlap at all.",
        small,
    )
)
add(P("Homework, quiz, and final exam", h2))
add(
    P(
        "The practice pictures (called <b>Sen1Floods11</b>) are split three ways, like school: "
        '<b>252 homework</b> pictures to learn from ("train"), <b>89 quiz</b> pictures to pick the '
        'best version during learning ("valid"), and <b>90 final-exam</b> pictures that the model '
        'never sees until the very end ("test"). Grading on the final exam keeps us honest: a model '
        "that just memorized its homework would do badly there."
    )
)
add(
    callout(
        "The practice pictures come from a different satellite (Sentinel-1) than the pictures "
        "we really want to map (ICEYE). That's like studying with one textbook and taking the "
        "test from another. So before mapping an ICEYE picture, the program first <b>checks</b> "
        'it (the "calibration gate") and refuses pictures that look too different to trust.',
        bg=AMBER,
        label="One catch:",
    )
)
add(PageBreak())

# ---------------------------------------------------------------- diagram
add(P("2. The big picture", h1))
add(
    P(
        "Read it top to bottom: <b>data</b> goes in, the model <b>learns</b>, the best model gets "
        "<b>used</b> to make maps, and the maps are <b>watched</b> for problems."
    )
)
add(Diagram())
add(PageBreak())

# ---------------------------------------------------------------- parts
add(P("3. Each part, one at a time", h1))
add(
    P(
        "The project was built in phases, like levels in a game. Each level adds one thing a real "
        "team would need. Every phase has its own write-up in <font face='Mono'>docs/phases/</font>, "
        'and every big decision has a short "why we chose this" note in '
        "<font face='Mono'>docs/adr/</font>."
    )
)

parts = [
    (
        "Phase 0: The workshop (project skeleton)",
        "Before building anything, you set up a clean workshop: the toolbox (<b>uv</b> installs the "
        "exact same Python tools for everyone), a ruler (<b>ruff</b> keeps the code neat), a "
        "spell-checker for code (<b>mypy</b> catches mistakes before running), and test equipment "
        "(<b>pytest</b>).",
        "Everything after this is built in the same tidy way.",
    ),
    (
        "Phase 1: The scientist's notebooks",
        "A scientist usually starts with <b>notebooks</b>: pages that mix notes, code and pictures, "
        "run one step at a time. Three notebooks tried the threshold, trained the U-Net, and used it "
        "on real ICEYE pictures.",
        "Notebooks are great for discovering things, but hard to trust and repeat. The rest of the "
        "project turns this discovery into a reliable product.",
    ),
    (
        "Phase 2: Turning the recipe into a cookbook (the package)",
        "The notebook code was rewritten as a proper program called <b>floodintel</b>, with commands "
        "you type, such as <font face='Mono'>floodintel train</font> or "
        "<font face='Mono'>floodintel iceye map</font>. Then came <b>tests</b>: little robot "
        "taste-testers that check every part still works whenever anything changes. There are now "
        "more than 150 of them.",
        'The "golden test" is special: retraining gives the exact same score as the notebook, to 10 '
        "digits. Same recipe, same cake.",
    ),
    (
        "Phase 3: The lab notebook and the trophy case (MLflow)",
        "<b>MLflow</b> keeps a record of every training run (settings, scores, the model file), like "
        "a lab notebook that never loses a page. Its <b>registry</b> is a trophy case: each trained "
        "model gets a version number, and one wears the <b>champion</b> badge. A new model is a "
        "<b>challenger</b>.",
        "<b>The promotion gate</b> is the tryout: a challenger only becomes champion if it passes a "
        "safety check (does it behave sensibly?) <i>and</i> is clearly better on the final exam, not "
        "just lucky. Otherwise the old champion keeps its badge.",
    ),
    (
        "Phase 4: Packed lunchboxes (containers)",
        "A <b>Docker container image</b> is like a lunchbox with everything packed inside: the "
        "program, the right Python, every library. It runs the same on any computer. There are two: "
        "the job image (training and mapping) and the MLflow image. <b>Docker Compose</b> starts "
        "MLflow together with its database (<b>PostgreSQL</b>, a filing cabinet for records).",
        "Training inside the lunchbox gave the same score to 10 digits as outside it.",
    ),
    (
        "Phase 5: The robot checker (CI/CD)",
        "Every time code is sent to <b>GitHub</b>, a robot (<b>GitHub Actions</b>) runs all the "
        "tests, builds the lunchboxes and checks they work. That's <b>CI</b>, continuous "
        "integration. When you make a <b>release</b> (a version tag like v0.3.0), the robot builds "
        "the official lunchboxes and puts them on the shelf, labeled with a fingerprint "
        "(a <b>digest</b>) so anyone can prove they got the exact same one. That's <b>CD</b>, "
        "continuous delivery.",
        "Releases so far: v0.1.0, v0.2.0, v0.3.0.",
    ),
    (
        "Phase 6: The alarm clock (Airflow)",
        "<b>Airflow</b> is a scheduler, like an alarm clock that also follows a checklist. Every "
        "day it: finds the champion, asks ICEYE what new pictures appeared yesterday, downloads and "
        "maps each one, writes a report, and (since phase 9) checks the maps for anything odd. If a "
        "step fails because of a network hiccup, it tries again.",
        "A second checklist retrains the model and runs the promotion gate.",
    ),
    (
        "Phase 7: Renting a big computer (the cloud)",
        "Mapping is slow on a small computer, so for lots of pictures the project rents a big one on "
        '<b>AWS</b> (Amazon Web Services): 32 processors, on the "spot" discount (cheaper because '
        "Amazon may take it back), and it <b>shuts itself down for good</b> when the work is done, or "
        "after 4 hours at most, so "
        "it can't run up a bill. <b>Dask</b> splits the pile of pictures among many workers. "
        "Finished maps go into an <b>S3 bucket</b> (a cloud folder). <b>Terraform</b> is the "
        "blueprint that builds all of this the same way every time.",
        "On Google Cloud, where this project first ran, one run mapped 41 scenes from 2024 to 2026. "
        "12 were refused by the safety check, which is something still to investigate.",
    ),
    (
        "Phase 8: The assembly line (Kubernetes and Kubeflow)",
        "<b>Kubernetes</b> is like a building manager for lunchboxes: it decides which computer runs "
        "which container and restarts ones that crash. <b>Kubeflow Pipelines</b> runs retraining as "
        "an assembly line on it: download the practice pictures, train, try out at the gate, then "
        "grade the champion. Each station is its own container with its own amount of computer power.",
        "A full retrain on the assembly line gave the same score as every earlier way, to 10 digits.",
    ),
    (
        "Phase 9: The lifeguard (monitoring) and the undo button (rollback)",
        "Nobody has colored in the water on new ICEYE pictures, so we can't grade the maps directly. "
        "Instead the lifeguard watches for signs of trouble. A <b>reference profile</b> remembers what "
        '"normal" looked like for 41 past scenes. Then it checks for numbers that are way off, a '
        "new kind of satellite processing, and <b>canaries</b>: known pictures mapped again must get "
        "the <i>exact</i> same answer, like a test question you already know the answer to. "
        "Problems cause an <b>alert</b>.",
        "<b>Rollback</b> is the undo button: if a bad model became champion, "
        "<font face='Mono'>floodintel registry rollback</font> gives the badge back to the previous "
        "one. The <b>rollback drill</b> practices this, like a fire drill.",
    ),
]
for head, text, extra in parts:
    add(KeepTogether([P(head, h2), P(text), P(extra, small)]))

add(Spacer(1, 6))
add(
    callout(
        "Two models scored almost the same on the final exam (0.568 and 0.564). But on one real "
        "ICEYE picture, one found 1.07% water and the other found almost none (0.0002%). The "
        "exam uses a different satellite, so it couldn't see that difference; the canary check "
        "did. That's exactly why monitoring exists.",
        bg=GREEN,
        label="Something phase 9 discovered:",
    )
)

# ---------------------------------------------------------------- where
add(P("4. Where everything lives", h1))
add(
    table(
        [
            ["Place", "What's there", "Lasts?"],
            [
                "GitHub repository <font face='Mono'>flood-intel-mlops</font> (private)",
                "All the code, tests, notebooks, write-ups, the reference profile, and the release history",
                "Yes",
            ],
            [
                "GitHub's image shelf (GHCR)",
                "The released lunchboxes: job image and MLflow image",
                "Yes",
            ],
            [
                "AWS: ECR (the image registry)",
                "The job image again (same fingerprint), so cloud computers can fetch it",
                "Yes",
            ],
            [
                "AWS: S3 bucket",
                "Published models, all the cloud maps and their summaries, run reports, the reference profile",
                "Yes",
            ],
            [
                "AWS: the big computer (EC2)",
                "Only exists while a job runs, then shuts down for good",
                "No (on purpose)",
            ],
            [
                "The temporary development container the project was built in",
                "A working copy, a local MLflow + database, the practice pictures, a local Kubernetes "
                "cluster. A copy of the trained models and the MLflow data was exported on December 21, 2026.",
                "No: it is reset after a while",
            ],
        ],
        [2.1, 3.3, 1.1],
    )
)
add(Spacer(1, 8))
add(P("The commands you'd use most", h2))
add(
    table(
        [
            ["To do this", "Type this"],
            ["See all commands", "<font face='Mono'>make help</font>"],
            ["Run every check", "<font face='Mono'>make check</font>"],
            ["Start MLflow and its database", "<font face='Mono'>make stack-up</font>"],
            [
                "Train a model and register it",
                "<font face='Mono'>floodintel train --register</font>",
            ],
            [
                "Try a challenger at the gate",
                "<font face='Mono'>floodintel registry promote</font>",
            ],
            [
                "Map one ICEYE picture",
                "<font face='Mono'>floodintel iceye map GRD.tif --model models:/floodintel-unet-vv@champion --out map.tif</font>",
            ],
            [
                "Map many pictures in the cloud",
                "<font face='Mono'>scripts/aws_job.sh run --from 2026-08-01 --to 2026-08-31</font>",
            ],
            ["Check maps for problems", "<font face='Mono'>make monitor-check MAPS=...</font>"],
            [
                "Undo a bad promotion",
                "<font face='Mono'>floodintel registry rollback --reason \"...\"</font>",
            ],
            ["Practice the undo", "<font face='Mono'>make rollback-drill</font>"],
        ],
        [2.2, 4.3],
    )
)
add(
    P(
        "<font face='Mono'>make help</font> lists every target; each phase's write-up has the "
        "full commands and what was measured.",
        small,
    )
)
add(PageBreak())

# ---------------------------------------------------------------- next
add(P("5. What's next: prediction (phase 10)", h1))
add(
    P(
        "Everything so far shows where water <b>is</b>, after a satellite has looked. Phase 10 tries "
        "to say where flooding is <b>likely soon</b>, before any satellite passes over."
    )
)
add(
    table(
        [
            ["Piece", "Like...", "Source"],
            [
                "River forecasts",
                'A weather forecast, but for how much water each river will carry over the next days. Six slightly different versions (an "ensemble") show how sure the forecast is.',
                "NOAA National Water Model",
            ],
            [
                "River gauges",
                "Measuring sticks in thousands of US rivers that report the water level every 15 minutes",
                "USGS",
            ],
            [
                "Flood stages",
                "The marks on each measuring stick where flooding starts (minor, moderate, major)",
                "NOAA gauge service",
            ],
        ],
        [1.4, 3.6, 1.5],
    )
)
add(Spacer(1, 6))
add(
    P(
        '<b>The plan:</b> for each gauge, answer "how likely is it to reach flood stage in the next '
        '1 to 5 days?" Train on 2025, and grade on 2026, so the test is always in the future of '
        "what the model learned from. It has to beat two simple guesses: \"if it's flooding now, it "
        "will be\" and NOAA's raw forecast. The same trophy case, gate, robot checker, alarm clock, "
        "cloud computer and lifeguard from phases 3 to 9 will carry it."
    )
)
add(
    callout(
        'A good forecast that says "30% chance" should be right about 3 times out of 10. '
        "Checking that is called <b>reliability</b>, and it's as important as being right.",
        label="How it will be graded:",
    )
)

# ---------------------------------------------------------------- glossary
add(P("6. Word list", h1))
words = [
    ("SAR", "Synthetic aperture radar: a satellite radar that makes pictures."),
    ("ICEYE", "A company with radar satellites; it shares some pictures for free (open data)."),
    ("Sen1Floods11", "A set of practice radar pictures where people colored in the water."),
    ("U-Net", "A type of neural network that colors in each pixel of a picture."),
    (
        "IoU",
        "The score: overlap of drawn and correct water, divided by everything either called water.",
    ),
    ("Calibration gate", "The safety check that refuses ICEYE pictures that look too unusual."),
    ("MLflow", "Records every training run; its registry holds model versions."),
    ("Champion / challenger", "The model in use now / a new model trying to replace it."),
    ("Docker image", "A packed lunchbox: a program with everything it needs to run anywhere."),
    ("CI/CD", "Robot checks on every change, and automatic official releases."),
    ("Airflow", "The scheduler that runs the daily checklist."),
    ("Terraform", "A written blueprint that builds the cloud setup the same way every time."),
    ("Spot instance", "A rented cloud computer at a discount, which can be taken back."),
    ("Dask", "Splits a big job among many workers."),
    ("Kubernetes / Kubeflow", "A manager for containers / an assembly line for training on it."),
    ("Canary", "A known picture, mapped again to make sure the answer hasn't changed."),
    ("Rollback", "Putting the previous champion model back."),
    ("Ensemble", "Several slightly different forecasts, showing how certain they are."),
]
add(table([["Word", "Meaning"]] + [[f"<b>{w}</b>", m] for w, m in words], [1.7, 4.8]))

doc = SimpleDocTemplate(
    sys.argv[1],
    pagesize=letter,
    leftMargin=inch,
    rightMargin=inch,
    topMargin=0.8 * inch,
    bottomMargin=0.85 * inch,
    title="flood-intel-mlops, explained simply",
    author="flood-intel-mlops",
)
doc.build(S, onFirstPage=page_footer, onLaterPages=page_footer)
