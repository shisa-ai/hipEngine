#!/usr/bin/env python3
"""Draw the pictures of the vision eval. Every answer is known because we drew it.

    python scripts/build_vision_evals.py --preview /tmp/sheet.png

Models resize pictures differently: to a fixed square, to a token budget, or to
multiples of 28 or 32 pixels. So the basic pictures are 448 pixels or a small
multiple, use large shapes, and keep the sides within 3 to 1. Only the ``size``
and ``fine`` categories depend on how much detail survives.

Needs Pillow and the Noto Sans CJK and Noto Color Emoji fonts.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Sequence
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path(__file__).resolve().parents[1] / "benchmarks" / "evals" / "vision-v1.jsonl"
FONTS = Path("/usr/share/fonts")
TEXT_FONT = FONTS / "noto-cjk" / "NotoSansCJK-Regular.ttc"
EMOJI_FONT = FONTS / "noto" / "NotoColorEmoji.ttf"
COLORS = {"red": "#e02020", "blue": "#2050e0", "green": "#18a038", "yellow": "#f8d818", "orange": "#ff8810",
          "purple": "#8828b8", "black": "#101010", "white": "#ffffff"}
WORD = " Answer with one word."
NUMBER = " Answer with the number only."
EXACT = " Answer with the text only."


def canvas(width: int = 448, height: int = 448, color: str = "white") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (width, height), color)
    return image, ImageDraw.Draw(image)


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(TEXT_FONT), size)


def dot(draw: ImageDraw.ImageDraw, x: int, y: int, radius: int, color: str) -> None:
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=COLORS[color])


def polygon(draw: ImageDraw.ImageDraw, points: Sequence[tuple[int, int]], color: str) -> None:
    draw.polygon(points, fill=COLORS[color])


def emoji(character: str, side: int = 448) -> Image.Image:
    glyph = Image.new("RGBA", (136, 128), (255, 255, 255, 0))
    ImageDraw.Draw(glyph).text((0, 0), character, font=ImageFont.truetype(str(EMOJI_FONT), 109), embedded_color=True)
    glyph = glyph.crop(glyph.getbbox())
    scale = side * 0.75 / max(glyph.size)
    glyph = glyph.resize((round(glyph.width * scale), round(glyph.height * scale)), Image.Resampling.LANCZOS)
    image, _ = canvas(side, side)
    image.paste(glyph, ((side - glyph.width) // 2, (side - glyph.height) // 2), glyph)
    return image


def written(lines: Sequence[str], width: int, height: int, size: int, color: str = "black",
            back: str = "white") -> Image.Image:
    image, draw = canvas(width, height, COLORS[back])
    top = (height - len(lines) * size * 1.5) / 2
    for index, line in enumerate(lines):
        draw.text((width / 2, top + (index + 0.5) * size * 1.5), line, font=font(size), fill=COLORS[color], anchor="mm")
    return image


def color_items():
    others = lambda name: [other for other in COLORS if other != name]  # noqa: E731
    for name in ("red", "blue", "yellow"):
        image, _ = canvas(color=COLORS[name])
        yield f"color_{name}", "color", [image], "What color is this picture?" + WORD, [name], others(name)
    image, draw = canvas(896, 448)
    dot(draw, 224, 224, 150, "green")
    dot(draw, 672, 224, 150, "purple")
    yield ("color_left", "color", [image], "What color is the circle on the left?" + WORD, ["green"], ["purple"])


def shape_items():
    image, draw = canvas()
    polygon(draw, [(224, 60), (400, 380), (48, 380)], "blue")
    yield "shape_triangle", "shape", [image], "What shape is this?" + WORD, ["triangle"], ["square", "circle"]
    image, draw = canvas()
    draw.rectangle((40, 140, 408, 308), fill=COLORS["orange"])
    yield "shape_rectangle", "shape", [image], "What shape is this?" + WORD, ["rectangle"], ["triangle", "circle"]
    image, draw = canvas()
    dot(draw, 340, 110, 70, "red")
    draw.rectangle((50, 280, 190, 420), fill=COLORS["blue"])
    yield ("position_corner", "position", [image], "In which corner is the red circle: top left, top right, bottom "
           "left or bottom right?", ["top right", "top-right", "upper right"], ["left", "bottom"])
    image, draw = canvas(448, 896)
    dot(draw, 224, 180, 110, "black")
    draw.rectangle((114, 590, 334, 810), fill=COLORS["green"])
    yield ("position_above", "position", [image], "Which shape is at the top, the circle or the square?" + WORD,
           ["circle"], ["square"])


def count_items():
    spots = [(90, 90), (224, 110), (360, 80), (110, 240), (250, 250), (370, 230), (90, 370), (230, 380), (365, 365)]
    for count, words in ((3, "three"), (5, "five"), (8, "eight")):
        image, draw = canvas()
        for x, y in spots[:count]:
            dot(draw, x, y, 42, "blue")
        yield f"count_{count}", "count", [image], "How many circles are there?" + NUMBER, [str(count), words], []
    image, draw = canvas()
    for index, (x, y) in enumerate(spots[:7]):
        dot(draw, x, y, 42, "red" if index in (0, 2, 4, 5) else "green")
    yield "count_red", "count", [image], "How many circles are red?" + NUMBER, ["4", "four"], []


def object_items():
    for name, character, accepted in (("cat", "🐈", ["cat", "kitten"]), ("banana", "🍌", ["banana", "bananas"]),
                                      ("bicycle", "🚲", ["bicycle", "bike"]), ("umbrella", "☂", ["umbrella"]),
                                      ("elephant", "🐘", ["elephant"]), ("airplane", "✈", ["airplane", "plane", "aeroplane",
                                                                                          "aircraft", "jet"])):
        yield f"object_{name}", "object", [emoji(character)], "What is in this picture?" + WORD, accepted, []
    yield ("object_which", "object", [emoji("🍎"), emoji("🐕")], "Which picture shows an animal, the first or the "
           "second?" + WORD, ["second", "2", "2nd"], ["first"])


def text_items():
    yield ("text_word", "text", [written(["HARBOR"], 896, 448, 150)], "What does this say?" + EXACT, ["harbor"], [])
    yield ("text_code", "text", [written(["K7P-42X"], 896, 448, 150, "white", "blue")], "What is the code?" + EXACT,
           ["k7p-42x"], [])
    yield ("text_japanese", "text", [written(["出口は左です"], 896, 448, 120)], "What does this say? Answer with the "
           "Japanese text only.", ["出口は左です"], [])
    yield ("text_receipt", "text", [written(["Coffee    4.50", "Bagel    3.25", "Juice    5.10", "Total   12.85"], 672, 896,
                                            72)], "What is the total on this receipt?" + NUMBER, ["12.85"], [])
    image, draw = canvas(896, 672)
    for index, (label, value) in enumerate((("North", 30), ("South", 75), ("East", 50), ("West", 20))):
        left = 90 + index * 200
        draw.rectangle((left, 540 - value * 6, left + 130, 540), fill=COLORS["blue"])
        draw.text((left + 65, 590), label, font=font(48), fill="black", anchor="mm")
        draw.text((left + 65, 510 - value * 6), str(value), font=font(44), fill="black", anchor="mm")
    yield ("chart_highest", "chart", [image], "Which bar is the highest?" + WORD, ["south"], ["north", "east", "west"])
    yield "chart_value", "chart", [image], "What is the value for East?" + NUMBER, ["50", "fifty"], []


def size_items():
    yield ("size_tiny", "size", [canvas(64, 64, COLORS["green"])[0]], "What color is this picture?" + WORD, ["green"],
           ["blue", "yellow"])
    yield ("size_wide", "size", [written(["PLATFORM 9 CLOSED"], 1792, 640, 170)], "What does this say?" + EXACT,
           ["platform 9 closed"], [])
    yield ("size_tall", "size", [written(["OPEN", "MONDAY", "TO", "FRIDAY"], 640, 1792, 130)],
           "What is the last day of the week on which it is open?" + WORD,
           ["friday"], ["monday"])
    yield ("size_large", "size", [written(["Gate B27", "boards at 16:40"], 2016, 1512, 190)],
           "At what time does boarding start?" + EXACT, ["16:40", "4:40 pm"], [])
    yield ("fine_24px", "fine", [written(["Invoice 58213", "Due 14 March", "Contact: R. Okafor"], 896, 896, 24)],
           "What is the invoice number?" + NUMBER, ["58213"], [])
    yield ("fine_14px", "fine", [written(["Serial 90472", "Made in Osaka", "Batch QX-3"], 896, 896, 14)],
           "What is the serial number?" + NUMBER, ["90472"], [])


def drawn():
    for group in (color_items, shape_items, count_items, object_items, text_items, size_items):
        yield from group()


def data_url(image: Image.Image) -> str:
    stream = io.BytesIO()
    image.save(stream, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def build() -> list[dict[str, Any]]:
    items = []
    for name, category, images, question, accept, reject in drawn():
        parts = [*({"type": "image_url", "image_url": {"url": data_url(image)}} for image in images),
                 {"type": "text", "text": question}]
        items.append({"id": name, "category": category, "messages": [{"role": "user", "content": parts}],
                      "max_tokens": 256, "check": {"accept": accept, "reject": reject}})
    return items


def preview(path: Path) -> None:
    """All pictures on one sheet, each with its name, for a person to check."""

    cells = [(name if len(images) == 1 else f"{name} {index + 1}", image)
             for name, _, images, *_ in drawn() for index, image in enumerate(images)]
    sheet, draw = canvas(7 * 210, (len(cells) + 6) // 7 * 230, "#b0b0b0")
    for index, (name, image) in enumerate(cells):
        x, y = index % 7 * 210 + 5, index // 7 * 230 + 5
        small = image.copy()
        small.thumbnail((200, 195))
        sheet.paste(small, (x, y))
        draw.text((x, y + 198), f"{name} {image.width}x{image.height}", font=font(13), fill="black")
    sheet.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", type=Path, help="also write a sheet of all pictures")
    options = parser.parse_args()
    rows = build()
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"{OUTPUT}: {len(rows)} items, {OUTPUT.stat().st_size // 1024} KiB")
    if options.preview:
        preview(options.preview)
