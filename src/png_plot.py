"""Minimal standard-library PNG plotting, used when matplotlib is missing.

Provides a pixel canvas with lines, filled/hatched rectangles, square
markers, a 5x7 bitmap font (upper case), simple axes, and a PNG writer.
"""
import struct
import zlib

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (205, 205, 205)

# 5x7 glyphs, one int per row (top to bottom), bit 4 = leftmost pixel.
FONT = {
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    " ": (0, 0, 0, 0, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 0x0C, 0x0C),
    ",": (0, 0, 0, 0, 0x0C, 0x04, 0x08),
    ":": (0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0),
    "-": (0, 0, 0, 0x1F, 0, 0, 0),
    "=": (0, 0, 0x1F, 0, 0x1F, 0, 0),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "/": (0, 0x01, 0x02, 0x04, 0x08, 0x10, 0),
}


class Canvas:
    """RGB pixel buffer with a few drawing primitives."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (3 * w * h))

    def set(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = 3 * (y * self.w + x)
            self.px[i:i + 3] = bytes(c)

    def fill(self, x0, y0, x1, y1, c):
        for y in range(min(y0, y1), max(y0, y1) + 1):
            for x in range(min(x0, x1), max(x0, x1) + 1):
                self.set(x, y, c)

    def hatch(self, x0, y0, x1, y1, spacing=6, c=BLACK):
        """Diagonal '///' hatching inside a rectangle."""
        for y in range(min(y0, y1), max(y0, y1) + 1):
            for x in range(min(x0, x1), max(x0, x1) + 1):
                if (x + y) % spacing == 0:
                    self.set(x, y, c)

    def line(self, x0, y0, x1, y1, c=BLACK, width=1, dash=0):
        """Bresenham line; dash > 0 draws dash-pixel on/off segments."""
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        k = 0
        while True:
            if not dash or (k // dash) % 2 == 0:
                for a in range(width):
                    for b in range(width):
                        self.set(x0 + a - width // 2, y0 + b - width // 2, c)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            k += 1

    def rect(self, x0, y0, x1, y1, c=BLACK):
        self.line(x0, y0, x1, y0, c)
        self.line(x1, y0, x1, y1, c)
        self.line(x1, y1, x0, y1, c)
        self.line(x0, y1, x0, y0, c)

    def square(self, x, y, half, filled=True):
        self.fill(x - half, y - half, x + half, y + half, BLACK)
        if not filled:
            self.fill(x - half + 1, y - half + 1, x + half - 1, y + half - 1,
                      WHITE)

    def text(self, x, y, s, scale=1, align="left", vertical=False, c=BLACK):
        """Draw upper-cased text. (x, y) is the top-left anchor (horizontal)
        or the bottom-left anchor reading upward (vertical)."""
        s = s.upper()
        length = len(s) * 6 * scale - scale
        off = {"left": 0, "center": length // 2, "right": length}[align]
        for n, ch in enumerate(s):
            rows = FONT.get(ch, FONT[" "])
            for r, bits in enumerate(rows):
                for col in range(5):
                    if (bits >> (4 - col)) & 1:
                        u = n * 6 * scale + col * scale - off
                        v = r * scale
                        for a in range(scale):
                            for b in range(scale):
                                if vertical:
                                    self.set(x + v + b, y - u - a, c)
                                else:
                                    self.set(x + u + a, y + v + b, c)

    def save(self, path):
        stride = 3 * self.w
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type: none
            raw += self.px[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Axes:
    """Maps data coordinates into a pixel box and draws frame and labels."""

    def __init__(self, cv, box, xlim, ylim):
        self.cv = cv
        self.l, self.t, self.r, self.b = box
        self.xlim, self.ylim = xlim, ylim

    def to_px(self, x, y):
        (x0, x1), (y0, y1) = self.xlim, self.ylim
        px = self.l + (x - x0) / (x1 - x0) * (self.r - self.l)
        py = self.b - (y - y0) / (y1 - y0) * (self.b - self.t)
        return int(round(px)), int(round(py))

    def frame(self, xticks, yticks, xfmt="{:.1f}", yfmt="{:.2f}"):
        cv = self.cv
        for y in yticks:
            _, py = self.to_px(self.xlim[0], y)
            cv.line(self.l, py, self.r, py, GRAY)
            cv.line(self.l - 5, py, self.l, py)
            cv.text(self.l - 8, py - 3, yfmt.format(y), align="right")
        for x in xticks:
            px, _ = self.to_px(x, self.ylim[0])
            cv.line(px, self.b, px, self.b + 5)
            cv.text(px, self.b + 9, xfmt.format(x), align="center")
        cv.rect(self.l, self.t, self.r, self.b)

    def labels(self, title, xlabel, ylabel):
        cv = self.cv
        cx = (self.l + self.r) // 2
        cv.text(cx, self.t - 16, title, align="center")
        cv.text(cx, self.b + 24, xlabel, align="center")
        cv.text(self.l - 55, (self.t + self.b) // 2, ylabel, align="center",
                vertical=True)
