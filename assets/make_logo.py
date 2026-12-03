"""Draws assets/logo.png (an original ReviewSense mark) with Pillow.

Run:  python assets/make_logo.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SIZE = 512
SCALE = 4                      # draw large, then shrink for smooth edges
S = SIZE * SCALE
OUT = Path(__file__).resolve().parent / "logo.png"


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def gradient_color(t):
    stops = [(56, 189, 248), (139, 92, 246), (236, 72, 153)]    # cyan -> violet -> pink
    if t < 0.5:
        return lerp(stops[0], stops[1], t / 0.5)
    return lerp(stops[1], stops[2], (t - 0.5) / 0.5)


def main():
    image = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    center, radius, width = S // 2, int(S * 0.44), int(S * 0.055)

    # Gradient ring, drawn as many short arcs
    steps = 360
    for i in range(steps):
        color = gradient_color(1 - abs(2 * i / steps - 1)) + (255,)   # symmetric: no seam
        draw.arc([center - radius, center - radius, center + radius, center + radius],
                 start=i - 90, end=i - 88, fill=color, width=width)

    # Inner dark disc
    inner = radius - width - int(S * 0.02)
    draw.ellipse([center - inner, center - inner, center + inner, center + inner], fill=(11, 17, 48, 255))

    # News page
    page_w, page_h = int(S * 0.34), int(S * 0.42)
    left, top = center - int(page_w * 0.62), center - page_h // 2
    draw.rounded_rectangle([left, top, left + page_w, top + page_h], radius=int(S * 0.03),
                           fill=(226, 232, 255, 255))
    line_x0, line_x1 = left + int(page_w * 0.14), left + page_w - int(page_w * 0.14)
    draw.rounded_rectangle([line_x0, top + int(page_h * 0.12), line_x1, top + int(page_h * 0.22)],
                           radius=int(S * 0.01), fill=(139, 92, 246, 255))
    for k in range(4):
        y = top + int(page_h * (0.34 + k * 0.13))
        end = line_x1 if k % 2 == 0 else line_x1 - int(page_w * 0.22)
        draw.rounded_rectangle([line_x0, y, end, y + int(page_h * 0.055)], radius=int(S * 0.008),
                               fill=(120, 132, 190, 255))

    # Magnifying glass
    lens_r = int(S * 0.12)
    lens_cx, lens_cy = center + int(S * 0.12), center + int(S * 0.09)
    handle = [(lens_cx + int(lens_r * 0.7), lens_cy + int(lens_r * 0.7)),
              (lens_cx + int(lens_r * 1.65), lens_cy + int(lens_r * 1.65))]
    draw.line(handle, fill=(34, 211, 238, 255), width=int(S * 0.045))
    draw.ellipse([lens_cx - lens_r, lens_cy - lens_r, lens_cx + lens_r, lens_cy + lens_r],
                 fill=(34, 211, 238, 70), outline=(34, 211, 238, 255), width=int(S * 0.03))
    # Check mark inside the lens
    check = [(lens_cx - int(lens_r * 0.45), lens_cy), (lens_cx - int(lens_r * 0.1), lens_cy + int(lens_r * 0.35)),
             (lens_cx + int(lens_r * 0.5), lens_cy - int(lens_r * 0.35))]
    draw.line(check, fill=(255, 255, 255, 255), width=int(S * 0.025), joint="curve")

    # Soft glow behind everything
    glow = image.filter(ImageFilter.GaussianBlur(S * 0.02))
    result = Image.alpha_composite(glow, image).resize((SIZE, SIZE), Image.LANCZOS)
    result.save(OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
