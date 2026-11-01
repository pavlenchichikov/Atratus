"""
Generates the native multi-resolution icon for Atratus executables.
Aesthetic matches assets/atratus-banner.svg:
- Deep oceanic black background (#05080f / #081320)
- Neon cyan & mint gradient (#19e6d6 -> #2dffa6)
- Sharp geometric 'A' monogram with cyber-quant styling and corner brackets
"""
import os

from PIL import Image, ImageDraw, ImageFilter


def create_atratus_icon():
    size = 1024

    # 1. Base Squircle / Rounded Rectangle
    mask = Image.new("L", (size, size), 0)
    draw_mask = ImageDraw.Draw(mask)
    margin = 48
    radius = 210
    draw_mask.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=radius,
        fill=255,
    )

    # Dark background gradient
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    draw_bg = ImageDraw.Draw(bg)
    for y in range(size):
        ratio = y / float(size)
        r = int(5 + ratio * 3)
        g = int(18 - ratio * 10)
        b = int(32 - ratio * 18)
        draw_bg.line([(0, y), (size, y)], fill=(r, g, b, 255))

    # Radial ambient teal glow in center
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw_glow = ImageDraw.Draw(glow)
    cx, cy = size // 2, size // 2 - 20
    for r in range(450, 0, -10):
        alpha = int(45 * (1.0 - (r / 450.0) ** 1.3))
        draw_glow.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            fill=(25, 230, 214, alpha),
        )
    glow = glow.filter(ImageFilter.GaussianBlur(25))
    bg = Image.alpha_composite(bg, glow)

    # High-tech subtle grid lines
    grid = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw_grid = ImageDraw.Draw(grid)
    for step in range(120, size - 120, 64):
        draw_grid.line([(100, step), (size - 100, step)], fill=(30, 230, 196, 12), width=1)
        draw_grid.line([(step, 100), (step, size - 100)], fill=(30, 230, 196, 12), width=1)
    bg = Image.alpha_composite(bg, grid)

    # 2. Geometric 'A' Monogram
    apex_x, apex_y = 512, 210
    inner_apex_y = 400

    left_foot_outer = (240, 790)
    left_foot_inner = (370, 790)

    right_foot_outer = (784, 790)
    right_foot_inner = (654, 790)

    # Glow layer for letter 'A'
    emblem_glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw_eg = ImageDraw.Draw(emblem_glow)

    poly_full = [
        (apex_x, apex_y - 10),
        (right_foot_outer[0] + 10, right_foot_outer[1] + 10),
        (right_foot_inner[0], right_foot_inner[1]),
        (apex_x, inner_apex_y),
        (left_foot_inner[0], left_foot_inner[1]),
        (left_foot_outer[0] - 10, left_foot_outer[1] + 10),
    ]
    draw_eg.polygon(poly_full, fill=(45, 255, 166, 110))
    emblem_glow = emblem_glow.filter(ImageFilter.GaussianBlur(35))
    bg = Image.alpha_composite(bg, emblem_glow)

    # Crisp Vector Letter 'A'
    emblem = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw_emb = ImageDraw.Draw(emblem)

    # Left Wing (Cyan -> Mint)
    for i in range(120):
        t0 = i / 120.0
        t1 = (i + 1) / 120.0

        x_out_0 = apex_x + (left_foot_outer[0] - apex_x) * t0
        y_out_0 = apex_y + (left_foot_outer[1] - apex_y) * t0
        x_out_1 = apex_x + (left_foot_outer[0] - apex_x) * t1
        y_out_1 = apex_y + (left_foot_outer[1] - apex_y) * t1

        x_in_0 = apex_x + (left_foot_inner[0] - apex_x) * t0
        y_in_0 = inner_apex_y + (left_foot_inner[1] - inner_apex_y) * t0
        x_in_1 = apex_x + (left_foot_inner[0] - apex_x) * t1
        y_in_1 = inner_apex_y + (left_foot_inner[1] - inner_apex_y) * t1

        r = int(22 + t0 * 18)
        g = int(210 + t0 * 42)
        b = int(225 - t0 * 60)
        draw_emb.polygon(
            [(x_out_0, y_out_0), (x_out_1, y_out_1), (x_in_1, y_in_1), (x_in_0, y_in_0)],
            fill=(r, g, b, 255),
        )

    # Right Wing (Mint -> Neon Emerald)
    for i in range(120):
        t0 = i / 120.0
        t1 = (i + 1) / 120.0

        x_out_0 = apex_x + (right_foot_outer[0] - apex_x) * t0
        y_out_0 = apex_y + (right_foot_outer[1] - apex_y) * t0
        x_out_1 = apex_x + (right_foot_outer[0] - apex_x) * t1
        y_out_1 = apex_y + (right_foot_outer[1] - apex_y) * t1

        x_in_0 = apex_x + (right_foot_inner[0] - apex_x) * t0
        y_in_0 = inner_apex_y + (right_foot_inner[1] - inner_apex_y) * t0
        x_in_1 = apex_x + (right_foot_inner[0] - apex_x) * t1
        y_in_1 = inner_apex_y + (right_foot_inner[1] - inner_apex_y) * t1

        r = int(35 + t0 * 10)
        g = int(245 + t0 * 10)
        b = int(185 - t0 * 40)
        draw_emb.polygon(
            [(x_out_0, y_out_0), (x_out_1, y_out_1), (x_in_1, y_in_1), (x_in_0, y_in_0)],
            fill=(r, g, b, 255),
        )

    # Center Apex Divider / Facet
    draw_emb.line([(apex_x, apex_y), (apex_x, inner_apex_y)], fill=(255, 255, 255, 220), width=4)

    # High-tech Crossbar (Horizontal Quant Bar / Candlestick)
    bar_y = 560
    bar_h = 58
    bar_left = 345
    bar_right = 679

    # Glowing crossbar
    draw_emb.rounded_rectangle(
        [bar_left, bar_y, bar_right, bar_y + bar_h],
        radius=14,
        fill=(10, 28, 42, 240),
        outline=(45, 255, 166, 255),
        width=5,
    )

    # Inner core pulse inside crossbar
    draw_emb.rounded_rectangle(
        [bar_left + 16, bar_y + 16, bar_right - 16, bar_y + bar_h - 16],
        radius=8,
        fill=(45, 255, 166, 230),
    )

    # Candlestick accent wick above and below crossbar
    draw_emb.line([(512, bar_y - 28), (512, bar_y)], fill=(45, 255, 166, 230), width=6)
    draw_emb.line([(512, bar_y + bar_h), (512, bar_y + bar_h + 28)], fill=(45, 255, 166, 230), width=6)

    # Apex glowing diamond node
    diamond_size = 22
    draw_emb.polygon(
        [
            (apex_x, apex_y - diamond_size),
            (apex_x + diamond_size, apex_y),
            (apex_x, apex_y + diamond_size),
            (apex_x - diamond_size, apex_y),
        ],
        fill=(255, 255, 255, 255),
    )

    bg = Image.alpha_composite(bg, emblem)

    # 3. Outer Neon Border & Cyber Tech Corner Brackets
    border = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw_border = ImageDraw.Draw(border)

    # Subtle squircle border
    draw_border.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=radius,
        outline=(30, 230, 196, 120),
        width=5,
    )

    # Tech brackets in 4 corners
    b_len = 70
    b_thick = 7
    c_color = (45, 255, 166, 240)
    in_pad = 70

    # Top-Left
    draw_border.line([(in_pad, in_pad + b_len), (in_pad, in_pad)], fill=c_color, width=b_thick)
    draw_border.line([(in_pad, in_pad), (in_pad + b_len, in_pad)], fill=c_color, width=b_thick)

    # Top-Right
    draw_border.line([(size - in_pad, in_pad + b_len), (size - in_pad, in_pad)], fill=c_color, width=b_thick)
    draw_border.line([(size - in_pad, in_pad), (size - in_pad - b_len, in_pad)], fill=c_color, width=b_thick)

    # Bottom-Left
    draw_border.line([(in_pad, size - in_pad - b_len), (in_pad, size - in_pad)], fill=c_color, width=b_thick)
    draw_border.line([(in_pad, size - in_pad), (in_pad + b_len, size - in_pad)], fill=c_color, width=b_thick)

    # Bottom-Right
    draw_border.line([(size - in_pad, size - in_pad - b_len), (size - in_pad, size - in_pad)], fill=c_color, width=b_thick)
    draw_border.line([(size - in_pad, size - in_pad), (size - in_pad - b_len, size - in_pad)], fill=c_color, width=b_thick)

    # Corner bracket glow
    border_glow = border.filter(ImageFilter.GaussianBlur(10))
    bg = Image.alpha_composite(bg, border_glow)
    bg = Image.alpha_composite(bg, border)

    # Apply rounded squircle mask to the entire composition
    final = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    final.paste(bg, (0, 0), mask=mask)

    return final


if __name__ == "__main__":
    icon_img = create_atratus_icon()
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # Save high-res master PNG
    png_path = os.path.join(out_dir, "app_icon.png")
    icon_img.save(png_path, format="PNG")
    print(f"Saved high-res PNG to {png_path}")

    # Generate multi-resolution .ico containing 16, 24, 32, 48, 64, 128, 256
    ico_path = os.path.join(out_dir, "app.ico")
    icon_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    icon_img.save(ico_path, format="ICO", sizes=icon_sizes)
    print(f"Saved multi-resolution ICO to {ico_path} with sizes: {icon_sizes}")
