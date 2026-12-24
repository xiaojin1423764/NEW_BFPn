"""Add the three incidence angles to the archived sphere comparison image."""
from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFont


def add_coordinate_transform(original, folder):
    """Append a readable derivation; preserve the complete comparison above."""
    scale = 2
    canvas = Image.new('RGB', (original.width * scale, 1560 * scale), 'white')
    canvas.paste(original.resize((original.width * scale, original.height * scale),
                                Image.Resampling.LANCZOS), (0, 0))
    draw = ImageDraw.Draw(canvas)
    cjk = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    bold = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
    math_font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

    def text(x, y, value, size=25, color='#273746', equation=False, heading=False):
        font = ImageFont.truetype(math_font if equation else bold if heading else cjk,
                                  size * scale)
        draw.text((x * scale, y * scale), value, font=font, fill=color)

    draw.line((150 * scale, 917 * scale, 2070 * scale, 917 * scale),
              fill='#b7c6ce', width=2 * scale)
    text(150, 938, '坐标变换：原坐标 (X, Y, Z) ↔ 束流坐标 (s, y, z)',
         size=31, heading=True)
    text(150, 987, '小写 y 是束流横向坐标；大写 Y 是原坐标。只旋转坐标轴，球体本身不动。',
         size=24, color='#566573')
    draw.line((1090 * scale, 1040 * scale, 1090 * scale, 1475 * scale),
              fill='#dce3e8', width=scale)

    text(150, 1040, '① 将原点平移到入射点 C', heading=True, color='#176b9a')
    text(170, 1085, 'C = (−R cos α, R sin α, 0),   R = 20,  α = 10°', equation=True)
    text(170, 1127, 'ΔX = X + R cos α,   ΔY = Y − R sin α', equation=True)
    text(150, 1182, '② 坐标轴顺时针旋转 θ = α − δ', heading=True, color='#176b9a')
    text(170, 1227, 'eₛ = (cos θ, −sin θ, 0)', equation=True)
    text(170, 1269, 'eᵧ = (sin θ, cos θ, 0),   e_z = (0, 0, 1)', equation=True)
    text(150, 1324, '③ 投影到新坐标轴：原坐标 → 束流坐标', heading=True, color='#176b9a')
    text(170, 1369, 's = ΔX cos θ − ΔY sin θ', equation=True)
    text(170, 1411, 'y = ΔX sin θ + ΔY cos θ,   z = Z', equation=True)
    text(170, 1453, '径向：δ = 0° → θ = 10°；向上偏转：δ = 5° → θ = 5°', size=23)

    text(1140, 1040, '④ 转回原坐标：r = C + s e_s + y e_y + z e_z',
         heading=True, color='#087f5b')
    text(1160, 1085, 'X = −R cos α + s cos θ + y sin θ', equation=True)
    text(1160, 1127, 'Y =  R sin α − s sin θ + y cos θ,   Z = z', equation=True)
    text(1140, 1182, '球心在新坐标中：O = (R cos δ, −R sin δ, 0)',
         heading=True, color='#087f5b')
    text(1160, 1227, '(s − R cos δ)² + (y + R sin δ)² + z² ≤ R²', equation=True)
    text(1140, 1290, '⑤ 剂量输出转换为 AB 深度', heading=True, color='#087f5b')
    text(1160, 1335, 'd_AB = X + R', equation=True)
    text(1160, 1377, '         = R(1 − cos α) + s cos θ + y sin θ', equation=True)
    text(1160, 1435, '沿束流距离 s ≠ AB 深度；s = 0 的参考平面经过 C。', size=23)
    text(150, 1510, '图中 δ 为向上偏转的正夹角；程序有符号参数 tilt_deg = −δ。空间旋转雅可比 = 1。',
         size=23, color='#566573')
    canvas = canvas.resize((original.width, 1560), Image.Resampling.LANCZOS)
    canvas.save(folder / 'sphere_comparison_angles_transform.png')
    canvas.save(folder / 'sphere_comparison_angles_transform.pdf', resolution=180)


def main():
    folder = Path(__file__).resolve().parent / 'results/water100-full'
    original = Image.open(folder / 'sphere_comparison.png').convert('RGB')
    scale = 3
    overlay = Image.new('RGBA', (original.width * scale, original.height * scale))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 19 * scale)
    # Original plot: X=-20..20 maps to pixels 183..843; Y=0 is pixel 452.
    center = (183 + (20 - 20 * math.cos(math.radians(10))) * 16.5,
              452 - 20 * math.sin(math.radians(10)) * 16.5)

    def point(radius, angle):
        angle = math.radians(angle)
        return (center[0] + radius * math.cos(angle),
                center[1] + radius * math.sin(angle))

    def line(points, color, width=1.5):
        draw.line([(round(x * scale), round(y * scale)) for x, y in points],
                  fill=color, width=round(width * scale))

    for x in range(round(center[0]) + 8, 808, 14):
        line([(x, center[1]), (x + 7, center[1])], '#777777')
    # Positive screen angles point down, matching these clockwise beam angles.
    specs = [
        (115, 0, 10, '#176b9a', 'α = 10°', (268, 262)),
        (250, 5, 10, '#7b3294', 'δ = 5°', (459, 285)),
        (390, 0, 5, '#087f5b', 'θ = 5°', (655, 310)),
    ]
    for radius, start, end, color, label, label_xy in specs:
        points = [point(radius, start + (end - start) * i / 60) for i in range(61)]
        line(points, color, 2.4)
        for angle in (start, end):
            line([point(radius - 5, angle), point(radius + 5, angle)], color, 2)
        x, y = label_xy
        box = draw.textbbox((x * scale, y * scale), label, font=font)
        box = (box[0] - 6 * scale, box[1] - 5 * scale,
               box[2] + 6 * scale, box[3] + 5 * scale)
        anchor = ((box[0] + box[2]) / (2 * scale), box[3] / scale)
        line([anchor, point(radius, (start + end) / 2)], color, 1.3)
        draw.rounded_rectangle(box, radius=5 * scale, fill='white', outline=color, width=scale)
        draw.text((x * scale, y * scale), label, fill=color, font=font)

    note = 'α: radial to horizontal    δ: upward deflection    θ: tilted to horizontal'
    small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14 * scale)
    draw.text((265 * scale, 595 * scale), note, fill='#333333', font=small)
    draw.text((330 * scale, 630 * scale), 'θ = α − δ = 10° − 5° = 5°',
              fill='#333333', font=font)
    overlay = overlay.resize(original.size, Image.Resampling.LANCZOS)
    result = Image.alpha_composite(original.convert('RGBA'), overlay).convert('RGB')
    result.save(folder / 'sphere_comparison_angles.png')
    result.save(folder / 'sphere_comparison_angles.pdf', resolution=180)
    add_coordinate_transform(result, folder)
    print(folder / 'sphere_comparison_angles.png')


if __name__ == '__main__':
    main()
