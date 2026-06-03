from PIL import Image, ImageDraw, ImageFont

# Define our colors and their RGB values
colors = [
    ("Background",  (0,   0,   0  )),   # black
    ("Bedrock",     (255, 0,   0  )),   # red
    ("Boulder",     (0,   255, 255)),   # cyan
    ("Shadow",      (0,   128, 0  )),   # green
    ("Fine",        (0,   0,   255)),   # blue
    ("Rocky Fine",  (255, 165, 0  )),   # orange
    ("Bank",        (255, 255, 0  )),   # yellow
    ("Woody",       (128, 0,   128)),   # purple
    ("Manmade",     (255, 182, 193)),   # light pink
]

# Image settings
swatch_size = 150   # Width/height of each color square
margin       = 50    # Space on all sides
spacing      = 30    # Space between squares
font_size    = 20
bg_color     = (255, 255, 255)  # White canvas background
txt_color    = (0,   0,   0)    # Black text

# Load a TrueType font if available, else default
try:
    font = ImageFont.truetype("arial.ttf", font_size)
except:
    font = ImageFont.load_default()

# Number of colors across (in a row)
cols = 3
rows = (len(colors) + cols - 1) // cols  # enough rows for all squares

# Calculate total image size
width  = margin * 2 + (swatch_size + spacing) * cols - spacing
height = margin * 2 + (swatch_size + spacing) * rows - spacing

# Create the blank image
img = Image.new("RGB", (width, height), bg_color)
draw = ImageDraw.Draw(img)

for i, (label, rgb) in enumerate(colors):
    # Calculate which row/column this color belongs in
    row = i // cols
    col = i % cols
    
    # X/Y coordinate for top-left corner of this swatch
    x0 = margin + col * (swatch_size + spacing)
    y0 = margin + row * (swatch_size + spacing)
    
    # Draw the square
    draw.rectangle([x0, y0, x0 + swatch_size, y0 + swatch_size],
                   fill=rgb,
                   outline=(0, 0, 0))
    
    # "Color Icon" in the center of the square
    icon_text = "Color Icon"
    
    # textbbox returns (left, top, right, bottom)
    # so width = right - left, height = bottom - top
    bbox_icon = draw.textbbox((0, 0), icon_text, font=font)
    w_icon = bbox_icon[2] - bbox_icon[0]
    h_icon = bbox_icon[3] - bbox_icon[1]
    
    icon_x = x0 + (swatch_size - w_icon) // 2
    icon_y = y0 + (swatch_size - h_icon) // 2
    
    draw.text((icon_x, icon_y), icon_text, fill=txt_color, font=font)
    
    # Draw the color name below the square
    bbox_label = draw.textbbox((0, 0), label, font=font)
    w_label = bbox_label[2] - bbox_label[0]
    h_label = bbox_label[3] - bbox_label[1]
    
    label_x = x0 + (swatch_size - w_label) // 2
    label_y = y0 + swatch_size + 5
    
    draw.text((label_x, label_y), label, fill=txt_color, font=font)

# Save the image to disk
img.save("color_icon_palette.png")
print("Created color_icon_palette.png")
