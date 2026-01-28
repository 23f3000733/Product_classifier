# Data Collection Guidelines 📸

## Target Dataset Size

| Class | Minimum | Recommended | Ideal |
|-------|---------|-------------|-------|
| Per class | 50 | 100-150 | 200+ |
| **Total** | 400 | 800-1200 | 1600+ |

## Image Capture Tips

### ✅ Do's

1. **Varied Angles**: Capture from front, slight left/right, top-down
2. **Different Lighting**: Natural light, indoor light, slightly dim
3. **Multiple Distances**: Close-up, medium, and further away
4. **Various Backgrounds**: Table, shelf, floor, hand-held
5. **Product Variations**: Different brands within the same category

### ❌ Don'ts

1. **Avoid Blur**: Make sure focus is on the product
2. **No Cropped Products**: Entire product should be visible
3. **Avoid Multiple Products**: One product per image for now
4. **No Extreme Angles**: Very top-down or side angles

## Folder Structure

```
data/raw/
├── rice/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── atta/
│   ├── img_001.jpg
│   └── ...
├── dal/
├── oil/
├── biscuits/
├── snacks/
├── cold_drinks/
└── masala/
```

## Naming Convention

- Use lowercase folder names
- Use consistent naming: `img_XXX.jpg` or descriptive names
- Avoid spaces in filenames (use underscores)

## Image Specifications

- **Format**: JPG or PNG
- **Minimum Size**: 224x224 pixels
- **Recommended**: 500x500 to 1000x1000 pixels
- **Aspect Ratio**: Any (will be resized during preprocessing)

## Sample Capture Session

For each product type, aim to capture:
- 3-4 different brands
- 2-3 angles per brand
- 2-3 lighting conditions
- 2-3 backgrounds

This gives you ~36-48 images per product category with good variety!
