from PIL import Image
import numpy as np

# Open the standard Peppers image.
with Image.open("images/4.2.07.tiff") as image:
    image = image.convert("RGB")

    # Convert the image into an array of pixel values.
    pixels = np.array(image)

    print("Image size:", image.size)
    print("Color mode:", image.mode)
    print("Array shape:", pixels.shape)
    print("First pixel [R, G, B]:", pixels[0, 0])

    # Save a lossless PNG copy for the project.
    image.save("peppers.png")

# Check that saving did not change any pixel values.
with Image.open("peppers.png") as saved_image:
    saved_pixels = np.array(saved_image.convert("RGB"))

print("PNG pixels match:", np.array_equal(pixels, saved_pixels))
print("Saved as peppers.png")