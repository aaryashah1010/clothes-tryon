"""CPU-only fixture geometry checks; no model or provider SDK."""

import unittest

from PIL import Image, ImageDraw

from .build_test_bundle import prepare_camera_frame


class InputTests(unittest.TestCase):
    def test_portrait_preserves_head_and_hem(self):
        photo = Image.new("RGB", (240, 640), "white")
        draw = ImageDraw.Draw(photo)
        draw.rectangle((0, 0, 239, 79), fill=(255, 0, 0))
        draw.rectangle((0, 560, 239, 639), fill=(0, 0, 255))
        frame = prepare_camera_frame(photo, (768, 432))
        self.assertEqual(frame.size, (768, 432))
        self.assertEqual(frame.getpixel((384, 10)), (255, 0, 0))
        self.assertEqual(frame.getpixel((384, 420)), (0, 0, 255))
        self.assertEqual(frame.getpixel((0, 216)), (128, 128, 128))

    def test_wide_photo_preserves_both_sides(self):
        photo = Image.new("RGB", (1200, 200), "white")
        draw = ImageDraw.Draw(photo)
        draw.rectangle((0, 0, 99, 199), fill=(255, 0, 0))
        draw.rectangle((1100, 0, 1199, 199), fill=(0, 0, 255))
        frame = prepare_camera_frame(photo, (768, 432))
        self.assertEqual(frame.getpixel((5, 216)), (255, 0, 0))
        self.assertEqual(frame.getpixel((760, 216)), (0, 0, 255))


if __name__ == "__main__":
    unittest.main()
