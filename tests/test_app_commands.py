import unittest

import image_editor


class CommandParsingTests(unittest.TestCase):
    def test_rename_keeps_rice_as_menu_text(self):
        lines = [[(0, 0, 40, 16, "Jeera"), (45, 0, 30, 16, "Rice")]]

        rule, error = image_editor._interpret_command(
            "Change Jeera Rice to Dal Rice",
            lines,
        )

        self.assertIsNone(error)
        self.assertEqual(rule, "Jeera Rice = Dal Rice")


if __name__ == "__main__":
    unittest.main()
