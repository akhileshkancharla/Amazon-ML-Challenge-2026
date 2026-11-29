import unittest

from src.ber.core import grams, views
from src.ber.retrieval import _tokens
from src.ber.slim_lexical import fields


class SlimLexicalFieldsTest(unittest.TestCase):
    def test_retained_fields_equal_original_views(self):
        examples = (
            ("Acme LLC", "101 N Main St, Springfield"),
            ("श्री गणेश ट्रेडर्स", "१२ मुख्य मार्ग, पुणे"),
            ("தமிழ் நிறுவனம்", "12 பிரதான சாலை, சென்னை"),
            ("Étoile SARL", "17 rue de l'Église, Lyon"),
            ("A & B Pvt. Ltd.", "Plot 7/12, Sector 4"),
        )
        for name, address in examples:
            with self.subTest(name=name):
                v = views(name, address)
                expected = (
                    "",
                    " ".join(grams(str(v["address"]), (4, 5))),
                    "", "",
                    " ".join(grams(str(v["translit_name"]), (4, 5))) + " " +
                    " ".join(grams(str(v["translit_address"]), (5,))),
                    " ".join(_tokens(str(v["name"]), "n") + _tokens(str(v["address"]), "a")),
                    " ".join("d" + n for n in v["numbers"]),
                )
                self.assertEqual(fields(name, address), expected)


if __name__ == "__main__":
    unittest.main()
