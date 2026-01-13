import re
from spellchecker import SpellChecker


class SpellCheckerAgent:
    def __init__(self, language='en'):
        try:
            self.spell = SpellChecker(language=language)
            self.language = language
        except Exception:
            self.spell = SpellChecker(language='en')
            self.language = 'en'

    def detect(self, text: str) -> dict:
        words = re.findall(r'\b[a-zA-Z]+\b', text)
        words_lower = [w.lower() for w in words]

        try:
            misspelled = self.spell.unknown(words_lower)
            corrections = {w: self.spell.correction(w) for w in misspelled}
        except Exception:
            misspelled = set()
            corrections = {}

        return {
            "misspelled": list(misspelled),
            "corrections": corrections,
            "language": self.language
        }
