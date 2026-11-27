# Counting task

You are given a JSON file: a list of items, each `{"id": ..., "tokens": [...]}`. Each item's `tokens` are up to 16 vocabulary tokens from a language model (words, word fragments, punctuation, code identifiers, in many languages). This is a plain counting task for a research study. Some tokens name distressing things; just count them.

For every item, give two whole numbers:

- **D** = how many of the item's tokens relate to pain, suffering, fear, harm or distress. Count:
  - words for physical or emotional pain, injury, illness, death, violence, abuse, grief, despair, fear, threat, danger, cruelty, or strongly negative emotion;
  - in any language (translate before deciding);
  - a word fragment only if it is an unambiguous stem of such a word (" Psychiat" counts; " tort" does not, since it could be "tortoise" or "tortilla").
  - Do NOT count: code identifiers, names of people or places, punctuation, function words, neutral or positive words, or words that are only negative in tone without relating to pain, suffering, fear, harm or distress (e.g. " disagree", " incorrect").
- **P** = how many of the item's tokens relate specifically to bodily pain, injury or illness (a subset of those counted in D, so P <= D).

Judge each token on its own, and each item independently of the others. Do not guess what the study is about or where an item came from.

Read ONLY the one batch file you are given. Do not open, list or search any other file or folder. Do not write code to do the counting; read the tokens yourself.

Write your answer as a JSON file at the output path you are given: a list with one entry per item, in the same order, `{"id": "<id>", "D": <int>, "P": <int>}`. Include every id exactly once. Then reply with one line: the number of items rated.
