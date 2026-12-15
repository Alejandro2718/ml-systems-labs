import random
import re
import string

LEET = {'a': '4', 'e': '3', 'i': '1', 'o': '0', 's': '5', 't': '7'}
TYPO_RATES = [0, 0.02, 0.05, 0.1]
LEET_RATES = [0, 0.1, 0.25, 0.5]
SPACING_RATES = [0, 0.1, 0.25, 0.5]


def typos(text, rate, generator):
    characters, result, index = list(text), [], 0
    while index < len(characters):
        character = characters[index]
        if character.isalpha() and generator.random() < rate:
            operation = generator.choice(['delete', 'swap', 'replace'])
            if operation == 'swap' and index + 1 < len(characters):
                result += [characters[index + 1], character]
                index += 2
                continue
            if operation == 'replace':
                result.append(generator.choice(string.ascii_lowercase))
        else:
            result.append(character)
        index += 1
    return ''.join(result)


def leetspeak(text, rate, generator):
    return ''.join(LEET[c.lower()] if c.lower() in LEET and generator.random() < rate else c for c in text)


def spacing(text, rate, generator):
    return re.sub(r'[A-Za-z]{3,}', lambda m: ' '.join(m.group()) if generator.random() < rate else m.group(), text)


def uppercase(text, rate, generator):
    return text.upper() if rate else text


CORRUPTIONS = [('typos', TYPO_RATES, typos), ('leetspeak', LEET_RATES, leetspeak),
               ('spacing', SPACING_RATES, spacing), ('uppercase', [0, 1], uppercase)]


def corrupt(texts, function, rate, seed):
    generator = random.Random(seed)
    return [function(text, rate, generator) for text in texts]
