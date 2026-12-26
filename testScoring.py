"""Salīdzina lokālās maskas ar viena spēles attēla siltumkarti."""

import argparse
from pathlib import Path

from PIL import Image

from script.calculateScore import calculate_similarity


# Vienu un to pašu masku novērtē pie četriem siltumkartes sliekšņiem.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_id", type=int)
    parser.add_argument("masks", nargs="+", type=Path)
    args = parser.parse_args()
    if args.image_id < 1:
        parser.error("Attēla numuram jābūt pozitīvam.")

    for path in args.masks:
        print(f"Maska {path}")
        with Image.open(path) as mask:
            for threshold in (0.4, 0.5, 0.6, 0.7):
                score = calculate_similarity(mask, args.image_id, threshold)
                print(f"Slieksnis {threshold:.1f}, līdzība {score:.2f} %")


if __name__ == "__main__":
    main()
