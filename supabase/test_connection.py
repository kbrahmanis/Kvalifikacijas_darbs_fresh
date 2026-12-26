import sys
from pathlib import Path


# Nolasa tikai vienu ierakstu, lai pārbaudītu piekļuvi attēlu tabulai.
def main():
    # Palaižot šo failu tieši, Python vispirms meklē moduļus mapē supabase.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from supabase_client import get_supabase

    response = get_supabase().table("images").select("name").limit(1).execute()
    if response.data:
        print("Attēlu tabula ir pieejama.")
    else:
        print("Vaicājums izpildīts, bet neviens attēls nav pieejams.")


if __name__ == "__main__":
    main()
