import os
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

load_dotenv(Path(__file__).with_name(".env"))


# Savienojumu izveido tikai pirmajā pieprasījumā un izmanto atkārtoti.
@cache
def get_supabase():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise RuntimeError("Trūkst SUPABASE_URL vai SUPABASE_SECRET_KEY.")
    return create_client(url, key)


# Pēc attēla nosaukuma atrod prognozes vai vajadzīgā faila adresi.
def get_imagenet_result(image_name, field):
    # Piemēram, failam image_3.jpg datubāzē var būt cits ID, piemēram, 42.
    response = (
        get_supabase().table("imagenet_results")
        # images!inner sasaista rezultātu ar attēlu.
        .select(f"{field},images!inner(name)")
        .eq("images.name", image_name)
        .limit(1)
        .execute()
    )
    if not response.data:
        raise FileNotFoundError(image_name)
    return response.data[0][field]
