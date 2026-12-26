"""Reģistrē jau augšupielādēto attēlu un ImageNet rezultātu ceļus Supabase."""

import json
import re
from pathlib import Path

from supabase_client import get_supabase

PREDICTIONS_PATH = Path(__file__).parent / "resnet_output" / "predictions.json"


# Izveido ierakstus tikai tiem attēliem, kuri ir prognožu failā.
def build_records(predictions):
    records = []
    for name, categories in predictions.items():
        if not re.fullmatch(r"image_[1-9]\d*\.jpg", name):
            raise ValueError(f"Nederīgs attēla nosaukums: {name}")

        stem = Path(name).stem
        records.append({
            "name": name,
            "image_path": f"images/{name}",
            "heatmap_path": f"heatmaps/{stem}_heatmap.npy",
            "overlay_path": f"overlays/{stem}_overlay.png",
            "predictions": categories,
        })
    return records


# Datubāzes funkcija sasaista attēlu ar tā rezultātu abās tabulās.
def main():
    predictions = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    records = build_records(predictions)
    if not records:
        raise ValueError("Prognožu fails ir tukšs.")

    get_supabase().rpc("save_imagenet_results", {"p_images": records}).execute()
    print(f"Saglabāti {len(records)} attēlu rezultāti.")


if __name__ == "__main__":
    main()
