from io import BytesIO

import numpy as np
from PIL import Image

from supabase_client import get_imagenet_result, get_supabase


# Ielādē pikseļu nozīmīguma vērtības. Krāsainais PNG attēls paredzēts tikai apskatei.
def load_heatmap(image_id):
    image_name = f"image_{image_id}.jpg"
    path = get_imagenet_result(image_name, "heatmap_path")
    data = get_supabase().storage.from_("heatmaps").download(path)
    return np.load(BytesIO(data), allow_pickle=False).astype(np.float32)


# Aprēķina iezīmējuma un siltumkartes pārklāšanos pēc Dice formulas un atgriež procentus.
def calculate_similarity(user_image, user_image_id, threshold=0.4):
    heatmap = load_heatmap(user_image_id)

    # Negatīvās vērtības pielīdzina nullei un pārējās izsaka kā daļu no lielākās vērtības.
    heatmap = np.clip(heatmap, 0, None)

    max_value = np.max(heatmap)

    if max_value > 0:
        heatmap = heatmap / max_value

    # Tuvākā kaimiņa metode saglabā asas kontūras, mainot iezīmējuma izmēru.
    user_image = user_image.convert("L")
    user_image = user_image.resize(
        (heatmap.shape[1], heatmap.shape[0]),
        Image.Resampling.NEAREST
    )

    # Melnbaltajā maskā par iezīmētiem uzskata gaišos pikseļus (128–255).
    user_mask = np.array(user_image) > 127

    # Pēc noklusējuma ieskaita vietas, kuras sasniedz vismaz 40 % no kartes maksimuma.
    ai_mask = heatmap >= threshold

    # Kopīgos pikseļus ieskaita abos laukumos, tāpēc skaitītājā to skaitu divkāršo.
    intersection = np.logical_and(user_mask, ai_mask).sum()

    user_area = user_mask.sum()
    ai_area = ai_mask.sum()

    denominator = user_area + ai_area

    # Divas tukšas maskas spēlē dod nulli punktu. Tas novērš arī dalīšanu ar nulli.
    score = (
        2 * intersection / denominator
        if denominator > 0 else 0
    )

    print(f"Spēlētājs iezīmēja {user_area / user_mask.size * 100:.2f} % attēla.")
    print(f"Modelis izcēla {ai_area / ai_mask.size * 100:.2f} % attēla.")
    print(f"Līdzība pēc Dice formulas — {score * 100:.2f} %")

    return float(score * 100)
