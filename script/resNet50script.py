import os

if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn.functional as F
import timm

from PIL import Image
from matplotlib import colormaps
from torchvision import transforms

# 1. KONFIGURĀCIJA

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = Path("resnet_output")

# ResNet-50 ievades izmērs ir 224 × 224 pikseļi.
MODEL_INPUT_SIZE = 224
# Spilgtākajā vietā siltumkartes krāsa veido 65 % no gala krāsas.
OVERLAY_OPACITY = 0.65

LABELS_URL = (
    "https://raw.githubusercontent.com/anishathalye/"
    "imagenet-simple-labels/master/imagenet-simple-labels.json"
)


IMAGE_DIR = Path("images")


# Maina visa attēla izmēru, saglabājot malas, lai siltumkarti varētu pārrēķināt oriģinālam.
image_transform = transforms.Compose([
    transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
    transforms.ToTensor(),
    # Katram RGB kanālam izmanto ImageNet lietoto vidējo vērtību un standartnovirzi.
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# 2. MODEĻA USTĀDĪŠANA

# Ielādē apmācītu ResNet-50 modeli un sagatavo to prognozēšanai.
def load_model():

    model = timm.create_model("resnet50", pretrained=True)
    # eval() iestata prognozēšanas režīmu. Grad-CAM joprojām jāpadod gradienti.
    model.eval()
    model.to(DEVICE)

    return model


# Piesaista pēdējam ResNet blokam funkciju, kas saglabā Grad-CAM vajadzīgās nozīmīguma kartes.
def register_gradcam_hook(model):

    saved = {}

    # PyTorch šo funkciju izsauc, kad blokam aprēķināta izvade.
    def save_activations(module, inputs, output):
        saved["activations"] = output

    target_layer = model.layer4[-1]
    hook = target_layer.register_forward_hook(save_activations)

    return saved, hook

# 3. BILŽU APSTRĀDE

# Pārveido attēlu par normalizētu trīs krāsu kanālu tensoru.
def prepare_image(image):
    return image_transform(image)


# Saglabā oriģinālus pārklājumiem un apvieno modeļa ievades vienā attēlu grupā.
def load_images(image_paths):
    images = []
    tensors = []

    for path in image_paths:
        with Image.open(path) as img:
            image = img.convert("RGB")

        images.append(image)

        tensors.append(prepare_image(image))

    # Pirmā dimensija norāda attēlu skaitu. Pārējās ir kanāli, augstums un platums.
    batch = torch.stack(tensors).to(DEVICE)

    return images, batch


# Ielādē kategoriju nosaukumus.
def load_labels():

    response = requests.get(LABELS_URL, timeout=30)
    response.raise_for_status()

    return json.loads(response.text)


# Katram attēlam aprēķina kategoriju varbūtības un pirmās prognozes Grad-CAM siltumkarti.
def generate_gradcam(model, batch, saved):

    # Modelis vispirms atgriež kategoriju vērtējumus. 
    logits = model(batch)

    # Softmax tos pārvērš varbūtībās.
    probabilities = F.softmax(logits, dim=1)

    # Katram attēlam izvēlas kategoriju ar augstāko vērtējumu.
    target_classes = logits.argmax(dim=1)

    batch_indices = torch.arange(
        batch.shape[0],
        device=DEVICE
    )

    # Ja target_classes ir [7, 3], atlasa logits[0, 7] un logits[1, 3].
    # Grad-CAM aprēķinam izmanto šos sākotnējos vērtējumus pirms Softmax.
    selected_logits = logits[batch_indices, target_classes]

    # Aprēķina gradientu, balsoties uz nozīmīgākajiem pikseļiem.
    activations = saved["activations"]

    # Summējot vērtējumus, gradientus visai attēlu grupai var aprēķināt vienā reizē.
    gradients = torch.autograd.grad(
        outputs=selected_logits.sum(),
        inputs=activations
    )[0]

    # Vidējais gradients augstumā un platumā nosaka svarus.
    weights = gradients.mean(dim=(2, 3), keepdim=True)

    # Saskaita svērtās nozīmīguma kartes, iegūstot vienu karti katram attēlam.
    cam = (weights * activations).sum(dim=1)

    # Atstāj tikai pozitīvo ieguldījumu izvēlētās kategorijas vērtējumā.
    cam = F.relu(cam)

    # Izmēra maiņai īslaicīgi pievieno kanāla dimensiju un pēc tam to noņem.
    cam = F.interpolate(
        cam.unsqueeze(1),
        size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
        mode="bilinear",
        align_corners=False
    ).squeeze(1)

    # Katru karti mēra atsevišķi. Ja visas vērtības sakrīt, pieskaitītais 1e-8 novērš dalīšanu ar nulli.
    cam_min = cam.amin(dim=(1, 2), keepdim=True)
    cam_max = cam.amax(dim=(1, 2), keepdim=True)

    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

    heatmaps = cam.detach().cpu().numpy()

    return probabilities.detach(), heatmaps


# Pielāgo siltumkarti oriģinālā attēla platumam un augstumam.
def resize_heatmap(heatmap, original_image):

    original_width, original_height = original_image.size

    heatmap_image = Image.fromarray(
        heatmap.astype(np.float32)
    )

    # Starpvērtības aprēķina no blakus pikseļiem, saglabājot vienmērīgas pārejas.
    heatmap_image = heatmap_image.resize(
        (original_width, original_height),
        Image.Resampling.BILINEAR
    )

    return np.asarray(heatmap_image, dtype=np.float32)


# Uzklāj attēlam siltumkarti tā, lai nozīmīgākajās vietās krāsa būtu izteiktāka.
def create_overlay(original_image, heatmap):

    # Attēla un krāsu paletes vērtībām sajaukšanas laikā jābūt vienā diapazonā no 0 līdz 1.
    original = np.asarray(
        original_image.convert("RGB"),
        dtype=np.float32
    ) / 255.0

    # Palete atgriež arī caurspīdīguma kanālu. Šeit izmanto tikai RGB vērtības.
    heatmap_rgb = colormaps["jet"](heatmap)[..., :3]

    # Papildu dimensija ļauj visiem trim krāsu kanāliem lietot vienu un to pašu svaru.
    alpha = heatmap[..., None] * OVERLAY_OPACITY

    overlay = original * (1 - alpha) + heatmap_rgb * alpha

    # Pirms saglabāšanas krāsu vērtības pārvērš veselos skaitļos no 0 līdz 255.
    overlay = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)

    return Image.fromarray(overlay)

# Atlasa piecas ticamākās kategorijas un izsaka to varbūtības procentos.
def get_predictions(probabilities, labels):
    top_probs, top_indices = torch.topk(probabilities, 5)

    predictions = []

    for prob, class_idx in zip(top_probs, top_indices):
        predictions.append({
            "category": labels[class_idx.item()],
            "confidence": round(prob.item() * 100, 2)
        })

    return predictions


# Saglabā skaitliskās kartes vērtēšanai, pārklājumus apskatei un prognozes datu importam.
def save_results(images, heatmaps, probabilities, labels):

    all_predictions = {}

    for i, original_image in enumerate(images):

        image_number = i + 1
        image_name = f"image_{image_number}.jpg"

        # Numurs ir vienāds oriģinālam, skaitliskajai kartei un pārklājumam.
        heatmap = resize_heatmap(
            heatmaps[i],
            original_image
        )

        np.save(
            OUTPUT_DIR / f"image_{image_number}_heatmap.npy",
            heatmap
        )

        overlay_image = create_overlay(original_image, heatmap)

        overlay_image.save(
            OUTPUT_DIR / f"image_{image_number}_overlay.png"
        )

        all_predictions[image_name] = get_predictions(
            probabilities[i],
            labels
        )

        print(
            f"Saglabāts {image_number}. attēla rezultāts. "
            f"Attēla izmērs — {original_image.width} × {original_image.height} pikseļi."
        )

    with open(
        OUTPUT_DIR / "predictions.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            all_predictions,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Visas prognozes saglabātas.")


# Augšupielādētam attēlam atgriež pārklājumu, prognozes un 224 × 224 karti treniņa vērtēšanai.
def analyze_image(image, model, labels):
    original_image = image.convert("RGB")
    # Modelis sagaida attēlu grupu arī tad, ja tajā ir tikai viens attēls.
    batch = prepare_image(original_image).unsqueeze(0).to(DEVICE)
    saved, hook = register_gradcam_hook(model)
    try:
        with torch.enable_grad():
            probabilities, heatmaps = generate_gradcam(model, batch, saved)
    finally:
        # Arī kļūdas gadījumā atvieno funkciju, lai tā neapstrādātu nākamo pieprasījumu.
        hook.remove()

    heatmap = resize_heatmap(heatmaps[0], original_image)
    overlay = create_overlay(original_image, heatmap)
    predictions = get_predictions(probabilities[0], labels)
    return overlay, predictions, heatmaps[0]


# Palaižot skriptu tieši, apstrādā visus numurētos JPEG attēlus ievades mapē.
def main():

    image_paths = sorted(
        IMAGE_DIR.glob("image_*.jpg"),
        # Kārto pēc skaitļa, lai image_2.jpg būtu pirms image_10.jpg.
        key=lambda path: int(path.stem.split("_")[-1])
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Aprēķinu ierīce — {DEVICE}.")

    print("Ielādē modeli…")
    model = load_model()
    labels = load_labels()

    saved, hook = register_gradcam_hook(model)

    try:
        print("Sagatavo attēlus…")
        images, batch = load_images(image_paths)

        print("Aprēķina Grad-CAM siltumkartes…")
        probabilities, heatmaps = generate_gradcam(
            model,
            batch,
            saved
        )

        print("Siltumkaršu masīva izmēri", heatmaps.shape)

        # Failu nosaukumiem jāsakrīt ar datu importēšanas skriptā norādītajiem.
        print("Saglabā rezultātus…")
        save_results(
            images,
            heatmaps,
            probabilities,
            labels,
        )

    finally:
        # Pēc aprēķiniem pārtrauc pazīmju karšu saglabāšanu.
        hook.remove()

    print("\nVisi Grad-CAM rezultāti saglabāti.")


if __name__ == "__main__":
    main()
