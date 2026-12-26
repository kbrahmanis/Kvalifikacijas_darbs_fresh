from flask import (
    Flask,
    Request,
    request,
    jsonify,
    send_from_directory,
    send_file
)

from script.calculateScore import calculate_similarity
from supabase_client import get_imagenet_result, get_supabase

from PIL import Image, ImageOps
from io import BytesIO
from werkzeug.exceptions import RequestEntityTooLarge

import base64
import binascii
import re
from threading import Lock

UPLOAD_MAX_BYTES = 10 * 1024 * 1024
UPLOAD_MAX_PIXELS = 12_000_000
UPLOAD_PATH = "/api/analyze-image"


class UploadRequest(Request):
    """Ierobežo augšupielādes apjomu un patur augšupielādēto failu atmiņā."""

    # Limitē pieprasījuma izmēru līdz 10MiB
    @property
    def max_content_length(self):
        if self.path == UPLOAD_PATH and self.method == "POST":
            return UPLOAD_MAX_BYTES

        return super().max_content_length

    # Attēla datus raksta atmiņā, lai serverī neveidotu pagaidu failu.
    def _get_file_stream(
        self, total_content_length, content_type, filename=None, content_length=None
    ):
        if self.path == UPLOAD_PATH and self.method == "POST":
            return BytesIO()

        return super()._get_file_stream(
            total_content_length, content_type, filename, content_length
        )


app = Flask(__name__)
app.request_class = UploadRequest

gradcam_lock = Lock()
gradcam_resources = None


# Pirmajā attēla augšupielādes reizē ielādē modeli un kategoriju nosaukumus.
def analyze_uploaded_image(image):
    global gradcam_resources

    # Spēlei ar sagatavotajiem attēliem nav jāgaida PyTorch ielāde.
    from script.resNet50script import analyze_image, load_labels, load_model

    # Slēdzene neļauj vienlaicīgiem pieprasījumiem sajaukt modeļa starprezultātus.
    with gradcam_lock:
        if gradcam_resources is None:
            gradcam_resources = (load_model(), load_labels())

        model, labels = gradcam_resources
        return analyze_image(image, model, labels)


# Pārbauda attēlu un sagatavo augšupielātā attēla prognozes, pārklājumu un nozīmīguma masku.
@app.route(UPLOAD_PATH, methods=["POST"])
def analyze_image_upload():
    try:
        upload = request.files.get("image")
        if upload is None:
            return jsonify({"error": "Izvēlieties attēlu."}), 400

        with Image.open(upload.stream) as source:
            if source.format not in ("JPEG", "PNG"):
                return jsonify({"error": "Izvēlieties attēlu JPEG vai PNG formātā."}), 415

            if source.width * source.height > UPLOAD_MAX_PIXELS:
                return jsonify({"error": "Attēls pārsniedz 12 megapikseļu ierobežojumu."}), 413

            # Ņem vērā kamerā saglabāto orientāciju un caurspīdīgas zonas aizpilda ar baltu krāsu.
            image = ImageOps.exif_transpose(source)
            if "A" in image.getbands() or "transparency" in image.info:
                transparent = image.convert("RGBA")
                image = Image.new("RGB", image.size, "white")
                image.paste(transparent, mask=transparent.getchannel("A"))
            else:
                image = image.convert("RGB")

    except RequestEntityTooLarge:
        return jsonify({"error": "Augšupielādes apjoms pārsniedz 10 MiB. Izvēlies mazāku failu."}), 413
    except Image.DecompressionBombError:
        return jsonify({"error": "Attēls pārsniedz 12 megapikseļu ierobežojumu."}), 413
    except (OSError, ValueError, SyntaxError):
        return jsonify({"error": "Neizdevās nolasīt augšupielādēto attēlu."}), 400

    try:
        overlay, predictions, heatmap = analyze_uploaded_image(image)
        with BytesIO() as output:
            overlay.save(output, format="PNG")
            # Base64 tranzlē PNG attēlu, lai iekļautu to tajā pašā JSON atbildē, kurā ir prognozes.
            encoded_overlay = base64.b64encode(output.getvalue()).decode("ascii")

        return jsonify({
            "overlay": f"data:image/png;base64,{encoded_overlay}",
            "width": overlay.width,
            "height": overlay.height,
            "predictions": predictions,
            # Maskā iekļauj pikseļus, kuru nozīmīguma koefifients sasniedz vismaz 40 %.
            "saliencyMask": (heatmap >= 0.4).astype(int).tolist()
        })
    except Exception:
        app.logger.exception("Augšupielādētā attēla analīze neizdevās.")
        return jsonify({"error": "Neizdevās analizēt attēlu."}), 500


# Atkod spēlētāja iezīmēto laukumu un atgriež tā līdzību ar sagatavoto siltumkarti (procentos).
@app.route("/api/compare", methods=["POST"])
def compare():
    try:
        if not request.is_json:
            return jsonify({"error": "Pieprasījuma datiem jābūt JSON formātā."}), 415
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Nederīgi dati."}), 400

        mask_data = data.get("mask")
        user_image_id = data.get("id")

        if not isinstance(mask_data, str):
            return jsonify({"error": "Nav iezīmēts laukums."}), 400

        prefix = "data:image/png;base64,"

        if not mask_data.startswith(prefix):
            return jsonify({"error": "Iezīmējumam jābūt PNG formātā."}), 400

        encoded_image = mask_data[len(prefix):]

        image_bytes = base64.b64decode(
            encoded_image,
            validate=True
        )

        user_image = Image.open(BytesIO(image_bytes))
        user_image.load()

    except (ValueError, binascii.Error, OSError):
        return jsonify({
            "error": "Neizdevās apstrādāt iezīmējumu."
        }), 400

    try:
        # Iezīmējumu salīdzina ar skaitlisko siltumkarti, no db.
        score = calculate_similarity(
            user_image,
            user_image_id
        )

        return jsonify({
            "score": round(score, 2)
        })

    except FileNotFoundError:
        return jsonify({"error": "Siltumkarte nav atrasta."}), 404
    except Exception:
        app.logger.exception("Līdzības aprēķins neizdevās.")

        return jsonify({
            "error": "Neizdevās aprēķināt līdzību."
        }), 500


# Nosūta pārlūkam sākumlapu.
@app.route("/")
def index():
    return send_from_directory(".", "index.HTML")


# Pēc faila nosaukuma atrod attēla adresi un lejupielādē oriģinālu no db.
@app.route("/images/<path:filename>")
def images(filename):

    if not re.fullmatch(r"image_[1-9]\d*\.jpg", filename):
        return jsonify({"error": "Nederīgs attēla faila nosaukums."}), 400

    try:
        supabase = get_supabase()
        response = (
            supabase.table("images")
            .select("image_path")
            .eq("name", filename)
            .execute()
        )

        if not response.data:
            return jsonify({"error": "Attēls nav atrasts."}), 404

        image_path = response.data[0]["image_path"]

        image_bytes = (
            supabase.storage
            .from_("images")
            .download(image_path)
        )

        return send_file(
            BytesIO(image_bytes),
            mimetype="image/jpeg"
        )

    except Exception:
        app.logger.exception("Attēla lejupielāde neizdevās.")

        return jsonify({
            "error": "Neizdevās ielādēt attēlu."
        }), 500


# Ielādē attēlu ar siltumkartes pārklājumu, ko spēlētājs redz pēc minējuma iesniegšanas.
@app.route("/resnet_output/<path:filename>")
def outputs(filename):
    match = re.fullmatch(r"(image_[1-9]\d*)_overlay\.png", filename)
    if not match:
        return jsonify({"error": "Nederīgs pārklājuma faila nosaukums."}), 400

    try:
        # No image_n_overlay.png iegūst image_n.jpg. Adresi nosaka datubāze.
        image_name = match.group(1) + ".jpg"
        overlay_path = get_imagenet_result(image_name, "overlay_path")
        overlay_bytes = get_supabase().storage.from_("overlays").download(overlay_path)
        return send_file(BytesIO(overlay_bytes), mimetype="image/png")

    except FileNotFoundError:
        return jsonify({"error": "Attēls ar siltumkartes pārklājumu nav atrasts."}), 404
    except Exception:
        app.logger.exception("Siltumkartes pārklājuma lejupielāde neizdevās.")

        return jsonify({
            "error": "Neizdevās ielādēt attēlu ar siltumkartes pārklājumu."
        }), 500


# Atgriež prognozes modeļa noteiktajā secībā. Nosaukumus pārlūks tulko pirms attēlošanas.
@app.route("/api/predictions/<image_name>", methods=["GET"])
def get_image_predictions(image_name):

    if not re.fullmatch(r"image_[1-9]\d*\.jpg", image_name):
        return jsonify({"error": "Nederīgs attēla faila nosaukums."}), 400

    try:
        predictions = get_imagenet_result(image_name, "predictions")
        return jsonify(predictions)

    except FileNotFoundError:
        return jsonify({"error": "Šim attēlam nav atrasta neviena prognoze."}), 404
    except Exception:
        app.logger.exception("Modeļa prognožu nolasīšana neizdevās.")

        return jsonify({
            "error": "Neizdevās ielādēt modeļa prognozes."
        }), 500


# Importējot moduli testos, izstrādes serveri nepalaiž.
if __name__ == "__main__":
    app.run(debug=True)
