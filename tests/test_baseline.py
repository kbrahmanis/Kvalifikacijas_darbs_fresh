"""Sākotnējās spēles pārbaudes bez tīkla pieprasījumiem un datubāzes ierakstiem."""

import base64
import json
import os
import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image

import app
import populate_db
from supabase_client import get_supabase


# Sagatavo attēlu atmiņā tādā pašā formā, kādā to saņem serveris.
def image_file(image, file_format="PNG"):
    data = BytesIO()
    image.save(data, format=file_format)
    data.seek(0)
    return data


class BaselineTests(unittest.TestCase):
    # Katram testam izveido savu Supabase imitāciju.
    def setUp(self):
        self.client = app.app.test_client()
        self.enterContext(patch.dict(os.environ, SUPABASE_URL="https://test.invalid",
                                     SUPABASE_SECRET_KEY="test"))
        create = self.enterContext(patch("supabase_client.create_client"))
        get_supabase.cache_clear()
        self.addCleanup(get_supabase.cache_clear)
        self.db = create.return_value
        self.query = self.db.table.return_value.select.return_value
        self.rows = self.query.eq.return_value.limit.return_value.execute.return_value
        self.download = self.db.storage.from_.return_value.download

    # Lapas un statisko failu atvēršanai nevajag datubāzes savienojumu.
    def test_home_and_assets(self):
        for path in ("/", "/static/imagenet-lv.js", "/static/script.js", "/static/style.css"):
            with self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
        self.db.table.assert_not_called()

    # Lapa norāda lasīšanas valodu un ielādē kategoriju nosaukumus pirms spēles koda.
    def test_latvian_interface(self):
        with self.client.get("/") as response:
            html = response.get_data(as_text=True)
        self.assertIn('<html lang="lv">', html)
        self.assertIn("Iesniegt minējumu", html)
        self.assertIn("Izvēlēties failu", html)
        self.assertLess(html.index("imagenet-lv.js"), html.index("script.js"))

    # Kļūdainam pieprasījumam pārlūks saņem paskaidrojumu latviski.
    def test_latvian_errors(self):
        upload = self.client.post("/api/analyze-image")
        self.assertEqual(upload.json["error"], "Vispirms izvēlies attēlu.")
        invalid = self.client.post("/api/compare", data="{", content_type="application/json")
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(invalid.json["error"], "Nederīgi JSON dati.")
        missing = self.client.post("/api/compare", json={"id": 3})
        self.assertEqual(missing.json["error"], "Nav saņemts iezīmējums.")
        self.db.table.assert_not_called()

    # Attēla numurs ir 3, bet saistītā ieraksta identifikators ir 42.
    def test_image_and_predictions(self):
        self.query.eq.return_value.execute.return_value.data = [
            {"id": 42, "image_path": "images/image_3.jpg"}
        ]
        self.download.return_value = b"photo"
        self.assertEqual(self.client.get("/images/image_3.jpg").data, b"photo")
        self.db.table.assert_called_with("images")
        self.query.eq.assert_called_with("name", "image_3.jpg")

        predictions = [{"category": "cat", "confidence": 72.5}]
        self.rows.data = [{"image_id": 42, "predictions": predictions}]
        response = self.client.get("/api/predictions/image_3.jpg")
        self.assertEqual(response.json, predictions)
        self.db.table.assert_called_with("imagenet_results")
        self.db.table.return_value.select.assert_called_with("predictions,images!inner(name)")
        self.query.eq.assert_called_with("images.name", "image_3.jpg")

    # Pārklājuma atrašanās vietu nosaka datubāzes ieraksts.
    def test_overlay(self):
        self.rows.data = [{"overlay_path": "custom/third.png"}]
        self.download.return_value = b"overlay"
        response = self.client.get("/resnet_output/image_3_overlay.png")
        self.assertEqual(response.data, b"overlay")
        self.query.eq.assert_called_with("images.name", "image_3.jpg")
        self.db.storage.from_.assert_called_with("overlays")
        self.download.assert_called_once_with("custom/third.png")

    # No diviem nozīmīgiem pikseļiem izvēlēts viens. Dice līdzība ir 2/3.
    def test_compare(self):
        heatmap = BytesIO()
        np.save(heatmap, np.array([[1.0, 0.4], [0.0, 0.0]]))
        self.rows.data = [{"heatmap_path": "heatmaps/third.npy"}]
        self.download.return_value = heatmap.getvalue()
        mask = Image.new("L", (2, 2))
        mask.putpixel((0, 0), 255)
        encoded = base64.b64encode(image_file(mask).getvalue()).decode("ascii")
        guess = {"id": 3, "mask": "data:image/png;base64," + encoded}

        response = self.client.post("/api/compare", json=guess)
        self.assertEqual(response.json, {"score": 66.67})
        self.query.eq.assert_called_with("images.name", "image_3.jpg")
        self.db.storage.from_.assert_called_with("heatmaps")
        self.download.assert_called_once_with("heatmaps/third.npy")
        self.rows.data = []
        self.assertEqual(self.client.post("/api/compare", json=guess).status_code, 404)

    # Trūkstošam rezultātam necenšas lejupielādēt failu.
    def test_missing_result(self):
        self.rows.data = []
        for url in ("/api/predictions/image_3.jpg", "/resnet_output/image_3_overlay.png"):
            self.assertEqual(self.client.get(url).status_code, 404)
        self.download.assert_not_called()

    # Modeli aizstāj ar nelielu karti, lai pārbaudītu attēla un atbildes formātu.
    def test_upload(self):
        for mode, file_format in (("RGB", "JPEG"), ("RGBA", "PNG")):
            photo = Image.new(mode, (73, 145))
            result = (photo.convert("RGB"), [], np.array([[0.39, 0.4]]))
            with patch("app.analyze_uploaded_image", return_value=result) as analyze:
                data = {"image": (image_file(photo, file_format), "test." + file_format)}
                response = self.client.post("/api/analyze-image", data=data)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["saliencyMask"], [[0, 1]])
            self.assertEqual((response.json["width"], response.json["height"]), photo.size)
            prepared = analyze.call_args.args[0]
            self.assertEqual(prepared.mode, "RGB")
            if mode == "RGBA":
                self.assertEqual(prepared.getpixel((0, 0)), (255, 255, 255))
        self.db.table.assert_not_called()

    # Nederīgs fails vai pārsniegts limits nedrīkst sākt modeļa aprēķinus.
    def test_invalid_uploads(self):
        photo = Image.new("L", (2, 2))
        cases = [
            ({}, 400),
            ({"image": (BytesIO(b"bad"), "photo.png")}, 400),
            ({"image": (image_file(photo, "GIF"), "photo.jpg")}, 415),
            ({"image": (image_file(Image.new("1", (4001, 3000))), "big.png")}, 413),
        ]
        with patch("app.analyze_uploaded_image") as analyze:
            for data, expected in cases:
                response = self.client.post("/api/analyze-image", data=data)
                self.assertEqual(response.status_code, expected)
            # Norādām visa pieprasījuma izmēru, neveidojot 10 MiB pagaidu failu.
            response = self.client.post(
                "/api/analyze-image",
                content_type="multipart/form-data; boundary=test",
                environ_overrides={"CONTENT_LENGTH": str(10 * 1024 * 1024 + 1)},
            )
            self.assertEqual(response.status_code, 413)
            analyze.assert_not_called()

    # Nederīgs faila nosaukums aptur importu pirms datu nosūtīšanas.
    def test_invalid_import(self):
        with patch.object(populate_db, "PREDICTIONS_PATH") as path:
            path.read_text.return_value = json.dumps({"../image_3.jpg": []})
            with self.assertRaises(ValueError):
                populate_db.main()
        self.db.rpc.assert_not_called()

    # Pārbauda datubāzes funkcijai sagatavotos datus, neveicot īstu importu.
    def test_import_payload(self):
        predictions = [{"category": "cat", "confidence": 72.5}]
        with patch.object(populate_db, "PREDICTIONS_PATH") as path:
            path.read_text.return_value = json.dumps({"image_3.jpg": predictions})
            populate_db.main()
        record = {
            "name": "image_3.jpg",
            "image_path": "images/image_3.jpg",
            "heatmap_path": "heatmaps/image_3_heatmap.npy",
            "overlay_path": "overlays/image_3_overlay.png",
            "predictions": predictions,
        }
        self.db.rpc.assert_called_once_with("save_imagenet_results", {"p_images": [record]})
        self.db.rpc.return_value.execute.assert_called_once_with()
