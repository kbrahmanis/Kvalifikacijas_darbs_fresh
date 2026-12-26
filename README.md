# Attēlu atpazīšanas spēle

Aplūko attēlu, iezīmē, tavuprāt, nozīmīgākās vietas un iesniedz minējumu. Spēle salīdzina zīmējumu ar ResNet-50 modeļa Grad-CAM siltumkarti un parāda līdzību procentos.

## Palaišana

Izmēģinātā vide ir Python 3.12 operētājsistēmā Windows. Projekta saknes mapē atver PowerShell. Pirmajā reizē izveido atsevišķu Python vidi un instalē bibliotēkas.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Sagatavotajiem attēliem vajadzīgi divi servera vides mainīgie. Norādi tos procesa vidē vai vietējā failā `.env` blakus `app.py`.

- `SUPABASE_URL` ir projekta adrese.
- `SUPABASE_SECRET_KEY` ir servera piekļuves atslēga. To nedrīkst sūtīt pārlūkam vai iekļaut Git repozitorijā.

```powershell
.\.venv\Scripts\python.exe app.py
```

Atver [spēli](http://127.0.0.1:5000/). Serveri aptur ar Ctrl+C. Iebūvētais Flask serveris paredzēts vietējai izstrādei.

Pirmo reizi apstrādājot savu fotoattēlu, serveris ielādē ImageNet kategoriju nosaukumus no GitHub un vajadzības gadījumā lejupielādē modeļa svarus. Pieņem JPEG un PNG attēlus līdz 12 miljoniem pikseļu. Visa pieprasījuma izmēra ierobežojums ir 10 MiB.

## Datu avoti un pārbaude

- `images` glabā attēlu nosaukumus un oriģinālo failu ceļus. `imagenet_results` glabā katra attēla prognozes, skaitliskās siltumkartes ceļu un pārklājuma attēla ceļu. Tabulas saista lauks `image_id`. Skaitlis faila nosaukumā var atšķirties no ieraksta identifikatora.
- Spēlējot ar sagatavotu attēlu, serveris nolasa siltumkarti no Supabase un aprēķina Dice līdzības koeficientu. Ja attēlu augšupielādē pats spēlētājs, serveris aprēķina siltumkarti, bet pārlūks novērtē iezīmējumu. Datu ieraksti treniņā netiek veidoti.
- Pirmā komanda palaiž automatizētos testus ar imitētiem datiem. Otrā pārbauda reālo piekļuvi tabulai `images`, nolasot ne vairāk kā vienu ierakstu.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe supabase/test_connection.py
```

Ar `testScoring.py` var salīdzināt melnbaltas PNG maskas ar izvēlētā attēla siltumkarti. Piemērā vajadzīgs esošs fails `maska.png` un siltumkarte attēlam `image_3.jpg`. Spēle lieto slieksni 0,4. Rīks izmēģina arī 0,5, 0,6 un 0,7.

```powershell
.\.venv\Scripts\python.exe testScoring.py 3 maska.png
```

## Datu imports

**Palaižot `populate_db.py` tieši, tas raksta datubāzē.** Spēles palaišanai tas nav jāizpilda. Rīks lasa `resnet_output/predictions.json` un nodod ierakstus funkcijai `save_imagenet_results` parametrā `p_images`. Pirms importa oriģināliem, NPY kartēm un PNG pārklājumiem jau jābūt atbilstošajās krātuvēs `images`, `heatmaps` un `overlays`. Moduļa importēšana Python kodā datus nesaglabā.
