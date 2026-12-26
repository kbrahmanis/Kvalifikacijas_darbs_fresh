/* 
   1. KONFIGURĀCIJA
*/

let IMAGE_PATH = "/images/image_";
let HEATMAP_PATH = "/resnet_output/image_";
let IMAGE_ID = 1;
const IMAGE_COUNT = 50;

const API_URL = "/api/compare";

const MAX_DISPLAY_HEIGHT = 640;

// Otas platumu norāda ekrāna pikseļos, lai tas nebūtu atkarīgs no fotoattēla izšķirtspējas.
const BRUSH_SIZE = 20;
const SELECTION_COLOR = "rgba(255, 0, 0, 0.4)";

// Serveris nosūta procentus skalā no 0 līdz 100. Prognozēs un vērtējumā lieto decimālo komatu.
const percentFormat = new Intl.NumberFormat("lv-LV", {
    style: "percent",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
});
/*
 SPĒLES LAUKUMS UN HTML ELEMENTU UZSTĀDĪŠANA
*/

const canvas = document.getElementById("imageCanvas");
const context = canvas.getContext("2d");

const heatmapImage = document.getElementById("imageHeatmap");
const similarityScore = document.getElementById("similarityScore");
const aiPredictions = document.getElementById("results");

const clearButton = document.getElementById("clearButton");
const submitButton = document.getElementById("submitButton");
const nextButton = document.getElementById("nextButton");
const roundLabel = document.getElementById("roundLabel");
const guessTab = document.getElementById("guessTab");
const uploadTab = document.getElementById("uploadTab");
const guessPanel = document.getElementById("guessPanel");
const uploadPanel = document.getElementById("uploadPanel");
const uploadForm = document.getElementById("uploadForm");
const uploadFile = document.getElementById("uploadFile");
const uploadFilename = document.getElementById("uploadFilename");
const chooseFile = document.getElementById("chooseFile");
const analyzeButton = document.getElementById("analyzeButton");
const uploadStatus = document.getElementById("uploadStatus");
const uploadResults = document.getElementById("uploadResults");

// Pēdējās augšupielādes rezultāti paliek pieejami arī pēc atgriešanās spēlē.
let latestUpload = null;
let uploadedRound = null;
let guessId = 0;

// Iezīmējumu glabā atsevišķā maskā, lai vērtējumu neietekmētu fotoattēla krāsas.
const maskCanvas = document.createElement("canvas");
const maskContext = maskCanvas.getContext("2d");

// Šo slāni izmanto tikai lietotāja iezīmējuma attēlošanai.
const overlayCanvas = document.createElement("canvas");
const overlayContext = overlayCanvas.getContext("2d");

const image = new Image();

// Zīmēšanas mainīgie
let isDrawing = false;
let lastPosition = null;
let strokePoints = [];

// Pirms jaunā attēla ielādes paslēpj iepriekšējo kārtu un aptur iesākto zīmējumu.
function loadImage() {
    isDrawing = false;
    lastPosition = null;
    strokePoints = [];
    hideResults();
    canvas.hidden = true;
    clearButton.disabled = true;
    submitButton.disabled = true;
    roundLabel.textContent = uploadedRound
        ? "Tavs augšupielādētais attēls"
        : `${IMAGE_ID}. attēls no ${IMAGE_COUNT}`;

    image.onload = () => {
        // Liela augšupielādēta attēla garāko malu ierobežo līdz 1200 pikseļiem.
        const scale = uploadedRound
            ? Math.min(1, 1200 / Math.max(image.naturalWidth, image.naturalHeight))
            : 1;
        const width = Math.max(1, Math.round(image.naturalWidth * scale));
        const height = Math.max(1, Math.round(image.naturalHeight * scale));

        // Pēc attēla malu attiecības nosaka platumu, pie kura augstums sasniegtu 640 pikseļus.
        // Augšupielādes cilne saglabā savu izmēru arī tad, kad spēlē jau redzams cits attēls.
        const maxWidth = MAX_DISPLAY_HEIGHT * image.naturalWidth / image.naturalHeight;
        guessPanel.style.setProperty("--image-width", maxWidth + "px");
        if (uploadedRound) {
            uploadResults.style.setProperty("--image-width", maxWidth + "px");
        }

        // Izmēru piešķiršana dzēš iepriekšējo zīmējumu. Mainot loga platumu,
        // CSS mērogo tikai redzamo attēlu, tāpēc iezīmējums paliek savā vietā.
        for (const layer of [canvas, maskCanvas, overlayCanvas]) {
            layer.width = width;
            layer.height = height;
        }

        renderCanvas();
        canvas.hidden = false;
        clearButton.disabled = false;
        submitButton.disabled = false;
    };

    image.onerror = () => {
        similarityScore.textContent = "Neizdevās ielādēt šīs kārtas attēlu.";
    };

    image.src = uploadedRound
        ? uploadedRound.original
        : IMAGE_PATH + IMAGE_ID + ".jpg";
}

// Virs fotoattēla parāda sarkanu iezīmējumu. Vērtēšanai izmantotā maska paliek nemainīta.
function renderCanvas() {
    const { width, height } = canvas;
    context.fillStyle = "white";
    context.fillRect(0, 0, width, height);
    context.drawImage(image, 0, 0, width, height);

    overlayContext.clearRect(0, 0, width, height);
    overlayContext.fillStyle = SELECTION_COLOR;
    overlayContext.fillRect(0, 0, width, height);

    // "destination-in" atstāj krāsu tikai maskas iezīmētajās vietās.
    // Pēc tam atjauno parasto zīmēšanas režīmu nākamajai reizei.
    overlayContext.globalCompositeOperation = "destination-in";
    overlayContext.drawImage(maskCanvas, 0, 0);
    overlayContext.globalCompositeOperation = "source-over";

    context.drawImage(overlayCanvas, 0, 0);
}

// Pārrēķina kursora vietu un otas platumu no ekrāna pikseļiem uz maskas pikseļiem.
function getPosition(event) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    return {
        x: (event.clientX - rect.left) * scaleX,
        y: (event.clientY - rect.top) * scaleY,
        brushSize: BRUSH_SIZE * scaleX
    };
}

/*
    5. ZĪMĒŠANAS FUNKCIJAS
*/
// Otas nospiedums ļauj iezīmēt arī ar vienu klikšķi.
function drawPoint(point) {
    maskContext.fillStyle = "white";

    maskContext.beginPath();
    maskContext.arc(point.x, point.y, point.brushSize / 2, 0, Math.PI * 2);
    maskContext.fill();

    renderCanvas();
}

// Savieno divas secīgas kursora pozīcijas, lai radītu nepārtrauktu līniju.
function drawLine(from, to) {
    maskContext.strokeStyle = "white";
    maskContext.lineWidth = to.brushSize;
    maskContext.lineCap = "round";
    maskContext.lineJoin = "round";

    maskContext.beginPath();
    maskContext.moveTo(from.x, from.y);
    maskContext.lineTo(to.x, to.y);
    maskContext.stroke();

    renderCanvas();
}

// Aizpilda apvilkto laukumu, ja līnijas beigas ir pietiekami tuvu sākumam.
function autoFillShape() {
    if (strokePoints.length < 3) return;

    const first = strokePoints[0];
    const last = strokePoints[strokePoints.length - 1];

    // Aprēķina attālumu starp līnijas pirmo un pēdējo punktu.
    const distance = Math.hypot(
        last.x - first.x,
        last.y - first.y
    );

    if (distance > first.brushSize) return;

    // No saglabātajiem punktiem izveido slēgtu kontūru.
    const path = new Path2D();
    path.moveTo(first.x, first.y);

    for (let i = 1; i < strokePoints.length; i++) {
        path.lineTo(strokePoints[i].x, strokePoints[i].y);
    }

    path.closePath();

    maskContext.fillStyle = "white";
    maskContext.fill(path);

    renderCanvas();
}


/*
    6. KURSORA KUSTĪBAS UZTVĒRĒJI
*/
// Sāk jaunu līniju, kad spēlētājs nospiež peles pogu vai pieskaras attēlam.
function startDrawing(event) {
    if (canvas.hidden || submitButton.disabled) return;

    isDrawing = true;
    // Nepārtraukti seko kursoram.
    canvas.setPointerCapture(event.pointerId);

    lastPosition = getPosition(event);
    strokePoints = [lastPosition];

    drawPoint(lastPosition);
}

// Saglabā kārtējo kontūras punktu un pagarina līniju.
function continueDrawing(event) {
    if (!isDrawing) return;

    const currentPosition = getPosition(event);

    strokePoints.push(currentPosition);

    drawLine(lastPosition, currentPosition);

    lastPosition = currentPosition;
}

// Pabeidz līniju un pārbauda, vai kontūra ir noslēgta.
function stopDrawing() {
    if (!isDrawing) return;

    isDrawing = false;

    autoFillShape();

    lastPosition = null;
    strokePoints = [];
}

/*
    7. IEZĪMĒTĀ LAUKUMA FUNKCIJAS
*/

// Notīra zīmējumu un rezultātu.
function clearSelection() {
    if (canvas.hidden) return;
    maskContext.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    renderCanvas();
    hideResults();
    submitButton.disabled = false;
}

// Pēc notīrīšanas vai attēla maiņas vecā minējuma atbilde vairs nav derīga.
function hideResults() {
    guessId++;
    heatmapImage.hidden = true;
    heatmapImage.removeAttribute("src");
    similarityScore.textContent = "";
    aiPredictions.hidden = true;
    document.getElementById("predictions").replaceChildren();
    nextButton.hidden = true;
}

// Sagatavo melnbaltu PNG masku, ko serveris pēc tam salīdzina ar siltumkarti.
function exportMask() {
    const exportCanvas = document.createElement("canvas");

    exportCanvas.width = maskCanvas.width;
    exportCanvas.height = maskCanvas.height;

    const exportContext = exportCanvas.getContext("2d");

    // Serveris vērtē pikseļu spilgtumu, tāpēc neatzīmētās bildes daļas aizstāj ar melnu.
    exportContext.fillStyle = "black";
    exportContext.fillRect(
        0, 0,
        exportCanvas.width,
        exportCanvas.height
    );

    // Baltie pikseļi apzīmē spēlētāja izvēlēto laukumu.
    exportContext.drawImage(maskCanvas, 0, 0);

    return exportCanvas.toDataURL("image/png");
}

/*
    8. APRĒĶINI
*/
// Nosūta serverim iezīmējumu un attēla ID. Atbildē saņem līdzību procentos.
async function calculateScore(maskData, image_id) {
    const response = await fetch(API_URL, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            mask: maskData,
            id: image_id
        })
    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(
            result.error || "Neizdevās salīdzināt minējumu ar siltumkarti."
        );
    }

    return result.score;
}

// Pieprasa sagatavotā attēla prognozes pēc faila nosaukuma.
async function getPredictions() {
    const imageName = IMAGE_PATH.split("/").pop() + IMAGE_ID + ".jpg";

    const response = await fetch(
        `/api/predictions/${encodeURIComponent(imageName)}`
    );

    if (!response.ok) {
        throw new Error("Neizdevās ielādēt modeļa prognozes.");
    }

    return await response.json();
}

// Rāda prognozes latviski, nemainot servera atgrieztos datus.
function displayPredictions(predictions, container) {
    container.replaceChildren();

    // Ja nav pieejams tulkojums, saglabā modeļa doto kategorijas nosaukumu.
    const labels = typeof imagenetCategories === "undefined" ? {} : imagenetCategories;
    for (const prediction of predictions) {
        const item = document.createElement("p");
        const category = labels[prediction.category] ?? prediction.category;
        const confidence = percentFormat.format(prediction.confidence / 100);
        item.textContent = `${category} — ${confidence}`;

        container.appendChild(item);
    }

}

// Parāda vērtējumu un kārtai atbilstošo attēlu ar siltumkartes pārklājumu.
async function displayResults(score, predictions, submittedGuess) {
    const percentage = percentFormat.format(score / 100);
    similarityScore.textContent = `Līdzība ar siltumkarti — ${percentage}`;

    displayPredictions(predictions, document.getElementById("predictions"));
    aiPredictions.hidden = false;
    nextButton.textContent = uploadedRound ? "Atgriezties spēlē" : "Nākamais attēls";
    nextButton.hidden = false;

    // Kamēr attēls nav gatavs, nerāda ne tukšu vietu, ne alternatīvo tekstu.
    heatmapImage.src = uploadedRound
        ? uploadedRound.overlay
        : HEATMAP_PATH + IMAGE_ID + "_overlay.png";
    try {
        await heatmapImage.decode();
        if (submittedGuess === guessId) heatmapImage.hidden = false;
    } catch {
        if (submittedGuess === guessId) {
            similarityScore.textContent += " Siltumkarti neizdevās ielādēt.";
        }
    }
}

// Pārlūks salīdzina zīmējumu ar aprēķināto masku.
function scoreUploadedSelection(saliencyMask) {
    const height = saliencyMask.length;
    const width = saliencyMask[0].length;
    const scoringCanvas = document.createElement("canvas");
    scoringCanvas.width = width;
    scoringCanvas.height = height;
    const scoringContext = scoringCanvas.getContext("2d");
    // Mainot izmēru, nesapludina iezīmētā laukuma malas.
    scoringContext.imageSmoothingEnabled = false;
    scoringContext.drawImage(maskCanvas, 0, 0, width, height);
    const pixels = scoringContext.getImageData(0, 0, width, height).data;

    let selectedCount = 0;
    let salientCount = 0;
    let overlapCount = 0;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            // Katram pikselim ir četras RGBA vērtības. Ceturtā norāda necaurspīdīgumu.
            const selected = pixels[(y * width + x) * 4 + 3] > 127;
            const salient = saliencyMask[y][x] === 1;
            if (selected) selectedCount++;
            if (salient) salientCount++;
            if (selected && salient) overlapCount++;
        }
    }

    const total = selectedCount + salientCount;
    // 20 000 = 2 (Dice formula) × 100 (procenti) × 100 (noapaļošana līdz simtdaļām).
    return total === 0 ? 0 : Math.round(20000 * overlapCount / total) / 100;
}

// Paraugattēla minējumu vērtē serveris, bet augšupielādēta attēla minējumu vērtē pārlūks.
async function submitSelection() {
    if (canvas.hidden || submitButton.disabled) return;

    hideResults();
    const submittedGuess = guessId;
    submitButton.disabled = true;

    try {
        let score;
        let predictions;
        if (uploadedRound) {
            score = scoreUploadedSelection(uploadedRound.saliencyMask);
            predictions = uploadedRound.predictions;
            showUploadResults(uploadedRound);
        } else {
            score = await calculateScore(exportMask(), IMAGE_ID);
            // Gaidot servera atbildi, spēlētājs var būt pārgājis uz citu attēlu.
            if (submittedGuess !== guessId) return;
            predictions = await getPredictions();
        }
        if (submittedGuess !== guessId) return;

        await displayResults(score, predictions, submittedGuess);
    } catch (error) {
        if (submittedGuess !== guessId) return;
        console.error("Neizdevās iesniegt minējumu.", error);
        similarityScore.textContent = "Neizdevās novērtēt minējumu. Mēģini vēlreiz.";
    } finally {
        if (submittedGuess === guessId) submitButton.disabled = false;
    }
}

// Pēc sava attēla izmēģināšanas atgriežas pie tā paša paraugattēla.
function getNextImage() {
    if (uploadedRound) {
        uploadedRound = null;
    } else {
        IMAGE_ID = IMAGE_ID % IMAGE_COUNT + 1;
    }

    loadImage();
}

// Pārslēdz cilni un pārvieto tastatūras fokusu uz tās pogu.
function showTab(tab) {
    const guessing = tab === guessTab;
    guessPanel.hidden = !guessing;
    uploadPanel.hidden = guessing;
    guessTab.setAttribute("aria-selected", String(guessing));
    uploadTab.setAttribute("aria-selected", String(!guessing));
    guessTab.tabIndex = guessing ? 0 : -1;
    uploadTab.tabIndex = guessing ? -1 : 0;
    tab.focus();
}

// Pēc minējuma iesniegšanas parāda rezultātus.
function showUploadResults(upload) {
    document.getElementById("uploadOriginal").src = upload.original;
    document.getElementById("uploadOverlay").src = upload.overlay;
    displayPredictions(upload.predictions, document.getElementById("uploadPredictions"));
    uploadResults.hidden = false;
    uploadStatus.textContent = "Attēla analīze pabeigta.";
}

// Nosūta izvēlēto failu apstrādei un atver to spēles laukumā.
async function submitUpload(event) {
    event.preventDefault();
    if (analyzeButton.disabled) return;

    if (!uploadFile.files.length) {
        uploadStatus.textContent = "Vispirms izvēlieties attēlu.";
        return;
    }

    const formData = new FormData(uploadForm);
    analyzeButton.disabled = true;
    uploadStatus.textContent = "Notiek attēla analīze…";

    let originalUrl;
    try {
        const response = await fetch("/api/analyze-image", {
            method: "POST",
            body: formData
        });
        const result = await response.json().catch(() => null);
        if (!response.ok || !result) {
            uploadStatus.textContent = result?.error || "Neizdevās analizēt attēlu.";
            return;
        }

        // Pagaidu adrese ļauj parādīt izvēlēto failu tieši no pārlūka atmiņas.
        originalUrl = URL.createObjectURL(formData.get("image"));
        const preview = new Image();
        preview.src = originalUrl;
        await preview.decode();

        // Veco adresi atbrīvo tikai tad, kad jaunais attēls ir augšupielādēts.
        if (latestUpload) URL.revokeObjectURL(latestUpload.original);
        latestUpload = { ...result, original: originalUrl };
        uploadedRound = latestUpload;
        uploadResults.hidden = true;
        document.getElementById("uploadOriginal").removeAttribute("src");
        document.getElementById("uploadOverlay").removeAttribute("src");
        document.getElementById("uploadPredictions").replaceChildren();
        uploadStatus.textContent = "Attēls ir gatavs. Iezīmē svarīgākās vietas un iesniedz minējumu.";
        loadImage();
        showTab(guessTab);
    } catch (error) {
        if (originalUrl) URL.revokeObjectURL(originalUrl);
        console.error("Attēla augšupielāde neizdevās.", error);
        uploadStatus.textContent = "Neizdevās apstrādāt attēlu. Mēģini vēlreiz.";
    } finally {
        analyzeButton.disabled = false;
    }
}

/* 
   9. NOTIKUMU KLAUSĪŠANĀS
*/

// Zīmēšana
canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", continueDrawing);

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
canvas.addEventListener("lostpointercapture", stopDrawing);

// Spēles un augšupielādes pogas
clearButton.addEventListener("click", clearSelection);
submitButton.addEventListener("click", submitSelection);
nextButton.addEventListener("click", getNextImage);
chooseFile.addEventListener("click", () => uploadFile.click());
uploadFile.addEventListener("change", () => {
    uploadFilename.textContent = uploadFile.files[0]?.name ?? "Fails nav izvēlēts";
    uploadStatus.textContent = "";
});
uploadForm.addEventListener("submit", submitUpload);
guessTab.addEventListener("click", () => showTab(guessTab));
uploadTab.addEventListener("click", () => showTab(uploadTab));

// Atverot lapu, ielādē pirmo spēles attēlu.
loadImage();
