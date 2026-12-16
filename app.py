"""Your app.    Run: streamlit run app.py"""
import hmac
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")

st.set_page_config(page_title="Smart Bin", page_icon="♻️")


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


# TO_DO 6: our ideas for the app
#  - it says which bin to use, with the bin's colour and a sorting tip
#  - below a confidence threshold (slider), it says "not sure" and shows its two best guesses
#  - a small eco-counter remembers what you sorted during your visit
BINS = {   # material -> (French name, bin, colour, tip)
    "cardboard": ("Carton", "Bac jaune", "#f2c200", "Aplatis-le et retire le scotch. Gras (boîte à pizza) ? Ordures ménagères."),
    "glass": ("Verre", "Conteneur à verre", "#2e8b57", "Bouteilles, pots, bocaux sans bouchon. Pas de vaisselle, ni de miroir."),
    "metal": ("Métal", "Bac jaune", "#f2c200", "Canettes, conserves, aérosols vides : inutile de les laver, juste bien vider."),
    "paper": ("Papier", "Bac jaune (ou bac bleu papier)", "#1f6fd1", "Journaux, feuilles, enveloppes. Pas de mouchoirs ni de papier sale."),
    "plastic": ("Plastique", "Bac jaune", "#f2c200", "Bouteilles, flacons, pots, films : tous les emballages plastiques vont au tri."),
}


def try_page(model):
    st.header("Dans quelle poubelle ?")
    st.caption("Prends en photo ton déchet : on te dit en quoi il est fait et où le jeter.")
    threshold = st.sidebar.slider("Seuil de confiance", 0.3, 0.9, 0.6, 0.05,
                                  help="En dessous, l'appli dit qu'elle n'est pas sûre au lieu de deviner.")
    source = st.radio("Photo", ["Importer", "Caméra"], horizontal=True)
    if source == "Importer":
        file = st.file_uploader("Choisis une photo", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Prends une photo")
    if file is None:
        show_counter()
        return
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")        # phone photos: put them upright
    probabilities = predict(model, [image])[0].tolist()
    order = sorted(range(len(CLASSES)), key=lambda i: probabilities[i], reverse=True)
    best, second = order[0], order[1]
    name, bin_name, colour, tip = BINS[CLASSES[best]]

    left, right = st.columns(2)
    left.image(image)
    if probabilities[best] >= threshold:
        right.markdown(
            f"<div style='background:{colour};color:white;padding:18px;border-radius:12px'>"
            f"<div style='font-size:15px'>{name} · {probabilities[best]:.0%} sûr</div>"
            f"<div style='font-size:28px;font-weight:700'>{bin_name}</div></div>", unsafe_allow_html=True)
        right.info(tip)
        record(CLASSES[best], file)
    else:
        right.warning(f"Pas sûr… Plutôt **{name}** ({probabilities[best]:.0%}) "
                      f"ou **{BINS[CLASSES[second]][0]}** ({probabilities[second]:.0%}) ? "
                      "Essaie une photo plus proche, sur un fond uni.")
    chart = pd.Series(probabilities, index=[BINS[c][0] for c in CLASSES])
    right.bar_chart(chart, horizontal=True)
    show_counter()


def record(material, file):
    """Count each photo once, even when Streamlit reruns the page."""
    seen = st.session_state.setdefault("seen", set())
    key = (file.name, file.size)
    if key not in seen:
        seen.add(key)
        counts = st.session_state.setdefault("counts", {c: 0 for c in CLASSES})
        counts[material] += 1


def show_counter():
    counts = st.session_state.get("counts")
    if counts and sum(counts.values()):
        st.subheader(f"Ton tri du jour : {sum(counts.values())} déchet(s)")
        for column, c in zip(st.columns(len(CLASSES)), CLASSES):
            column.metric(BINS[c][0], counts[c])


def about_page():
    # TO_DO 7: who we are, which model, what we tried and what it changed.
    st.header("Comment on l'a construite")
    st.markdown("""
**Équipe :** Prénom 1 et Prénom 2 (Master, Deep Learning for Image Analysis).

**Le modèle :** `efficientnet_b0` pré-entraîné sur ImageNet. On a commencé avec `mobilenet_v3_small`
(rapide), puis essayé `resnet18` et `efficientnet_b0`.

**Nos idées**
1. **Une nouvelle tête** : Dropout (0.3) + couche linéaire à 5 sorties, contre le sur-apprentissage
   (seulement 400 images pour apprendre).
2. **Fine-tuning partiel** : on libère les 2 derniers blocs du réseau, avec un learning rate 10 fois plus petit
   que celui de la tête (1e-4 contre 1e-3) pour ajuster ce que le réseau sait déjà sans l'effacer.
3. **Augmentation forte** : recadrage, miroirs horizontal *et vertical* (un déchet n'a pas de haut),
   rotation, couleurs, gris, effacement aléatoire. Les photos de test viennent de lieux très différents.
4. **Label smoothing (0.1)** et **learning rate en cosinus** sur 15 époques.
5. **Test-time augmentation** : on prédit sur la photo et sur son miroir, puis on fait la moyenne.
6. **Analyse des erreurs** : `train.py` affiche la précision par classe, la matrice de confusion,
   et liste les photos ratées dans `errors.csv`.
7. **L'appli** : elle dit quelle poubelle utiliser, dit « pas sûr » sous un seuil réglable,
   et compte ton tri du jour.
""")
    st.subheader("Notre journal d'expériences")
    st.caption("Une seule modification à la fois. À compléter avec vos propres résultats.")
    st.table(pd.DataFrame({
        "Ce qu'on a changé": ["Premier modèle (mobilenet, 5 époques, tête seule)", "+ augmentation", "+ dropout et 2 blocs libres",
                              "+ label smoothing, cosinus, 15 époques", "efficientnet_b0", "+ TTA miroir (score live)"],
        "Précision validation": ["", "", "", "", "", ""],
        "Ce qu'on en pense": ["", "", "", "", "", ""],
    }))


# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("Smart Bin")
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Complete the TO_DOs, then run: python train.py")

try_tab, about_tab, submit_tab = st.tabs(["Try it", "About", "Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page()
with submit_tab:
    submit_page(model, version)
