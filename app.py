import streamlit as st
import pickle
import string

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Emotion Detection App",
    page_icon="😊",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Static stopword list (bundled so the app doesn't need an nltk download
# at runtime / on deployment)
# ---------------------------------------------------------------------------
STOP_WORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'am', 'an', 'and', 'any',
    'are', 'aren', "aren't", 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below',
    'between', 'both', 'but', 'by', 'can', 'couldn', "couldn't", 'd', 'did', 'didn', "didn't",
    'do', 'does', 'doesn', "doesn't", 'doing', 'don', "don't", 'down', 'during', 'each', 'few',
    'for', 'from', 'further', 'had', 'hadn', "hadn't", 'has', 'hasn', "hasn't", 'have', 'haven',
    "haven't", 'having', 'he', "he'd", "he'll", "he's", 'her', 'here', 'hers', 'herself', 'him',
    'himself', 'his', 'how', 'i', "i'd", "i'll", "i'm", "i've", 'if', 'in', 'into', 'is', 'isn',
    "isn't", 'it', "it'd", "it'll", "it's", 'its', 'itself', 'just', 'll', 'm', 'ma', 'me',
    'mightn', "mightn't", 'more', 'most', 'mustn', "mustn't", 'my', 'myself', 'needn', "needn't",
    'no', 'nor', 'not', 'now', 'o', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our',
    'ours', 'ourselves', 'out', 'over', 'own', 're', 's', 'same', 'shan', "shan't", 'she',
    "she'd", "she'll", "she's", 'should', "should've", 'shouldn', "shouldn't", 'so', 'some',
    'such', 't', 'than', 'that', "that'll", 'the', 'their', 'theirs', 'them', 'themselves',
    'then', 'there', 'these', 'they', "they'd", "they'll", "they're", "they've", 'this', 'those',
    'through', 'to', 'too', 'under', 'until', 'up', 've', 'very', 'was', 'wasn', "wasn't", 'we',
    "we'd", "we'll", "we're", "we've", 'were', 'weren', "weren't", 'what', 'when', 'where',
    'which', 'while', 'who', 'whom', 'why', 'will', 'with', 'won', "won't", 'wouldn', "wouldn't",
    'y', 'you', "you'd", "you'll", "you're", "you've", 'your', 'yours', 'yourself', 'yourselves',
}

# ---------------------------------------------------------------------------
# Emotion metadata (label order matches how the models were trained)
# ---------------------------------------------------------------------------
EMOTIONS = {
    0: {"name": "Sadness", "emoji": "😢", "color": "#5C7CFA"},
    1: {"name": "Anger",   "emoji": "😠", "color": "#FF6B6B"},
    2: {"name": "Love",    "emoji": "❤️", "color": "#F06595"},
    3: {"name": "Surprise", "emoji": "😲", "color": "#FFA94D"},
    4: {"name": "Fear",    "emoji": "😨", "color": "#845EF7"},
    5: {"name": "Joy",     "emoji": "😄", "color": "#51CF66"},
}

MODEL_INFO = {
    "Logistic Regression": {"file": "lr_model.pkl", "accuracy": "86.3%"},
    "Naive Bayes":         {"file": "nb_model.pkl", "accuracy": "72.8%"},
}

# ---------------------------------------------------------------------------
# Text cleaning — must mirror the preprocessing used during training
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join(ch for ch in text if not ch.isdigit())
    text = ''.join(ch for ch in text if ch.isascii())
    words = [w for w in text.split() if w not in STOP_WORDS]
    return ' '.join(words)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_vectorizer():
    with open("tfidf_vectorizer.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_model(filename: str):
    with open(filename, "rb") as f:
        return pickle.load(f)


vectorizer = load_vectorizer()

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .subtitle {
        color: #888;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .result-card {
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .result-emotion {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }
    .stat-box {
        text-align: center;
        padding: 0.8rem 0;
    }
    .stat-value {
        font-size: 1.3rem;
        font-weight: 700;
    }
    .stat-label {
        color: #888;
        font-size: 0.85rem;
    }
    .footer-credit {
        text-align: center;
        color: #888;
        font-size: 0.9rem;
        margin-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<p class="main-title">😊 Emotion Detection App</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Detect the emotion behind any piece of text using NLP</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — model choice
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_choice = st.radio("Choose a model", list(MODEL_INFO.keys()))
    st.caption("Logistic Regression generally performs better on this dataset.")

model_file = MODEL_INFO[model_choice]["file"]
model = load_model(model_file)

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
st.markdown("**📝 Enter Text**")
user_text = st.text_area(
    label="",
    placeholder="I am feeling absolutely amazing today...",
    height=110,
    label_visibility="collapsed",
)

predict_clicked = st.button("🔍 Predict", use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if predict_clicked:
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        vec = vectorizer.transform([cleaned])

        pred_class = int(model.predict(vec)[0])
        probs = model.predict_proba(vec)[0]

        emotion = EMOTIONS[pred_class]

        st.markdown("**Prediction**")
        st.markdown(
            f"""
            <div class="result-card" style="background-color:{emotion['color']}22;
                        border: 1px solid {emotion['color']}66;">
                <p class="result-emotion" style="color:{emotion['color']};">
                    {emotion['emoji']} {emotion['name']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Confidence**")
        # Sort emotions by probability, descending
        order = sorted(EMOTIONS.keys(), key=lambda k: probs[k], reverse=True)
        for k in order:
            e = EMOTIONS[k]
            pct = probs[k] * 100
            st.markdown(
                f"{e['emoji']} **{e['name']}**  &nbsp; {pct:.1f}%",
                unsafe_allow_html=True,
            )
            st.progress(min(max(probs[k], 0.0), 1.0))

        st.markdown("---")

# ---------------------------------------------------------------------------
# Footer stats
# ---------------------------------------------------------------------------
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        f'<div class="stat-box"><div class="stat-value">{MODEL_INFO[model_choice]["accuracy"]}</div>'
        '<div class="stat-label">Accuracy</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        '<div class="stat-box"><div class="stat-value">16K</div>'
        '<div class="stat-label">Dataset</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="stat-box"><div class="stat-value">{model_choice}</div>'
        '<div class="stat-label">Model</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown('<p class="footer-credit">👨‍💻 Developed by Siddharth Kumar</p>', unsafe_allow_html=True)
