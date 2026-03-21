import streamlit as st
import pickle
import string
import nltk
nltk.download('punkt')
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

st.set_page_config(page_title="Spam Detector",  layout="centered")

# ---------- STYLE ----------
st.markdown("""
<style>
.main-title{
font-size:40px;
font-weight:bold;
text-align:center;
color:#4CAF50;
}

.subtitle{
text-align:center;
color:gray;
margin-bottom:30px;
}

.spam{
background-color:#ff4b4b;
padding:20px;
border-radius:10px;
text-align:center;
color:white;
font-size:24px;
font-weight:bold;
}

.ham{
background-color:#2ecc71;
padding:20px;
border-radius:10px;
text-align:center;
color:white;
font-size:24px;
font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# ---------- NLP ----------
ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# ---------- LOAD MODEL ----------
tfidf = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

# ---------- TITLE ----------
st.markdown('<p class="main-title">SMS / Email Spam Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Detect whether a message is Spam or Not using Machine Learning</p>', unsafe_allow_html=True)

# ---------- SUGGESTIONS ----------
st.subheader("Try Example Messages")

spam_examples = [
"Congratulations! You won a free iPhone. Click here to claim now.",
"URGENT! Your bank account has been compromised. Login here immediately.",
"You have won $1000 Walmart gift card. Claim your reward now.",
"Get cheap loans instantly!!! Apply now!!!"
]

ham_examples = [
"Hey, are we still meeting for dinner tonight?",
"Please send me the assignment before tomorrow.",
"Don't forget the meeting at 10 AM.",
"Can you call me when you reach home?"
]

col1, col2 = st.columns(2)

with col1:
    st.write("**Spam Examples**")
    for msg in spam_examples:
        if st.button(msg):
            st.session_state["msg"] = msg

with col2:
    st.write("**Normal Messages**")
    for msg in ham_examples:
        if st.button(msg):
            st.session_state["msg"] = msg

# ---------- INPUT ----------
input_sms = st.text_area(
"Enter your message",
value=st.session_state.get("msg","")
)

# ---------- PREDICT ----------
if st.button("Predict"):

    if input_sms.strip()=="":
        st.warning("Please enter a message")
    else:

        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]

        st.write("")

        if result == 1:
            st.markdown('<div class="spam">SPAM MESSAGE</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="ham">NOT SPAM</div>', unsafe_allow_html=True)

st.write("")
st.markdown("---")
st.caption("Built with Streamlit • NLP • Scikit-learn")
