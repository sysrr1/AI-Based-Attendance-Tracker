import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import database as db

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# -------------------------------------------------
# Custom CSS (Dark Blue + Navy Dropdown)
# -------------------------------------------------
st.markdown("""
<style>
/* Background */
.stApp {
    background-color: #2D3C59;
}

/* Force text white */
html, body, [class*="css"] {
    color: white !important;
}

h1, h2, h3, h4, h5, h6, label, p, span {
    color: white !important;
}

/* Sidebar */
[data-testid="stSidebar"] * {
    color: white !important;
}

/* Inputs */
.stTextInput input {
    background-color: white;
    color: black !important;
    border-radius: 8px;
}

/* ============================= */
/* SELECTBOX STYLING */
/* ============================= */

/* Closed selectbox */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: white !important;
    border-radius: 8px;
}

.stSelectbox div[data-baseweb="select"] span {
    color: #0b1f3a !important; /* navy text */
    font-weight: 600;
}

/* Dropdown menu */
div[role="listbox"] {
    background-color: #0b1f3a !important; /* navy */
    border-radius: 8px;
}

/* Dropdown text */
div[role="listbox"] span {
    color: white !important;
}

/* Hover */
div[role="listbox"] div:hover {
    background-color: #163a66 !important;
}

/* Buttons */
.stButton > button {
    background-color: #ffcc00;
    color: black !important;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 24px;
    border: none;
}

.stButton > button:hover {
    background-color: #ffdb4d;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] button {
    color: white !important;
}

.stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
    color: #ffcc00 !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Session State
# -------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None

# -------------------------------------------------
# Login & Signup Page
# -------------------------------------------------
def login_page():
    st.title("🎬 Welcome to Movie Recommender")

    tab1, tab2 = st.tabs(["Login", "Sign Up"])

    # ---------- LOGIN ----------
    with tab1:
        st.subheader("Login")
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")

        if st.button("Login"):
            success, message = db.verify_user(username, password)
            if success:
                st.session_state.logged_in = True
                st.session_state.current_user = username
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    # ---------- SIGN UP ----------
    with tab2:
        st.subheader("Sign Up")
        new_user = st.text_input("Choose Username", key="signup_user")
        new_pass = st.text_input("Choose Password", type="password", key="signup_pass")
        confirm_pass = st.text_input("Confirm Password", type="password", key="signup_confirm")

        if st.button("Create Account"):
            if new_pass != confirm_pass:
                st.error("Passwords do not match")
            else:
                success, message = db.create_user(new_user, new_pass)
                if success:
                    st.success(message)
                    # Automatically log them in
                    st.session_state.logged_in = True
                    st.session_state.current_user = new_user
                    st.rerun()
                else:
                    st.error(message)

# -------------------------------------------------
# Movie Recommendation Page
# -------------------------------------------------
def movie_page():
    st.title("🎬 Movie Recommendation System")
    st.write(f"Welcome, **{st.session_state.current_user}**!")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.rerun()

    @st.cache_data
    def load_data():
        # Try to load from local file first
        # If deploying to cloud, you can also load from a URL
        try:
            df = pd.read_csv("movies_content.csv")
        except FileNotFoundError:
            st.error("⚠️ movies_content.csv not found! Please ensure the file is in the same directory as app.py")
            st.stop()
        
        df = df[['name', 'description']]
        df.drop_duplicates(inplace=True)
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        df["name"] = df["name"].str.lower()
        return df

    @st.cache_resource
    def train_model(df):
        tf = TfidfVectorizer()
        matrix = tf.fit_transform(df.description).toarray()
        model = NearestNeighbors(metric="cosine")
        model.fit(matrix)
        return model, matrix

    df = load_data()
    model, matrix = train_model(df)

    st.subheader("📋 Select a Movie")
    movie = st.selectbox("Choose a movie", ["Select a movie..."] + df.name.str.title().tolist())

    if st.button("Get Recommendations"):
        if movie != "Select a movie...":
            mi = df[df.name == movie.lower()].index[0]
            _, idx = model.kneighbors([matrix[mi]], n_neighbors=5)

            st.success("✨ Recommended Movies")
            for i in idx[0][1:]:
                st.write(f"🎥 **{df.loc[i, 'name'].title()}**")
                with st.expander("View Description"):
                    st.write(df.loc[i, 'description'])
        else:
            st.warning("Please select a movie")

# -------------------------------------------------
# Main App Logic
# -------------------------------------------------
if st.session_state.logged_in:
    movie_page()
else:
    login_page()
