
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="IPL AI | Match Intelligence",
    page_icon="🏏",
    layout="wide"
)

# --------------------------------
# LOAD AI MODELS
# --------------------------------

@st.cache_resource
def load_models():
    package = joblib.load("ipl_ai_complete.pkl")
    return package

try:
    models = load_models()
    st.success("AI Models Loaded Successfully")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# --------------------------------
# HEADER
# --------------------------------

st.title("🏏 IPL AI")
st.subheader("Intelligent Cricket Match Prediction")

st.markdown(
    """
    Predict IPL match outcomes using Machine Learning.
    
    **Two prediction systems:**
    - Pre-match winner prediction
    - Live match win probability
    """
)

st.divider()

st.info(
    "Model training data currently covers IPL matches "
    "through May 2024."
)

# --------------------------------
# CUSTOM DASHBOARD DESIGN
# --------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0b1020;
    color: #ffffff;
}

/* Main title */
h1 {
    color: #f5b942 !important;
    font-weight: 800 !important;
}

/* Subheadings */
h2, h3 {
    color: #ffffff !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111a30;
}

/* Buttons */
.stButton > button {
    background-color: #f5b942;
    color: #101010;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    padding: 10px 22px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #151f38;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #293653;
}

/* Input fields */
.stSelectbox, .stNumberInput {
    background-color: transparent;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR NAVIGATION
# --------------------------------

st.sidebar.title("🏏 IPL AI")
st.sidebar.caption("MATCH INTELLIGENCE SYSTEM")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "🏆 Pre-Match Prediction",
        "📊 Live Match Prediction",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Machine Learning"
)

# --------------------------------
# DASHBOARD HOME PAGE
# --------------------------------

if page == "🏠 Dashboard":

    st.markdown(
        "<h1> MATCH INTELLIGENCE </h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "### Welcome to IPL AI Prediction System"
    )

    st.write(
        "An intelligent cricket analytics platform "
        "powered by Machine Learning."
    )

    st.divider()

    # Model overview
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Pre-Match Model", "Logistic Regression")

    with col2:
        st.metric("Live Match Model", "Random Forest")

    with col3:
        st.metric("Training Dataset", "2008–2024")

    st.divider()

    st.subheader("⚡ Prediction Centre")

    left, right = st.columns(2)

    with left:
        st.markdown("### 🏆 Pre-Match Prediction")
        st.write(
            "Estimate the match winner using historical "
            "team performance and toss information."
        )

        if st.button("OPEN PRE-MATCH", use_container_width=True):
            st.info(
                "Choose Pre-Match Prediction from the sidebar."
            )

    with right:
        st.markdown("### 📊 Live Match Prediction")
        st.write(
            "Estimate the chasing team's win probability "
            "using the current match situation."
        )

        if st.button("OPEN LIVE PREDICTION", use_container_width=True):
            st.info(
                "Choose Live Match Prediction from the sidebar."
            )

    st.divider()

    st.subheader("🧠 About the AI System")

    st.write(
        """
        - Historical IPL match analysis
        - Elo rating and recent-form features
        - Ball-by-ball match situation analysis
        - Machine Learning-based winner estimation
        """
    )

    st.caption(
        "Academic project | Data currently covers IPL "
        "matches through May 2024."
    )

# --------------------------------
# LIVE MATCH PREDICTION
# --------------------------------

elif page == "📊 Live Match Prediction":

    st.title("📊 LIVE MATCH PREDICTOR")

    st.write(
        "Enter the current second-innings match situation "
        "to estimate the chasing team's win probability."
    )

    st.divider()

    col1, col2 = st.columns(2)

    teams = [
        "Chennai Super Kings",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
        "Kolkata Knight Riders",
        "Rajasthan Royals",
        "Sunrisers Hyderabad",
        "Delhi Capitals",
        "Punjab Kings",
        "Gujarat Titans",
        "Lucknow Super Giants"
    ]

    with col1:
        batting_team = st.selectbox(
            "Batting Team",
            teams
        )

        runs_scored = st.number_input(
            "Runs Scored",
            min_value=0,
            max_value=300,
            value=85
        )

        wickets_lost = st.number_input(
            "Wickets Lost",
            min_value=0,
            max_value=10,
            value=3
        )

        legal_balls = st.number_input(
            "Legal Balls Bowled",
            min_value=0,
            max_value=120,
            value=60
        )

    with col2:
        bowling_options = [
            team for team in teams
            if team != batting_team
        ]

        bowling_team = st.selectbox(
            "Bowling Team",
            bowling_options
        )

        runs_required = st.number_input(
            "Runs Required",
            min_value=0,
            max_value=300,
            value=75
        )

        venue = st.text_input(
            "Venue",
            value="Wankhede Stadium"
        )

        season = st.selectbox(
            "Season",
            ["2024", "2023", "2022", "2021", "2020"]
        )

    st.divider()

    if st.button(
        "PREDICT WIN PROBABILITY",
        use_container_width=True
    ):

        if legal_balls == 0:
            st.warning(
                "Enter at least one legal ball bowled."
            )

        elif wickets_lost >= 10:
            st.warning(
                "The batting team has no wickets remaining."
            )

        else:

            balls_remaining = max(
                0, 120 - legal_balls
            )

            wickets_remaining = max(
                0, 10 - wickets_lost
            )

            overs_completed = legal_balls / 6
            remaining_overs = balls_remaining / 6

            current_run_rate = (
                runs_scored / overs_completed
            )

            required_run_rate = (
                runs_required / remaining_overs
                if remaining_overs > 0 else 0
            )

            input_data = pd.DataFrame([{
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "season": season,
                "runs_scored": runs_scored,
                "wickets_lost": wickets_lost,
                "wickets_remaining": wickets_remaining,
                "legal_balls_bowled": legal_balls,
                "balls_remaining": balls_remaining,
                "runs_required": runs_required,
                "current_run_rate": current_run_rate,
                "required_run_rate": required_run_rate
            }])

            processed = (
                models["live_match"]["preprocessor"]
                .transform(input_data)
            )

            probability = (
                models["live_match"]["model"]
                .predict_proba(processed)[0][1]
            )

            st.subheader("🏏 Prediction Result")

            result1, result2 = st.columns(2)

            with result1:
                st.metric(
                    batting_team,
                    f"{probability * 100:.2f}%"
                )

            with result2:
                st.metric(
                    bowling_team,
                    f"{(1-probability) * 100:.2f}%"
                )

            st.progress(float(probability))

            st.caption(
                "Model-estimated probability. "
                "Not a guaranteed match outcome."
            )

# --------------------------------
# PRE-MATCH PREDICTION
# --------------------------------

elif page == "🏆 Pre-Match Prediction":

    st.title("🏆 PRE-MATCH PREDICTOR")

    st.write(
        "Estimate the likely winner using team history, "
        "toss information and performance indicators."
    )

    st.divider()

    teams = [
        "Chennai Super Kings",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
        "Kolkata Knight Riders",
        "Rajasthan Royals",
        "Sunrisers Hyderabad",
        "Delhi Capitals",
        "Punjab Kings",
        "Gujarat Titans",
        "Lucknow Super Giants"
    ]

    col1, col2 = st.columns(2)

    with col1:
        team1 = st.selectbox("Team 1", teams, key="pre_t1")
        toss_winner = st.selectbox(
            "Toss Winner", teams, key="pre_toss"
        )
        venue = st.text_input(
            "Match Venue", "Wankhede Stadium",
            key="pre_venue"
        )
        season = st.selectbox(
            "Season",
            ["2024", "2023", "2022", "2021", "2020"],
            key="pre_season"
        )

    with col2:
        team2_options = [t for t in teams if t != team1]
        team2 = st.selectbox(
            "Team 2", team2_options, key="pre_t2"
        )
        toss_decision = st.selectbox(
            "Toss Decision", ["bat", "field"],
            key="pre_decision"
        )

    st.divider()
    st.subheader("Historical Performance Indicators")

    st.caption(
        "Enter values from 0 to 1 for the performance "
        "indicators. These are manual inputs, not automatically "
        "retrieved statistics."
    )

    a, b = st.columns(2)

    with a:
        elo_difference = st.number_input(
            "Elo Difference (Team 1 - Team 2)",
            value=0.0
        )
        recent_form1 = st.slider(
            "Team 1 Recent Form", 0.0, 1.0, 0.5
        )
        head_to_head = st.slider(
            "Team 1 Head-to-Head Advantage",
            0.0, 1.0, 0.5
        )
        venue_form1 = st.slider(
            "Team 1 Venue Form", 0.0, 1.0, 0.5
        )

    with b:
        recent_form2 = st.slider(
            "Team 2 Recent Form", 0.0, 1.0, 0.5
        )
        venue_form2 = st.slider(
            "Team 2 Venue Form", 0.0, 1.0, 0.5
        )

    if st.button(
        "PREDICT MATCH WINNER",
        use_container_width=True
    ):

        if toss_winner not in [team1, team2]:
            st.error("Toss winner must be one of the two teams.")

        else:
            toss_team1 = int(toss_winner == team1)

            elo_probability = (
                1 / (1 + 10 ** (-elo_difference / 400))
            )

            input_data = pd.DataFrame([{
                "team1": team1,
                "team2": team2,
                "venue": venue,
                "season": season,
                "toss_team1": toss_team1,
                "toss_decision": toss_decision,
                "elo_difference": elo_difference,
                "elo_probability": elo_probability,
                "recent_form1": recent_form1,
                "recent_form2": recent_form2,
                "head_to_head": head_to_head,
                "venue_form1": venue_form1,
                "venue_form2": venue_form2
            }])

            processed = (
                models["pre_match"]["preprocessor"]
                .transform(input_data)
            )

            probability = (
                models["pre_match"]["model"]
                .predict_proba(processed)[0][1]
            )

            st.subheader("🏆 Prediction Result")

            r1, r2 = st.columns(2)

            with r1:
                st.metric(
                    team1,
                    f"{probability * 100:.2f}%"
                )

            with r2:
                st.metric(
                    team2,
                    f"{(1-probability) * 100:.2f}%"
                )

            st.progress(float(probability))

            st.caption(
                "Experimental academic prediction. "
                "Historical test accuracy was limited."
            )


# --------------------------------
# ABOUT PROJECT
# --------------------------------

elif page == "ℹ️ About Project":

    st.title("ℹ️ ABOUT IPL AI")

    st.subheader("IPL Intelligent Match Prediction System")

    st.write(
        """
        This project uses Machine Learning to estimate
        IPL match outcomes through two prediction systems.
        """
    )

    st.divider()

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest
    - Logistic Regression
    - Streamlit
    """)

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    col1.metric("Live 2024 Test Accuracy", "81.57%")
    col2.metric("10-Over Checkpoint Accuracy", "84.06%")

    st.warning(
        "The pre-match model achieved 45.07% accuracy "
        "on its 2024 test set. The live model's figures "
        "are based on historical data through May 2024."
    )

    st.divider()

    st.caption(
        "Developed as an academic AIML project."
    )
