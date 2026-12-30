import altair as alt
import datetime as dt
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
# --- Adjustable Parameters ---
PAGE_TITLE = "EUNOIA"
DATA_FILE = Path("journal_entries.csv")
MIN_MOOD = 1
MAX_MOOD = 5
DEFAULT_MOOD = 3
NEG_CUTOFF = -0.05
POS_CUTOFF = 0.05
MIN_DF = 1
MIN_WORD_COUNT = 2
MAX_INSIGHTS = 5
COLUMNS = ["date", "mood_rating", "vader_sentiment", "journal_text"]
SAMPLE_ROWS = [{"date": "2026-12-26",
        "mood_rating": 2,
        "journal_text": "Exams are coming up and I feel very stressed tonight. I am preparing for my exams, hope it goes well. I will relax after exams"},
         {"date": "2026-12-27",
        "mood_rating": 3,
        "journal_text": "Regular day, did some reading and organized my notes."},
         {"date": "2026-12-28",
        "mood_rating": 4,
        "journal_text": "Finished my assignment and went for a quiet walk. Walking helped me feel relaxed"},
         {"date": "2026-12-29",
        "mood_rating": 5,
        "journal_text": "Great day talking with friends and feeling really calm."}]
st.set_page_config(page_title=PAGE_TITLE, layout="centered")
ACCENT = "#3B6E8C"
BG = "#F7F9FB"
st.markdown("<style>.stApp{background:"
    + BG
    + ";color:#1F2D3D;}div[data-testid='stForm']{background:#FFF;border:1px"
    " solid #DCE4EC;border-radius:10px;padding:16px;}</style>",
    unsafe_allow_html=True)
st.markdown("<h1 style='color:" + ACCENT + ";margin-bottom:0;'>EUNOIA</h1>",
    unsafe_allow_html=True)
st.caption("Mental Health Journal & Mood Tracker")
analyzer = SentimentIntensityAnalyzer()
if "journal_df" not in st.session_state:
  if DATA_FILE.exists():
    loaded_df = pd.read_csv(DATA_FILE)
    for col in COLUMNS:
      if col not in loaded_df.columns:
        loaded_df[col] = pd.Series(dtype="object")
    st.session_state["journal_df"] = loaded_df[COLUMNS]
  else:
    st.session_state["journal_df"] = pd.DataFrame(columns=COLUMNS)
show_samples = st.toggle("Include sample entries", value=False)

# Section 1: Journal Input Form
MOOD_TITLES = {1: "1 - Very Low",
    2: "2 - Low",
    3: "3 - Moderate",
    4: "4 - Good",
    5: "5 - Very High",}
MOOD_SWATCHES = {1: "#C85A53",
    2: "#D9824A",
    3: "#C99B2E",
    4: "#3E8E7E",
    5: "#2B6CB0"}
st.subheader("Log a Journal Entry")
with st.form("journal_form", clear_on_submit=True):
  entry_date = st.date_input("Date", value=dt.date.today())
  slider_label = (" Enter Mood Rating ("
      + str(MIN_MOOD)
      + " = Low, "
      + str(MAX_MOOD)
      + " = High)")
  mood_rating = st.slider(slider_label,
      min_value=MIN_MOOD,
      max_value=MAX_MOOD,
      value=DEFAULT_MOOD)
  current_mood_key = int(mood_rating)
  current_mood_label = MOOD_TITLES.get(current_mood_key, str(mood_rating))
  current_mood_color = MOOD_SWATCHES.get(current_mood_key, "#3B6E8C")
  badge_markup = ("<div style='display:inline-block;padding:4px 12px;border-radius:999px;"
      "background:"
      + current_mood_color
      + ";color:#FFFFFF;font-size:0.86rem;font-weight:600;margin-bottom:10px;'>"
      + current_mood_label
      + "</div>")
  st.markdown(badge_markup, unsafe_allow_html=True)
  journal_text = st.text_area("Journal Entry", placeholder="Write how your day went...", height=110
)
  submitted = st.form_submit_button("Save Entry")

if submitted:
  cleaned_text = journal_text.strip()
  if not cleaned_text:
    st.warning("Please write a journal entry before saving.")
  else:
    # Score entry with VADER
    compound = float(analyzer.polarity_scores(cleaned_text)["compound"])
    if compound <= NEG_CUTOFF:
      sentiment_label = "Negative"
    elif compound >= POS_CUTOFF:
      sentiment_label = "Positive"
    else:
      sentiment_label = "Neutral"
   
    new_row = pd.DataFrame([{
        "date": str(entry_date),
        "mood_rating": int(mood_rating),
        "vader_sentiment": sentiment_label,
        "journal_text": cleaned_text}])
    updated_df = pd.concat([st.session_state["journal_df"], new_row], ignore_index=True)
    st.session_state["journal_df"] = updated_df
    updated_df.to_csv(DATA_FILE, index=False)
    st.success("Saved entry! Detected mood tone:"+sentiment_label)
real_df = st.session_state["journal_df"]

#Optional: samples for demonstration
if show_samples:
  sample_list = []
  for item in SAMPLE_ROWS:
    s_compound = float(analyzer.polarity_scores(item["journal_text"])["compound"])
    if s_compound <= NEG_CUTOFF:
      s_label = "Negative"
    elif s_compound >= POS_CUTOFF:
      s_label = "Positive"
    else:
      s_label = "Neutral"
    sample_list.append({"date": item["date"],
        "mood_rating": int(item["mood_rating"]),
        "vader_sentiment": s_label,
        "journal_text": item["journal_text"]})
  sample_df = pd.DataFrame(sample_list, columns=COLUMNS)
  display_df = pd.concat([sample_df, real_df], ignore_index=True)
else:
  display_df = real_df

# Section 2: Mood & Sentiment Charts
MOOD_DOMAIN = [1, 3, 5]
MOOD_COLORS = ["#C85A53", "#D4AC3B", "#2B6CB0"]  # Low (1) -> Mid (3) -> High (5)
SENT_DOMAIN = ["Positive", "Neutral", "Negative"]
SENT_COLORS = ["#2E8B6E", "#7A8B99", "#C85A53"]
st.subheader("Mood Trend Over Time")
if display_df.empty:
  st.info("Add journal entries above (or turn on the sample entries toggle) to view"
      " mood charts.")
else:
  trend_df = display_df.copy()
  trend_df["date_dt"] = pd.to_datetime(trend_df["date"], errors="coerce")
  trend_df["mood_rating"] = pd.to_numeric(trend_df["mood_rating"], errors="coerce")
  trend_df = trend_df.dropna(subset=["date_dt", "mood_rating"]).sort_values("date_dt")

  # 1. Color-Coded Mood Trend Line + Points
  daily_avg = (trend_df.groupby("date_dt", as_index=False)["mood_rating"]
      .mean()
      .rename(columns={"mood_rating": "avg_mood"}))
  mood_base = alt.Chart(daily_avg).encode(x=alt.X("date_dt:T", title="Date"),
      y=alt.Y("avg_mood:Q", title="Mood (1-5)", scale=alt.Scale(domain=[1, 5])))
  mood_viz = (mood_base.mark_line(color="#3B6E8C")
      + mood_base.mark_circle(size=95).encode(color=alt.Color("avg_mood:Q",
              title="Mood Scale",
              scale=alt.Scale(domain=MOOD_DOMAIN, range=MOOD_COLORS)),
          tooltip=[alt.Tooltip("date_dt:T", title="Date"),
              alt.Tooltip("avg_mood:Q", title="Avg Mood", format=".2f")])).properties(height=260)
  st.altair_chart(mood_viz, use_container_width=True)

  # 2. Color-Coded VADER Sentiment Bar Chart
  st.caption("VADER Sentiment Counts by Date")
  sent_counts = (trend_df.groupby(["date_dt", "vader_sentiment"], as_index=False)
      .size()
      .rename(columns={"size": "count"}))
  sent_viz = (alt.Chart(sent_counts)
      .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
      .encode(x=alt.X("date_dt:T", title="Date"),
          y=alt.Y("count:Q", title="Entries", axis=alt.Axis(tickMinStep=1)),
          color=alt.Color("vader_sentiment:N",
              title="Sentiment",
              scale=alt.Scale(domain=SENT_DOMAIN, range=SENT_COLORS)),
          tooltip=[alt.Tooltip("date_dt:T", title="Date"),
              alt.Tooltip("vader_sentiment:N", title="Sentiment"),
              alt.Tooltip("count:Q", title="Entries")]).properties(height=260))
  st.altair_chart(sent_viz, use_container_width=True)

#Section 3: Word-to-Mood Correlation Messages
st.subheader("Word & Mood Correlation Messages")
if display_df.empty:
  st.info("Add entries (or turn on sample entries) to check word and mood patterns.")
else:
  date_work_df = display_df.copy()
  date_work_df["date_str"] = date_work_df["date"].astype(str).str.strip()
  available_dates = sorted(date_work_df["date_str"].unique().tolist())
  selected_date = st.selectbox("Choose a date to inspect", available_dates)

  day_df = date_work_df[date_work_df["date_str"] == selected_date].copy()
  day_df["journal_text"] = day_df["journal_text"].astype(str).str.strip()
  day_df = day_df[day_df["journal_text"] != ""]
  day_df["mood_rating"] = pd.to_numeric(day_df["mood_rating"], errors="coerce")
  day_df = day_df.dropna(subset=["mood_rating"]).copy()
  day_df["mood_rating"] = day_df["mood_rating"].astype(int)

  if day_df.empty:
    st.info("No valid journal text found for " + selected_date + ".")
  else:
    vectorizer = CountVectorizer(lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        min_df=MIN_DF)
    term_matrix = vectorizer.fit_transform(day_df["journal_text"])
    terms = vectorizer.get_feature_names_out()

    counts_df = pd.DataFrame(term_matrix.toarray(), columns=terms, index=day_df.index)
    counts_df["mood_rating"] = day_df["mood_rating"]

    pair_totals = {}
    for row_idx, row in counts_df.iterrows():
      rating_val = int(row["mood_rating"])
      if rating_val == 1:
        mood_label = "Very Low"
      elif rating_val == 2:
        mood_label = "Low"
      elif rating_val == 3:
        mood_label = "Moderate"
      elif rating_val == 4:
        mood_label = "High"
      else:
        mood_label = "Very High"

      for word in terms:
        word_count = int(row[word])
        if word_count > 0:
          key = (word, rating_val, mood_label)
          if key in pair_totals:
            pair_totals[key] = pair_totals[key] + word_count
          else:
            pair_totals[key] = word_count

    frequent_pairs = []
    for pair_key, total_count in pair_totals.items():
      if total_count >= MIN_WORD_COUNT:
        frequent_pairs.append((pair_key, total_count))

    sorted_pairs = sorted(frequent_pairs, key=lambda item: item[1], reverse=True)

    if sorted_pairs:
      for pair_key, total_count in sorted_pairs[:MAX_INSIGHTS]:
        word_name = pair_key[0]
        rating_num = pair_key[1]
        mood_word = pair_key[2]

        if total_count == 1:
          times_text = "1 time"
        else:
          times_text = str(total_count) + " times"

        message = ("On "
            + selected_date
            + ', when "'
            + word_name
            + '" appeared '
            + times_text
            + ", your mood was "
            + mood_word
            + "="
            + str(rating_num))
        st.write(message)
    

# --- Section 4: Saved Entries ---
st.subheader("Saved Journal Entries")
if real_df.empty:
  st.info("No saved entries yet.")
else:
  st.dataframe(real_df, use_container_width=True, hide_index=True)
