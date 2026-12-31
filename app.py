import datetime as dt
from pathlib import Path
import pandas as pd
import altair as alt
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
MAX_INSIGHTS = 2
COLUMNS = ["date", "mood_rating", "vader_sentiment", "journal_text"]
SAMPLE_ROWS = [{"date": "2026-12-26", "mood_rating": 2,
        "journal_text": "Exams are coming up and I feel very stressed tonight. I am preparing for my exams, hope it goes well. I will relax after exams"},
         {"date": "2026-12-27", "mood_rating": 3,
        "journal_text": "Regular day, did some reading and organized my notes."},
         {"date": "2026-12-28", "mood_rating": 4,
        "journal_text": "Finished my assignment and went for a quiet walk. Walking helped me feel relaxed"},
         {"date": "2026-12-29", "mood_rating": 5,
        "journal_text": "Great day talking with friends and feeling really calm."}]

st.set_page_config(page_title=PAGE_TITLE, layout="centered")
st.title(PAGE_TITLE)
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
st.subheader("Log a Journal Entry")
with st.form("journal_form", clear_on_submit=True):
  entry_date = st.date_input("Date", value=dt.date.today())
  slider_label = (" Enter Mood Rating (" + str(MIN_MOOD) + " = Low, " + str(MAX_MOOD) + " = High)")
  mood_rating = st.slider(slider_label, min_value=MIN_MOOD, max_value=MAX_MOOD, value=DEFAULT_MOOD)
  journal_text = st.text_area("Journal Entry", placeholder="Write how your day went...", height=110)
  submitted = st.form_submit_button("Save Entry")
if submitted:
  cleaned_text = journal_text.strip()
  if not cleaned_text:
    st.warning("Please write a journal entry before saving.")
  else:
    compound = float(analyzer.polarity_scores(cleaned_text)["compound"])
    if compound <= NEG_CUTOFF:
      sentiment_label = "Negative"
    elif compound >= POS_CUTOFF:
      sentiment_label = "Positive"
    else:
      sentiment_label = "Neutral"
   
    new_row = pd.DataFrame([{"date": str(entry_date),"mood_rating": int(mood_rating),
        "vader_sentiment": sentiment_label,"journal_text": cleaned_text}])
    updated_df = pd.concat([st.session_state["journal_df"], new_row], ignore_index=True)
    st.session_state["journal_df"] = updated_df
    updated_df.to_csv(DATA_FILE, index=False)
    score_text = str(round(compound, 2))
    st.success("Entry saved for "+ str(entry_date)+ " sentiment: "+ sentiment_label + ", score: "+ score_text)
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
    sample_list.append({"date": item["date"], "mood_rating": int(item["mood_rating"]),
        "vader_sentiment": s_label, "journal_text": item["journal_text"]})
  sample_df = pd.DataFrame(sample_list, columns=COLUMNS)
  display_df = pd.concat([sample_df, real_df], ignore_index=True)
else:
  display_df = real_df

# Section 2: Mood & Sentiment Charts
MOOD_DOMAIN = [1, 3, 5]
MOOD_COLORS = ["#C85A53", "#D4AC3B", "#2B6CB0"]  # Low (1) -> Mid (3) -> High (5)
st.subheader("Mood Trend Over Time")
if display_df.empty:
  st.info("Add journal entries above (or turn on the sample entries toggle) to view mood charts.")
else:
  trend_df = display_df.copy()
  trend_df["date_dt"] = pd.to_datetime(trend_df["date"], errors="coerce")
  trend_df["mood_rating"] = pd.to_numeric(trend_df["mood_rating"], errors="coerce")
  trend_df = trend_df.dropna(subset=["date_dt", "mood_rating"]).sort_values("date_dt")

  # 1. Color-Coded Mood Trend Line + Points
  daily_avg = (trend_df.groupby("date_dt", as_index=False)["mood_rating"].mean().rename(columns={"mood_rating": "avg_mood"}))
  mood_base = alt.Chart(daily_avg).encode(x=alt.X("date_dt:T", title="Date"), y=alt.Y("avg_mood:Q", title="Mood (1-5)", scale=alt.Scale(domain=[1, 5])))
  mood_viz = (mood_base.mark_line(color="#3B6E8C") + mood_base.mark_circle(size=95).encode(color=alt.Color("avg_mood:Q",
              title="Mood Scale", scale=alt.Scale(domain=MOOD_DOMAIN, range=MOOD_COLORS)),
          tooltip=[alt.Tooltip("date_dt:T", title="Date"), alt.Tooltip("avg_mood:Q", title="Avg Mood", format=".2f")])).properties(height=260)
  st.altair_chart(mood_viz, use_container_width=True)

 
#Section 3: Word-to-Mood Correlation Messages
st.subheader("Useful Insights!:")
if display_df.empty:
  st.info("Add entries (or turn on sample entries) to check word and mood patterns.")
else:
  notes_df = display_df.copy()
  notes_df["date_str"] = notes_df["date"].astype(str).str.strip()
  dates_list = sorted(notes_df["date_str"].unique().tolist())
  chosen_date = st.selectbox("Select a date", dates_list)

  filtered_df = notes_df[notes_df["date_str"] == chosen_date].copy()
  filtered_df["journal_text"] = (filtered_df["journal_text"].astype(str).str.strip())
  filtered_df = filtered_df[filtered_df["journal_text"] != ""]
  filtered_df["mood_rating"] = pd.to_numeric(filtered_df["mood_rating"], errors="coerce")
  filtered_df = filtered_df.dropna(subset=["mood_rating"]).copy()
  filtered_df["mood_rating"] = filtered_df["mood_rating"].astype(int)

  if filtered_df.empty:
    st.info("No journal text found for " + chosen_date + ".")
  else:
    vec= CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",min_df=MIN_DF)
    mat= vec.fit_transform(filtered_df["journal_text"])
    vocab= vec.get_feature_names_out()
    word_sums=mat.sum(axis=0).A1
    avg_day_mood = float(filtered_df["mood_rating"].mean())
    avg_mood_rounded = str(round(avg_day_mood, 1))

    repeated_words = []
    idx = 0
    while idx < len(vocab):
      w_name = str(vocab[idx])
      w_count = int(word_sums[idx])
      if w_count >= MIN_WORD_COUNT:
        repeated_words.append((w_count, w_name))
      idx = idx + 1
    repeated_words.sort(reverse=True)
    if repeated_words:
      shown = 0
      for w_count, w_name in repeated_words:
        if shown < MAX_INSIGHTS:
          line_msg = ("On "+ chosen_date + ', you wrote "' + w_name + '" '+ str(w_count) + " times (average mood rating that day: "+ avg_mood_rounded + "/5).")
          st.write(line_msg)
          shown = shown + 1

    

# --- Section 4: Saved Entries ---
st.subheader("My Entries")
open_my_entries = st.toggle("View My Entries", value=False)
if open_my_entries:
  if real_df.empty:
    st.info("No saved entries yet. Turn on 'Include sample entries' above to preview sample entries by date.")
  else:
    my_df = real_df.copy()
    my_df["date_str"] = my_df["date"].astype(str).str.strip()
    unique_entry_dates = sorted(my_df["date_str"].unique().tolist(), reverse=True)
    for grp_date in unique_entry_dates:
      st.markdown("**Date: " + grp_date + "**")
      grp_rows = my_df[my_df["date_str"] == grp_date]
      entry_num = 1
      for _, r_item in grp_rows.iterrows():
        m_val = str(r_item["mood_rating"])
        s_val = str(r_item["vader_sentiment"])
        t_val = str(r_item["journal_text"])
        st.write( "Entry "+ str(entry_num)+ " | Mood: " + m_val + "/5 | VADER Sentiment: "+ s_val)
        st.write(t_val)
        st.divider()
        entry_num = entry_num + 1
