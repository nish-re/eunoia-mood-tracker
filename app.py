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
MIN_WORD_COUNT = 2
MAX_INSIGHTS = 2
MOOD_TEXT_LABELS = {1: "Very Bad", 2: "Bad", 3: "Neutral", 4: "Good", 5: "Very Good"}
COLUMNS = ["date", "mood_rating", "vader_sentiment", "journal_text"]
SAMPLE_ROWS = [{"date": "2026-12-26", "mood_rating": 2,
        "journal_text": "I had two practice exams today and felt pretty overwhelmed by the syllabus. Reviewing my exam notes late at night made me tired, though finishing the checklist gave me a small sense of relief."},
         {"date": "2026-12-27", "mood_rating": 3,
        "journal_text": "Spent the morning planning my study schedule and reading a chapter on time management. It was an ordinary day"},
         {"date": "2026-12-28", "mood_rating": 4,
        "journal_text": "Wrapped up my project outline earlier than expected and went for an evening walk in the park. Getting fresh air on my walk really helped clear my head."},
         {"date": "2026-12-29", "mood_rating": 5,
        "journal_text": "Had a long, relaxing conversation with close friends after class and felt genuinely calm. Everything felt balanced and manageable going into the week."},
        {"date": "2026-12-30", "mood_rating": 3,
        "journal_text": " Wrote some study notes and reviewed practice questions. It felt like a calm, steady day getting back into routine."},
        {"date": "2026-12-31", "mood_rating": 4,
        "journal_text": "Finished my weekly tasks early and tidied up my desk for the new year. Feeling clear-headed and ready for what awaits me."},
        {"date": "2027-01-01", "mood_rating": 4,
        "journal_text": "Started the day slowly with a quiet walk outside and some light planning. Going for a walk helped me feel positive."}]
        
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
  slider_label = (" Enter Current Mood: ")
  mood_rating = st.slider(slider_label, min_value=MIN_MOOD, max_value=MAX_MOOD, value=DEFAULT_MOOD)
  mood_meaning = MOOD_TEXT_LABELS.get(int(mood_rating), "Neutral")
  st.caption("Selected Mood: " + str(int(mood_rating)) + " is " + mood_meaning)
  journal_text = st.text_area("Journal Entry", placeholder="Write how your day went...", height=110)
  submitted = st.form_submit_button("Save Entry")
        
if submitted:
  cleaned_text = journal_text.strip()
  if not cleaned_text:
    st.warning("Please write a journal entry before saving.")
  else:
    compound = int(analyzer.polarity_scores(cleaned_text)["compound"])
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
sample_df = pd.DataFrame(columns=COLUMNS)
if show_samples:
  sample_list = []
  sample_notes_lines = []
  s_idx = 1
  for item in SAMPLE_ROWS:
    s_compound = int(analyzer.polarity_scores(item["journal_text"])["compound"])
    if s_compound <= NEG_CUTOFF:
      s_label = "Negative"
    elif s_compound >= POS_CUTOFF:
      s_label = "Positive"
    else:
      s_label = "Neutral"
    s_score_str = str(round(s_compound, 2))
    sample_list.append({"date": item["date"], "mood_rating": int(item["mood_rating"]),
        "vader_sentiment": s_label, "journal_text": item["journal_text"]})
    sample_notes_lines.append("Sample "+ str(s_idx) + " ("+ item["date"] + "): VADER Sentiment = "
        + s_label + " (compound score: " + s_score_str + ")")
    s_idx = s_idx + 1
  sample_df = pd.DataFrame(sample_list, columns=COLUMNS)
  display_df = pd.concat([sample_df, real_df], ignore_index=True)
  st.caption("VADER Sentiment on Sample (Testing) Entries")
  for s_line in sample_notes_lines:
    st.write(s_line)
else:
  display_df = real_df

# Section 2: Mood & Sentiment Charts
MOOD_DOMAIN = [1, 3, 5]
MOOD_COLORS = ["#C85A53", "#D4AC3B", "#2B6CB0"]  # Low (1) -> Mid (3) -> High (5)
st.subheader("Mood Trend Over Time")
if display_df.empty:
  st.info("Add journal entries above (or turn on sample entries) to view mood charts.")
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
    day_mood_int = int(round(float(filtered_df["mood_rating"].mean())))
    day_mood_text = MOOD_TEXT_LABELS.get(day_mood_int, "Neutral")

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
          line_msg = ("On "+ chosen_date + ', you wrote "' + w_name + '" '+ str(w_count) + " times when your mood was " + str(day_mood_int) + " ("+ day_mood_text  + ").")
          st.write(line_msg)
          shown = shown + 1

    

# --- Section 4: Saved Entries ---
st.subheader("My Entries")
open_my_entries = st.toggle("View My Entries", value=False)
if open_my_entries:
  if show_samples and not sample_df.empty:
    st.markdown("# Sample/Testing Entries")
    s_my_df = sample_df.copy()
    s_my_df["date_str"] = s_my_df["date"].astype(str).str.strip()
    s_dates = sorted(s_my_df["date_str"].unique().tolist(), reverse=True)

    for s_date in s_dates:
      st.markdown("Date: " + s_date)
      s_rows = s_my_df[s_my_df["date_str"] == s_date]
      s_num = 1
      for _, s_row in s_rows.iterrows():
        s_mood_int = int(s_row["mood_rating"])
        s_mood_word = MOOD_TEXT_LABELS.get(s_mood_int, "Neutral")
        st.write("Sample Entry "+ str(s_num) + " | Mood: " + str(s_mood_int) + " (" + s_mood_word + ") | VADER Sentiment: " + str(s_row["vader_sentiment"]))
        st.write(str(s_row["journal_text"]))
        st.divider()
        s_num = s_num + 1

  # User-entered saved entries protected by a password text input
  st.markdown("#Saved User Entries (Password Protected)")
  entered_pass = st.text_input("Enter password to view saved user entries", type="password")
  if entered_pass == "":
    st.info("Enter the password above to view saved user entries.")
  elif entered_pass != "eunoia-test-pass":
    st.error("Incorrect password.")
  else:
    if real_df.empty:
      st.info("No saved user entries yet.")
    else:
      my_df = real_df.copy()
      my_df["date_str"] = my_df["date"].astype(str).str.strip()
      unique_entry_dates = sorted(my_df["date_str"].unique().tolist(), reverse=True)

      for grp_date in unique_entry_dates:
        st.markdown("Date: " + grp_date)
        grp_rows = my_df[my_df["date_str"] == grp_date]
        entry_num = 1
        for _, r_item in grp_rows.iterrows():
          r_mood_int = int(r_item["mood_rating"])
          r_mood_word = MOOD_TEXT_LABELS.get(r_mood_int, "Neutral")
          s_val = str(r_item["vader_sentiment"])
          t_val = str(r_item["journal_text"])
          st.write("Entry " + str(entry_num) + " | Mood: "+ str(r_mood_int) + " (" + r_mood_word + ") | VADER Sentiment:" + s_val)
          st.write(t_val)
          st.divider()
          entry_num = entry_num + 1
