# ==========================
# WhatsApp Group Chat Analyzer (Updated)
# ==========================

import pandas as pd
import re
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from textblob import TextBlob

# ==========================
# Step 1: Chat File Path
# ==========================
# Chat file should be in same folder as analyzer.py
file_path = 'group_chat.txt'

# ==========================
# Step 2: Read Chat File
# ==========================
with open(file_path, 'r', encoding='utf-8') as f:
    data = f.readlines()

# ==========================
# Step 3: Parse Messages
# ==========================
messages = []
dates = []
times = []
senders = []

# WhatsApp group message pattern
pattern = r"(\d{2}/\d{2}/\d{4}), (\d{1,2}:\d{2} [ap]m) - (.*?): (.*)"

for line in data:
    match = re.match(pattern, line)
    if match:
        date, time, sender, message = match.groups()
        dates.append(date)
        times.append(time)
        senders.append(sender)
        messages.append(message)

# Create DataFrame
df = pd.DataFrame({'Date': dates, 'Time': times, 'Sender': senders, 'Message': messages})

print("===== First 10 Messages =====")
print(df.head(10))

# ==========================
# Step 4: Most Active Users
# ==========================
print("\n===== Most Active Users =====")
print(df['Sender'].value_counts())

# ==========================
# Step 5: Messages Per Day
# ==========================
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)  # <-- fixed dayfirst
daily_msgs = df.groupby('Date').count()['Message']
plt.figure(figsize=(12,6))
daily_msgs.plot(kind='line', title="Messages per Day")
plt.xlabel("Date")
plt.ylabel("Number of Messages")
plt.grid(True)
plt.show()

# ==========================
# Step 6: Word Cloud
# ==========================
text = " ".join(df['Message'])
wc = WordCloud(width=800, height=400, background_color='white').generate(text)
plt.figure(figsize=(12,6))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title("Most Common Words in Chat")
plt.show()

# ==========================
# Step 7: Sentiment Analysis
# ==========================
df['Polarity'] = df['Message'].apply(lambda x: TextBlob(x).sentiment.polarity)
avg_sentiment = df.groupby('Sender')['Polarity'].mean()
print("\n===== Average Sentiment per User =====")
print(avg_sentiment)

# ==========================
# Step 8: Top 10 Most Used Words
# ==========================
all_words = " ".join(df['Message']).split()
word_count = pd.Series(all_words).value_counts().head(10)
print("\n===== Top 10 Most Used Words =====")
print(word_count)

# ==========================
# Step 9: Messages per Sender Bar Chart
# ==========================
plt.figure(figsize=(10,5))
df['Sender'].value_counts().plot(kind='bar', title="Messages per Sender")
plt.xlabel("Sender")
plt.ylabel("Number of Messages")
plt.show()
