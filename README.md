# Awaaz: Urdu Podcast Emotion Trends

A Streamlit app that predicts the emotion of each clip in a transcribed Urdu podcast
episode and shows how emotions change over the episode.

**Live app:** https://awaaz-emotion-trends.streamlit.app

## How to use
1. Prepare a CSV with at least two columns:
   - `start_s`: clip start time in seconds
   - `transcript`: the Urdu text of the clip
2. Upload it in the app. If a required column is missing, the app shows an error message.
3. You get:
   - a table of predicted emotions, downloadable as CSV
   - a graph of the share of each emotion per 5-minute bin
   - a per-clip emotion timeline

## How it works
1. Each transcript is embedded with `paraphrase-multilingual-MiniLM-L12-v2` (384-d, mean pooling).
2. A small PyTorch MLP predicts one of 12 emotions: anger, contempt, disgust, excited, fear,
   happy, hopeful, neutral, sad, sarcastic, surprise, sympathetic.
3. The MLP was trained with focal loss and a class-balanced sampler, both implemented from
   scratch, to handle the heavy dominance of the neutral class.

## Files
- `app.py`: the Streamlit app
- `emotion_model_minilm.pt`: trained classifier weights and normalisation statistics
- `requirements.txt`: dependencies

## Limitations
- The model reads text only, so emotions carried by tone (sarcasm, contempt, disgust) are
  hard to detect. Scores on rare emotions are low.
- It was trained on human-corrected transcripts, while uploaded transcripts are usually raw
  speech-recognition output with errors and repeated words.
- Intended for research and learning, not for decisions about people.

No training data, audio, or labels are included in this repository.