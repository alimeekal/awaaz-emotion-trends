import streamlit as st, pandas as pd, numpy as np, torch, torch.nn as nn, altair as alt
from transformers import AutoTokenizer, AutoModel

import time
# right before: tok, enc, clf, mu, sd, classes = load_all()
t0 = time.perf_counter()
# right after: bar.empty()
st.caption(f'Processed {len(df)} clips in {time.perf_counter()-t0:.1f} s')

ENC = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
st.set_page_config(page_title='Podcast Emotion Trends', layout='wide')
st.title('Podcast Emotion Trends')

@st.cache_resource
def load_all():
    tok = AutoTokenizer.from_pretrained(ENC)
    enc = AutoModel.from_pretrained(ENC).eval()
    ck = torch.load('emotion_model_minilm.pt', map_location='cpu', weights_only=False)
    clf = nn.Sequential(nn.Linear(384, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 12))
    clf.load_state_dict(ck['state']); clf.eval()
    return tok, enc, clf, ck['mu'], ck['sd'], ck['classes']

def predict(texts, tok, enc, clf, mu, sd, classes, bar, bs=32):
    order = np.argsort([len(t) for t in texts]); out = np.zeros(len(texts), dtype=int)
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i+bs]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=128, return_tensors='pt')
            h = enc(**b).last_hidden_state; m = b['attention_mask'].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)
            out[idx] = clf((e - torch.as_tensor(mu)) / torch.as_tensor(sd)).argmax(1).numpy()
            bar.progress(min(1.0, (i + bs) / len(texts)))
    return [classes[k] for k in out]

up = st.file_uploader('Upload a CSV of a transcribed podcast episode (columns: start_s, transcript)', type='csv')
if up:
    df = pd.read_csv(up)
    missing = [c for c in ['start_s', 'transcript'] if c not in df.columns]
    if missing:
        st.error(f'Missing required column(s): {", ".join(missing)}. The CSV needs start_s and transcript.')
        st.stop()
    df = df.sort_values('start_s').reset_index(drop=True)
    df['transcript'] = df['transcript'].fillna('').astype(str)
    tok, enc, clf, mu, sd, classes = load_all()
    bar = st.progress(0.0, text='Predicting emotions...')
    df['predicted_emotion'] = predict(df['transcript'].tolist(), tok, enc, clf, mu, sd, classes, bar)
    bar.empty()
    df['minute'] = df['start_s'] / 60
    df['bin_min'] = (df['start_s'] // 300 * 5).astype(int)

    st.subheader('Predictions')
    st.dataframe(df[['start_s', 'transcript', 'predicted_emotion']], use_container_width=True)
    st.download_button('Download predictions (CSV)',
                       df[['start_s', 'transcript', 'predicted_emotion']].to_csv(index=False).encode('utf-8'),
                       'predictions.csv', 'text/csv')

    st.subheader('Emotion trends (share per 5-minute bin)')
    share = pd.crosstab(df['bin_min'], df['predicted_emotion'], normalize='index').reset_index()
    long = share.melt('bin_min', var_name='emotion', value_name='share')
    st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X('bin_min:Q', title='minutes from start'), y=alt.Y('share:Q', title='share of clips'),
        color='emotion:N', tooltip=['bin_min', 'emotion', alt.Tooltip('share:Q', format='.2f')]),
        use_container_width=True)

    st.subheader('Per-clip emotion timeline')
    st.altair_chart(alt.Chart(df).mark_circle(size=60).encode(
        x=alt.X('minute:Q', title='minutes from start'),
        y=alt.Y('predicted_emotion:N', title=None), color='predicted_emotion:N',
        tooltip=['minute', 'predicted_emotion', 'transcript']), use_container_width=True)