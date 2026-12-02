import streamlit as st
import pandas as pd
import joblib
import re
from pathlib import Path

st.set_page_config(page_title='JobSafe AI', page_icon='🛡️', layout='wide')
BASE = Path(__file__).resolve().parent
@st.cache_resource
def load_model():
    return joblib.load(BASE / 'jobsafe_model.joblib')

st.title('🛡️ JobSafe AI')
st.caption('Fraudulent job posting detection | Educational prototype')
st.info('This tool flags potentially suspicious text. It cannot verify an employer or guarantee that a job is safe. Do not enter personal information.')
try:
    model = load_model()
except Exception:
    st.error('The trained model could not be loaded. Check jobsafe_model.joblib and the package versions.')
    st.stop()

threshold = st.sidebar.slider('Flagging threshold', 0.05, 0.95, 0.50, 0.05)
st.sidebar.caption('Lower thresholds flag more advertisements. Scores are not verified probabilities of real-world fraud.')
patterns = {'Upfront payment': r'\b(upfront fee|registration fee|pay a fee|processing fee|security deposit)\b', 'Sensitive information': r'\b(bank password|otp|verification code|passport copy)\b', 'Unrealistic promises': r'\b(guaranteed income|no experience required|easy money|get rich)\b', 'Urgency': r'\b(act now|immediate payment|limited slots)\b'}

def scores(texts):
    return model.predict_proba(texts)[:, list(model.classes_).index(1)]

single, batch, about = st.tabs(['Analyze a job', 'Batch analysis', 'About the model'])
with single:
    title = st.text_input('Job title')
    description = st.text_area('Job description', height=220)
    if st.button('Analyze advertisement', type='primary'):
        if len(description.split()) < 5:
            st.warning('Enter a description with at least five words.')
        else:
            text = (title + ' ' + description).strip()
            score = float(scores([text])[0])
            st.metric('Model fraud score', f'{score:.1%}')
            if score >= threshold:
                st.warning('Flagged for further review')
            else:
                st.info('Not flagged by this model — verify independently.')
            st.bar_chart(pd.DataFrame({'Model score':[1-score,score]},index=['Class 0: legitimate','Class 1: fraudulent']))
            flags = [name for name, pattern in patterns.items() if re.search(pattern,text,re.I)]
            st.subheader('Rule-based warning signs (separate from AI)')
            st.write(', '.join(flags) if flags else 'No listed keyword patterns found. This does not establish safety.')
            st.write('Verify the employer through official channels. Avoid upfront payments and sharing sensitive information.')
with batch:
    st.write('Upload a CSV with title and description columns. Use anonymized text only.')
    f = st.file_uploader('CSV file',type=['csv'])
    if f is not None:
        try:
            data = pd.read_csv(f,nrows=1001)
            if not {'title','description'}.issubset(data.columns) or len(data)>1000 or data.empty:
                st.error('Provide 1–1000 rows with title and description columns.')
            else:
                valid = data.description.fillna('').astype(str).str.split().str.len() >= 5
                if valid.any():
                    text = data.loc[valid,'title'].fillna('').astype(str)+' '+data.loc[valid,'description'].fillna('').astype(str)
                    data.loc[valid,'fraud_score'] = scores(text)
                else:
                    data['fraud_score'] = float('nan')
                data['assessment'] = ['Insufficient text' if pd.isna(x) else 'Review' if x>=threshold else 'Not flagged' for x in data.fraud_score]
                st.bar_chart(data.assessment.value_counts())
                st.dataframe(data)
                st.download_button('Download results',data.to_csv(index=False),'jobsafe_results.csv','text/csv')
        except Exception:
            st.error('Could not analyze this CSV. Check its format.')
with about:
    st.write('EMSCAD historical job postings (2012–2014). English text only; title and description are the model inputs. Historical labels are not independently verified by this app. Performance on modern advertisements and other languages is unknown.')
    st.write('The application does not intentionally save submitted text to disk. Text is sent to the cloud server for processing. Do not submit confidential information.')
