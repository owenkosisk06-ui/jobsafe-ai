import re
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='JobSafe AI', page_icon='🛡️', layout='centered')
BASE = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    return joblib.load(BASE / 'jobsafe_model.joblib')

PATTERNS = {
    'Upfront payment': r'\b(upfront (?:fee|payment)|registration fee|pay a fee|processing fee|security deposit)\b',
    'Sensitive information': r'\b(bank password|otp|verification code|passport copy|bank account details)\b',
    'Unrealistic earnings promises': r'\b(guaranteed income|easy money|get rich|guaranteed earnings)\b',
    'Pressure to act quickly': r'\b(act now|apply immediately|limited slots|limited positions)\b',
    'Limited recruitment screening': r'\b(no interview|no experience required|immediate employment)\b',
}
JOB_WORDS = re.compile(r'\b(job|jobs|work|working|employment|employer|employee|hiring|hire|recruitment|recruiting|recruit|vacancy|vacancies|position|positions|candidate|candidates|applicant|applicants|apply|salary|wages|interview|assistant|developer|engineer|staff|intern|internship|cashier|driver|manager|teacher|responsibilities|duties|experience|qualifications|part-time|full-time|data entry|career|resume|cv)\b', re.I)
CJK = re.compile(r'[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]')

def validate(title, description):
    text = title + ' ' + description
    if not description.strip():
        return 'Insufficient text', 'Enter a job description first.'
    letters = sum(c.isalpha() for c in text)
    if len(CJK.findall(text)) >= 5 and len(CJK.findall(text)) / max(letters, 1) > 0.2:
        return 'Unsupported language', 'This prototype supports English advertisements only. Translate the advertisement into English before analysis; translation can affect scores.'
    if len(re.findall(r'[A-Za-z]+', description)) < 5:
        return 'Insufficient text', 'Enter a description with at least five English words.'
    if not JOB_WORDS.search(text):
        return 'Relevance check', 'No common recruitment terms detected. Please provide a job advertisement with more context.'
    return None, None

def normalize(title, description):
    return re.sub(r'\s+', ' ', title + ' ' + description).strip().lower()

def warnings(text):
    return [name for name, pattern in PATTERNS.items() if re.search(pattern, text, re.I)]

def assess(score, threshold):
    return 'Review' if score >= threshold else 'Not flagged'

st.title('🛡️ JobSafe AI')
st.caption('Recruitment fraud screening | Version 2.0 | Educational prototype')
st.info('Screen suspicious English job advertisements. A score is not proof of fraud or safety. Do not submit personal or confidential information.')
try:
    model = load_model()
except Exception:
    st.error('Unable to load the trained model. Check jobsafe_model.joblib and package versions.')
    st.stop()

def scores(texts):
    return model.predict_proba(texts)[:, list(model.classes_).index(1)]

threshold = st.sidebar.slider('Flagging threshold', 0.05, 0.95, 0.50, 0.05)
st.sidebar.caption('Lower thresholds flag more advertisements. This is a screening setting, not a verified fraud probability.')
st.sidebar.markdown('**Supported input:** English job advertisements')

single, batch, about = st.tabs(['Analyze a job', 'Batch analysis', 'About the model'])
with single:
    st.subheader('Analyze an advertisement')
    st.caption('Paste a job title and description, or try a fictional example.')
    examples = {'Custom input': ('',''), 'Library assistant': ('University Library Assistant','Assist students, organize books and maintain library records. Apply through the university recruitment portal.'), 'Suspicious online job': ('Online Work From Home','Earn guaranteed income working from home. Pay a registration fee of $100 before starting.'), 'Ambiguous job': ('Restaurant Assistant','Flexible working hours, good salary and immediate start. No experience required.')}
    def fill_example():
        st.session_state['job_title'], st.session_state['job_description'] = examples[st.session_state['example']]
        st.session_state.pop('analysis', None)
    st.selectbox('Example advertisement', list(examples), key='example', on_change=fill_example)
    with st.form('job_form'):
        title = st.text_input('Job title', key='job_title', max_chars=300)
        description = st.text_area('Job description', key='job_description', height=170, max_chars=20000)
        submitted = st.form_submit_button('Analyze advertisement', type='primary', use_container_width=True)
    if submitted:
        st.session_state.pop('analysis', None)
        status, message = validate(title, description)
        if status:
            st.warning(message)
        else:
            try:
                text = normalize(title, description)
                st.session_state['analysis'] = (title, float(scores([text])[0]), warnings(text))
            except Exception:
                st.error('Analysis failed. Check the model and try again.')
    if 'analysis' in st.session_state:
        name, score, flags = st.session_state['analysis']
        st.divider()
        st.subheader('Screening results')
        st.caption(name or 'Untitled advertisement')
        st.metric('Model fraud score', f'{score:.1%}')
        if score >= threshold:
            st.warning('Flagged for further review — not proof of fraud.')
        else:
            st.info('Not flagged by this model — not a guarantee of safety.')
        st.write(f'Legitimate class score: **{1-score:.1%}**')
        st.progress(float(1-score))
        st.write(f'Fraudulent class score: **{score:.1%}**')
        st.progress(float(score))
        if abs(score-threshold) <= 0.10:
            st.caption('Near the selected threshold: a small threshold change may alter the assessment.')
        st.subheader('Rule-based warning signs')
        st.caption('Separate keyword checks, not explanations of the AI prediction.')
        if flags:
            for flag in flags:
                st.write('• '+flag)
            st.caption('Some warning phrases also occur in legitimate job advertisements.')
        else:
            st.write('No listed keyword patterns found. This does not establish safety.')
        st.subheader('Recommended next steps')
        st.write('Verify the employer using official contact channels. Request clear duties and payment terms. Avoid upfront payments and never share passwords or verification codes.')
        st.download_button('Download assessment', pd.DataFrame([{'title':name,'fraud_score':score,'threshold':threshold,'assessment':assess(score,threshold),'warning_signs':'; '.join(flags)}]).to_csv(index=False), 'jobsafe_assessment.csv','text/csv')
with batch:
    st.subheader('Batch screening')
    st.write('Upload a CSV with title and description columns (1–1,000 rows). Use anonymized English text only.')
    template = pd.DataFrame([{'title':'Library Assistant','description':'Assist students and organize books. Apply through the university recruitment portal.'}])
    st.download_button('Download CSV template',template.to_csv(index=False),'jobsafe_template.csv','text/csv')
    f = st.file_uploader('CSV file', type=['csv'])
    if f is not None:
        try:
            if f.size > 5*1024*1024:
                raise ValueError('CSV exceeds 5 MB.')
            data = pd.read_csv(f,nrows=1001)
            if not {'title','description'}.issubset(data.columns) or not 1<=len(data)<=1000:
                raise ValueError('Provide 1–1,000 rows with title and description columns.')
            data = data[['title','description']].fillna('').astype(str).copy()
            data['fraud_score'] = float('nan')
            data['assessment'] = ''
            data['warning_signs'] = ''
            valid = []
            texts = []
            for i,row in data.iterrows():
                if len(row.title)>300 or len(row.description)>20000:
                    data.at[i,'assessment']='Input too long'
                    continue
                status,_ = validate(row.title,row.description)
                if status:
                    data.at[i,'assessment']=status
                else:
                    text=normalize(row.title,row.description)
                    valid.append(i); texts.append(text)
                    data.at[i,'warning_signs']='; '.join(warnings(text))
            if valid:
                values=scores(texts)
                data.loc[valid,'fraud_score']=values
                data.loc[valid,'assessment']=[assess(v,threshold) for v in values]
            flagged=int((data.assessment=='Review').sum())
            clear=int((data.assessment=='Not flagged').sum())
            for label,value in [('Total inputs',len(data)),('Flagged for review',flagged),('Not flagged',clear),('Not analyzed',len(data)-len(valid))]:
                st.write(f'**{label}: {value}**')
                if label!='Total inputs': st.progress(value/len(data))
            st.caption('Rejected inputs have no model score. These counts are not accuracy measurements.')
            st.dataframe(data,hide_index=True,use_container_width=True,column_config={'fraud_score':st.column_config.NumberColumn('Fraud score (0–1)',format='%.4f')})
            # Neutralize spreadsheet formula prefixes in downloaded user text.
            export=data.copy()
            for col in ['title','description']:
                export[col]=export[col].map(lambda x: "'"+x if x.lstrip().startswith(('=','+','-','@')) else x)
            st.download_button('Download results',export.to_csv(index=False),'jobsafe_results.csv','text/csv')
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            st.error('Could not analyze this CSV. Check the format and model availability.')
with about:
    st.subheader('Model card')
    st.write('**Dataset:** Employment Scam Aegean Dataset (EMSCAD), historical postings from 2012–2014.')
    st.write('**Inputs:** English job title and description. **Method:** TF-IDF and supervised binary classification.')
    st.write('**Loaded classifier:** '+type(model.steps[-1][1]).__name__ if hasattr(model,'steps') else '**Loaded classifier:** '+type(model).__name__)
    st.write('**Limitations:** Historical data, class imbalance, possible false alarms and missed scams, and unknown performance on modern or multilingual advertisements. Scores are not calibrated real-world fraud probabilities.')
    st.write('**Input screening:** Basic recruitment keyword and East Asian script checks are heuristics, not reliable language or relevance classifiers. Some valid jobs may be rejected and unrelated text may still pass.')
    st.write('**Privacy:** Inputs are transmitted to the cloud server. The application does not intentionally save submitted text to disk; single results are kept in session state. Do not submit confidential information.')
    st.write('**Intended use:** Educational screening only. Do not use to automatically reject employers or make hiring decisions.')
    st.markdown('[Dataset source](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)')
