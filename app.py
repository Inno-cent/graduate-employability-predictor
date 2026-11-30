"""Streamlit user interface. Run: streamlit run app.py"""
import streamlit as st
from model_core import FEATURES, SKILLS, CATEGORIES, LABELS, load_model, predict_profile

st.set_page_config(page_title='Graduate Employability Predictor',page_icon='🎓',layout='wide')
st.markdown('''<style>
.block-container {max-width: 1050px;padding-top:2rem}
.hero {padding:20px 25px;background:#15334a;color:#ffffff;border-radius:14px;margin-bottom:20px}
.hero h1 {color:#ffffff;font-size:2rem;margin:0}
.hero p {color:#e3eff7;margin:9px 0 0}
.small-note {color:#5d6975;font-size:.9rem}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🎓 Graduate Employability Predictor</h1><p>Research demonstration</p></div>',unsafe_allow_html=True)
try:
    model,meta=load_model()
except Exception as exc:
    st.error(f'Model could not be loaded: {exc}. Run `python train_model.py` first.')
    st.stop()

st.info('This is an experimental model trained on 250 graduate records. Its predictions are not guarantees, hiring decisions, or reliable measures of an individual’s worth or potential.')
with st.expander('About the model and its measured performance',expanded=False):
    st.write(f"**Selected algorithm:** {meta['selected_model']} (chosen by five-fold cross-validation F1)")
    st.write(f"**Training:** {meta['training_rows']} records · **Held-out test:** {meta['test_rows']} records")
    st.dataframe([{'Model':r['model'],'CV F1':r['cv_f1'],'Test accuracy':r['test_accuracy'],'Test F1':r['test_f1']} for r in meta['results']],use_container_width=True,hide_index=True)
    st.caption(meta['limitations'])

options=meta['category_options']
with st.form('profile_form'):
    st.subheader('1. Academic background and practical experience')
    a,b=st.columns(2)
    profile={}
    for i,field in enumerate(CATEGORIES):
        target=a if i%2==0 else b
        values=options[field]
        preferred={'internship_completed':'No','experience_duration':'None','internship_sector':'Not Applicable','professional_certification':'No','practical_projects':'No','extracurricular_activities':'No'}.get(field)
        index=values.index(preferred) if preferred in values else 0
        profile[field]=target.selectbox(LABELS[field],values,index=index)
    st.subheader('2. Skills at the time of graduation')
    st.caption('Rate your skills as they were at graduation: 1 = very low, 5 = very high.')
    left,right=st.columns(2)
    for i,field in enumerate(SKILLS):
        profile[field]=(left if i%2==0 else right).slider(LABELS[field],1,5,3)
    submitted=st.form_submit_button('Predict employment outcome',type='primary',use_container_width=True)

if submitted:
    if profile['internship_completed']=='No' and profile['internship_sector']!='Not Applicable':
        st.warning('You selected no internship, but chose an internship sector. Please select “Not Applicable” for internship sector.')
    else:
        try:
            predicted,prob=predict_profile(model,profile)
            st.divider()
            st.subheader('Model prediction')
            st.metric('Estimated probability of employment within 12 months',f'{prob:.1%}')
            st.progress(min(max(prob,0.),1.))
            st.write('**Predicted class:** '+('Employed within 12 months' if predicted==1 else 'Not employed within 12 months'))
            st.caption('The 50% classification threshold is a software convention, not a guaranteed real-world employment threshold. The probability may be poorly calibrated.')
            st.warning('Do not use this output to screen job applicants or make significant decisions about individuals. The model has modest validation performance and is designed only for research demonstration.')
        except Exception as exc:
            st.error(f'Could not generate prediction: {exc}')

st.divider()
st.caption('No personal names or account details are requested or saved by this application. Inputs are processed locally by the model.')
