"""Shared data schema, model training, and prediction used by both UIs."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / 'data' / 'model_ready_features.csv'
MODEL_FILE = ROOT / 'models' / 'employability_pipeline.joblib'
META_FILE = ROOT / 'models' / 'model_info.json'
SKILLS = ["digital_literacy", "software_proficiency", "data_analysis_skills", "technical_problem_solving", "overall_technical_skills", "communication_skills", "teamwork_skills", "critical_thinking", "leadership_skills", "time_management"]
CATEGORIES = ["field_of_study", "degree_classification", "internship_completed", "experience_duration", "professional_certification", "practical_projects", "extracurricular_activities", "internship_sector"]
FEATURES = SKILLS + CATEGORIES
TARGET = 'employed_within_12_months'
LABELS = {
 "digital_literacy":"Digital literacy", "software_proficiency":"Software proficiency", "data_analysis_skills":"Data analysis", "technical_problem_solving":"Technical problem-solving", "overall_technical_skills":"Overall technical skills", "communication_skills":"Communication", "teamwork_skills":"Teamwork", "critical_thinking":"Critical thinking", "leadership_skills":"Leadership", "time_management":"Time management", "field_of_study":"Field of study", "degree_classification":"Degree classification", "internship_completed":"Completed internship / SIWES", "experience_duration":"Experience duration at graduation", "professional_certification":"Professional certification", "practical_projects":"Practical projects", "extracurricular_activities":"Extracurricular activities", "internship_sector":"Internship sector"
}


def load_dataset():
    with DATA_FILE.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('Dataset is empty')
    missing = set(FEATURES+[TARGET]) - set(rows[0])
    if missing:
        raise ValueError('Missing CSV columns: '+', '.join(sorted(missing)))
    for row in rows:
        for col in SKILLS:
            row[col] = int(row[col])
            if not 1 <= row[col] <= 5: raise ValueError(f'Invalid rating in {col}')
        row[TARGET] = int(row[TARGET])
        if row[TARGET] not in (0,1): raise ValueError('Invalid target')
        for col in CATEGORIES:
            if not row[col].strip():
                raise ValueError(f'Missing categorical value {col}; use None if no experience')
    return rows


def category_options(rows=None):
    if rows is None: rows = load_dataset()
    return {col: sorted({str(r[col]) for r in rows}) for col in CATEGORIES}


def _make_prep():
    ni = list(range(len(SKILLS)))
    ci = list(range(len(SKILLS),len(FEATURES)))
    return ColumnTransformer([
      ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')),('scaler',StandardScaler())]),ni),
      ('categorical',OneHotEncoder(handle_unknown='ignore'),ci)
    ])


def train_and_save():
    rows=load_dataset()
    x=np.array([[r[f] for f in FEATURES] for r in rows],dtype=object)
    y=np.array([r[TARGET] for r in rows],dtype=int)
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
    classifiers={
       'Logistic Regression':LogisticRegression(max_iter=2000,random_state=42),
       'Decision Tree':DecisionTreeClassifier(max_depth=4,min_samples_leaf=10,random_state=42),
       'Random Forest':RandomForestClassifier(n_estimators=250,max_depth=6,min_samples_leaf=4,random_state=42)
    }
    metrics=[];fitted={}
    for name,classifier in classifiers.items():
        pipe=Pipeline([('preprocess',_make_prep()),('model',classifier)])
        cv=cross_validate(pipe,x_train,y_train,cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),scoring=['accuracy','f1'],n_jobs=1)
        pipe.fit(x_train,y_train)
        pred=pipe.predict(x_test)
        metrics.append({'model':name,'cv_accuracy':round(float(cv['test_accuracy'].mean()),3),'cv_f1':round(float(cv['test_f1'].mean()),3),'test_accuracy':round(float(accuracy_score(y_test,pred)),3),'test_precision':round(float(precision_score(y_test,pred,zero_division=0)),3),'test_recall':round(float(recall_score(y_test,pred,zero_division=0)),3),'test_f1':round(float(f1_score(y_test,pred,zero_division=0)),3),'confusion_matrix':confusion_matrix(y_test,pred).tolist()})
        fitted[name]=pipe
    best=max(metrics,key=lambda m:m['cv_f1'])['model']
    MODEL_FILE.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(fitted[best],MODEL_FILE)
    report={'selected_model':best,'selection_criterion':'Highest 5-fold CV F1 on training set','rows':len(rows),'training_rows':len(y_train),'test_rows':len(y_test),'positive_records':int(y.sum()),'negative_records':int(len(y)-y.sum()),'features':FEATURES,'category_options':category_options(rows),'results':metrics,'limitations':'Exploratory research model; low cross-validation scores, single-institution sample, self-reported inputs. Not an employment guarantee. The data source has been described by the user as a 2025 UNN student survey reused with permission; independent provenance and sampling details were not verified.'}
    META_FILE.write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def load_model():
    if not MODEL_FILE.exists() or not META_FILE.exists():
        raise FileNotFoundError('Trained model missing. Run: python train_model.py')
    return joblib.load(MODEL_FILE),json.loads(META_FILE.read_text(encoding='utf-8'))


def predict_profile(model,profile):
    missing=[f for f in FEATURES if f not in profile]
    if missing: raise ValueError('Missing input(s): '+', '.join(missing))
    for f in SKILLS:
        if not 1<=int(profile[f])<=5: raise ValueError('Skill rating out of range: '+f)
    values=np.array([[profile[f] for f in FEATURES]],dtype=object)
    label=int(model.predict(values)[0])
    probabilities=model.predict_proba(values)[0]
    positive_index=list(model.classes_).index(1)
    return label,float(probabilities[positive_index])
