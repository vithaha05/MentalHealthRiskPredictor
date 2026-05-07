"""
generate_dataset.py
Creates a realistic synthetic mindtrack_dataset.csv that matches all columns
expected by preprocess.py and the MindTrack Pro app.
Run: python3 generate_dataset.py
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 5000

def yn(p=0.5):
    return np.where(np.random.rand(N) < p, True, False)

def pick(opts, weights=None):
    return np.random.choice(opts, size=N, p=weights)

# ── Personal ──────────────────────────────────────────────────────────
age           = np.random.randint(18, 65, N)
gender        = pick(['Male','Female','Other'], [0.50, 0.45, 0.05])
occupation    = pick(['IT','Medical','Education','Engineering',
                      'Arts','Business','Unemployed','Student'],
                     [0.20, 0.12, 0.12, 0.15, 0.08, 0.15, 0.08, 0.10])
monthly_income = np.random.normal(60000, 25000, N).clip(0, 300000).astype(int)
education_level = pick(['High School','Diploma','Graduate','Postgraduate','PhD'],
                        [0.15, 0.15, 0.35, 0.25, 0.10])
bmi           = np.random.normal(25, 5, N).clip(15, 50).round(1)

# ── Work ──────────────────────────────────────────────────────────────
working_hours     = np.random.normal(42, 10, N).clip(10, 80).round(0).astype(int)
remote_work       = yn(0.35)
job_satisfaction  = np.random.randint(1, 11, N)
workplace_support = pick(['Weak','Moderate','Strong'], [0.25, 0.45, 0.30])
work_interference = pick(['Never','Rarely','Sometimes','Often','Always'],
                          [0.10, 0.20, 0.35, 0.25, 0.10])

# ── Lifestyle ─────────────────────────────────────────────────────────
stress_level        = np.random.randint(1, 11, N)
financial_stress    = np.random.randint(1, 11, N)
sleep_duration      = np.random.normal(7.0, 1.5, N).clip(3, 12).round(1)
sleep_quality       = np.random.randint(1, 11, N)
screen_time         = np.random.normal(6, 2.5, N).clip(0, 15).round(1)
tech_exposure       = np.random.randint(1, 11, N)
physical_activity   = np.random.normal(4, 2.5, N).clip(0, 20).round(1)
exercise_frequency  = np.random.randint(0, 8, N)
meditation_frequency = np.random.randint(0, 8, N)
diet_quality        = pick(['Poor','Average','Good','Excellent'],
                             [0.15, 0.35, 0.35, 0.15])
sleep_medication    = yn(0.15)
screen_addiction    = yn(0.20)

# ── Mental Health History ─────────────────────────────────────────────
family_history        = yn(0.30)
mental_health_history = yn(0.25)
treatment             = yn(0.20)
anxiety_attacks       = yn(0.28)
depression_episodes   = yn(0.22)
suicidal_thoughts     = yn(0.08)
sought_help           = yn(0.18)
can_share_problems    = yn(0.55)
perceived_stigma      = yn(0.30)

# ── Social / Life ─────────────────────────────────────────────────────
support_network       = pick(['Low','Moderate','High'], [0.25, 0.45, 0.30])
quality_of_friends    = np.random.randint(1, 11, N)
social_interaction_score = np.random.randint(0, 101, N)
life_satisfaction     = np.random.randint(1, 11, N)
self_esteem           = np.random.randint(1, 11, N)
pet_ownership         = yn(0.35)
marital_conflict      = yn(0.20)
caretaking_duty       = yn(0.18)
relationship_status   = pick(['Single','Married','Divorced','In Relationship'],
                               [0.30, 0.40, 0.10, 0.20])
housing_status        = pick(['Owned','Rented','With Family'], [0.30, 0.40, 0.30])
parenting_status      = pick(['None','Single Parent','Co-Parent'], [0.50, 0.15, 0.35])

# ── Other Health ──────────────────────────────────────────────────────
substance_use        = pick(['None','Alcohol','Cannabis','Combined'],
                              [0.55, 0.25, 0.12, 0.08])
drug_dependence      = yn(0.08)
insurance            = yn(0.65)
regular_checkup      = yn(0.55)
mental_health_awareness = yn(0.60)
major_life_event     = yn(0.25)
trauma_history       = yn(0.18)

# ── Derive target (risk score → 3 classes) ───────────────────────────
sn_num = np.where(support_network == 'High', 2,
           np.where(support_network == 'Moderate', 1, 0))

risk_score = (
    0.25 * stress_level
    + 0.15 * financial_stress
    - 0.10 * sleep_quality
    - 0.08 * job_satisfaction
    - 0.08 * life_satisfaction
    + 0.50 * anxiety_attacks.astype(int)
    + 0.50 * depression_episodes.astype(int)
    + 0.40 * family_history.astype(int)
    + 0.40 * mental_health_history.astype(int)
    + 0.60 * suicidal_thoughts.astype(int)
    + 0.30 * marital_conflict.astype(int)
    - 0.10 * sn_num
    + np.random.normal(0, 1.5, N)
)

# 40th / 70th percentile → slight imbalance (more 'low', less 'high')
p40 = np.percentile(risk_score, 40)
p70 = np.percentile(risk_score, 70)
mental_health_risk = np.where(risk_score < p40, 'low',
                      np.where(risk_score < p70, 'moderate', 'high'))

# ── Save ──────────────────────────────────────────────────────────────
df = pd.DataFrame({
    'age': age, 'gender': gender, 'occupation': occupation,
    'monthly_income': monthly_income, 'education_level': education_level,
    'bmi': bmi, 'working_hours': working_hours, 'remote_work': remote_work,
    'job_satisfaction': job_satisfaction, 'workplace_support': workplace_support,
    'work_interference': work_interference, 'stress_level': stress_level,
    'financial_stress': financial_stress, 'sleep_duration': sleep_duration,
    'sleep_quality': sleep_quality, 'screen_time': screen_time,
    'tech_exposure': tech_exposure, 'physical_activity': physical_activity,
    'exercise_frequency': exercise_frequency,
    'meditation_frequency': meditation_frequency,
    'diet_quality': diet_quality, 'sleep_medication': sleep_medication,
    'screen_addiction': screen_addiction, 'family_history': family_history,
    'mental_health_history': mental_health_history, 'treatment': treatment,
    'anxiety_attacks': anxiety_attacks, 'depression_episodes': depression_episodes,
    'suicidal_thoughts': suicidal_thoughts, 'sought_help': sought_help,
    'can_share_problems': can_share_problems, 'perceived_stigma': perceived_stigma,
    'support_network': support_network, 'quality_of_friends': quality_of_friends,
    'social_interaction_score': social_interaction_score,
    'life_satisfaction': life_satisfaction, 'self_esteem': self_esteem,
    'pet_ownership': pet_ownership, 'marital_conflict': marital_conflict,
    'caretaking_duty': caretaking_duty, 'relationship_status': relationship_status,
    'housing_status': housing_status, 'parenting_status': parenting_status,
    'substance_use': substance_use, 'drug_dependence': drug_dependence,
    'insurance': insurance, 'regular_checkup': regular_checkup,
    'mental_health_awareness': mental_health_awareness,
    'major_life_event': major_life_event, 'trauma_history': trauma_history,
    'mental_health_risk': mental_health_risk,
})

os.makedirs('data', exist_ok=True)
df.to_csv('data/mindtrack_dataset.csv', index=False)
print(f"✅ Dataset saved: {df.shape[0]} rows × {df.shape[1]} columns")
print(df['mental_health_risk'].value_counts())
