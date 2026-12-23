from dotenv import load_dotenv
import pandas as pd
import numpy as np
from tqdm import tqdm

import os
def _get_supabase_client():
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")

def get_survey_questions(survey_id: str):
    """Return the survey's questions in order; `.data` is a list of dicts with id, type and options."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_survey_answers(survey_id: str) -> pd.DataFrame:
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


# ██   ██  █████  ███    ██ ██████  ██      ███████ ██████  ███████ 
# ██   ██ ██   ██ ████   ██ ██   ██ ██      ██      ██   ██ ██      
# ███████ ███████ ██ ██  ██ ██   ██ ██      █████   ██████  ███████ 
# ██   ██ ██   ██ ██  ██ ██ ██   ██ ██      ██      ██   ██      ██ 
# ██   ██ ██   ██ ██   ████ ██████  ███████ ███████ ██   ██ ███████


def handle_household_survey_de(df: pd.DataFrame, clean: bool = True) -> pd.DataFrame:
    
    def _infer_household_income(row: pd.Series) -> int:
        
        income_midpoint_map = {
            'Unter 1.000 €': 550,  # Midpoint of 0-1000
            '1.000-1.999 €': 1500,  # Midpoint of 1000-1999
            '2.000-2.999 €': 2500,  # Midpoint of 2000-2999
            '3.000-3.999 €': 3500,  # Midpoint of 3000-3999
            '4.000-4.999 €': 4500,  # Midpoint of 4000-4999
            '5.000-6.999 €': 6000,  # Midpoint of 5000-6999
            '7.000-9.999 €': 8500,  # Midpoint of 7000-9999
            '10.000 € oder mehr': 12000,  # Estimated midpoint for 10000+
            'Möchte ich nicht angeben': None,  # No response
            np.nan: None  # Handle NaN values
        }
        
        income_answer = row['4fb61db3-ddf8-455d-bd91-5284a60f415a']
        
        return income_midpoint_map.get(income_answer, None)

    def _infer_education_years(row: pd.Series) -> int:
        education_years_map = {
            'Grundschule': 4,  # Primary school (4 years)
            'weiterführende Schule': 13,  # Secondary school (13 years)
            'Abitur': 13,  # High school graduation (13 years total)
            'Berufs- oder Fachschule / Ausbildung': 16,  # Vocational training (13 + 3 years)
            'Hochschulabschluss (Bachelor oder gleichwertig)': 16,  # Bachelor's degree (13 + 3 years)
            'Weiterführender Hochschulabschluss (Master, Promotion)': 18,  # Master's/PhD (13 + 5 years)
            'Möchte ich nicht angeben': None,  # No response
            np.nan: None  # Handle NaN values
        }
        
        education_answer = row['45b5962e-5072-4c8d-8f5f-12b68c384f25']
        
        return education_years_map.get(education_answer, None)
    
    def _infer_academic_degree(row: pd.Series) -> int:
        academic_options = ["Hochschulabschluss (Bachelor oder gleichwertig)", "Weiterführender Hochschulabschluss (Master, Promotion)"]
        academic_answer = row['45b5962e-5072-4c8d-8f5f-12b68c384f25']
        return 1 if academic_answer in academic_options else 0

    def _infer_household_size(row: pd.Series) -> int:
        
        household_size_map = {
            '1 Person': 1,
            '2 Personen': 2,
            '3 Personen': 3,
            '4 Personen': 4,
            '5 oder mehr Personen': 5,
            '6 oder mehr Personen': 6,
            'Möchte ich nicht angeben': None,
            np.nan: None
        }
        
        household_size_answer = row['bf4987bb-670f-47f5-b78a-665b0de40593']
        
        return household_size_map.get(household_size_answer, None)
    
    def _infer_household_makeup(row: pd.Series) -> (int, int):
        
        if row['bf4987bb-670f-47f5-b78a-665b0de40593'] is np.nan:
            return np.nan, np.nan
                
        household_size = _infer_household_size(row)
        
        if household_size == 1 or row['a5eb91c3-03d3-4336-ad1b-e22ea0d3f0ce'] != "Ja, mindestens ein Kind":
            return 0, household_size
        
        children_age_options = ["0-3 Jahre", "4-6 Jahre", "7-12 Jahre"]
        
        children_ages_answer = row['51e09e73-1323-4f3d-a5e0-407d34c064ab']
        relationship_answer = row['34c6c422-388a-4073-82dc-38f190c30665']
        
        if children_ages_answer is np.nan or relationship_answer is np.nan:
            return np.nan, np.nan
        
        household_size = _infer_household_size(row)
        
        min_children = sum(1 for child in children_ages_answer if child in children_age_options)
        min_adults = 2 if relationship_answer == "In Beziehung & zusammenlebend" else 1
        diff_sum_size = household_size - min_adults - min_children
        
        add_children = 0
        add_adults = 0
        
        if diff_sum_size == 0:
            add_children = add_adults = 0
        elif diff_sum_size < 0:
            add_adults = diff_sum_size
        # assume married couple with children
        elif relationship_answer == "In Beziehung & zusammenlebend":
            add_adults = 1
            add_children = diff_sum_size - 1
        # Assume single person living with parents
        elif relationship_answer == "Ich lebe bei Eltern oder Verwandten und zahle keine Miete":
            add_adults = diff_sum_size
        # Assume single parent with children
        elif household_size <= 3 and min_children > 0:
            add_children = diff_sum_size - 1
            add_adults = 1
        else:
            add_adults = diff_sum_size
        
        children = min_children + add_children
        adults = min_adults + add_adults
        
        return children, adults
    
    def _infer_net_equiv_income(row: pd.Series) -> float:
        children, adults = _infer_household_makeup(row)
        net_hh_income = _infer_household_income(row)
        
        if net_hh_income is None or adults is None or children is None:
            return None
        
        return net_hh_income / (1 + (adults - 1) * 0.5 + children * 0.3)
    
    def _infer_married(row: pd.Series) -> int:
        relationship_answer = row['34c6c422-388a-4073-82dc-38f190c30665']
        return 1 if relationship_answer == "Verheiratet" else 0
    
    # Create a copy to avoid SettingWithCopyWarning
    df = df.copy()
    
    for index, row in df.iterrows():

        try:
            df.loc[index, 'hh_net_income'] = _infer_household_income(row)
        except:
            df.loc[index, 'hh_net_income'] = None
        
        try:
            df.loc[index, 'education_years'] = _infer_education_years(row)
        except:
            df.loc[index, 'education_years'] = None
        
        try:
            df.loc[index, 'academic_degree'] = _infer_academic_degree(row)
        except:
            df.loc[index, 'academic_degree'] = None
        
        try:
            df.loc[index, 'hh_size'] = _infer_household_size(row)
        except:
            df.loc[index, 'hh_size'] = None
        
        try:
            df.loc[index, 'net_equiv_income'] = _infer_net_equiv_income(row)
        except:
            df.loc[index, 'net_equiv_income'] = None
        
        try:
            df.loc[index, 'is_married'] = _infer_married(row)
        except:
            df.loc[index, 'is_married'] = None
        
        try:
            children, adults = _infer_household_makeup(row)
            df.loc[index, 'hh_children_amount'] = children
            df.loc[index, 'hh_adults_amount'] = adults
        except:
            df.loc[index, 'hh_children_amount'] = None
            df.loc[index, 'hh_adults_amount'] = None
    
    if clean:
        old_len = len(df)
        
        # drop rows with household_size > 1 and net_equiv_income < 550
        df = df[~((df['hh_size'] > 1) & (df['hh_net_income'] < 550))]
        
        # drop rows with children_amount or adults_amount is nan
        df = df[~df['hh_children_amount'].isna()]
        df = df[~df['hh_adults_amount'].isna()]
        
        print(f"Dropped {old_len - len(df)} rows")
    
    return df


def handle_big5_survey(df: pd.DataFrame, survey_id: str = "e7fac030-eb0c-4e58-a08d-7a030b05c243", clean: bool = True) -> pd.DataFrame:
    """Process Big Five personality survey responses."""

    # IPIP NEO-PI-R question metadata in inventory order (120 items)
    # Each entry: (domain, facet, keyed)
    B5_QUESTIONS = [
        # Questions 1-30
        ('N', 1, 'plus'),  ('E', 1, 'plus'),  ('O', 1, 'plus'),  ('A', 1, 'plus'),  ('C', 1, 'plus'),
        ('N', 2, 'plus'),  ('E', 2, 'plus'),  ('O', 2, 'plus'),  ('A', 2, 'minus'), ('C', 2, 'plus'),
        ('N', 3, 'plus'),  ('E', 3, 'plus'),  ('O', 3, 'plus'),  ('A', 3, 'plus'),  ('C', 3, 'plus'),
        ('N', 4, 'plus'),  ('E', 4, 'plus'),  ('O', 4, 'plus'),  ('A', 4, 'minus'), ('C', 4, 'plus'),
        ('N', 5, 'plus'),  ('E', 5, 'plus'),  ('O', 5, 'plus'),  ('A', 5, 'minus'), ('C', 5, 'plus'),
        ('N', 6, 'plus'),  ('E', 6, 'plus'),  ('O', 6, 'plus'),  ('A', 6, 'plus'),  ('C', 6, 'minus'),
        # Questions 31-60
        ('N', 1, 'plus'),  ('E', 1, 'plus'),  ('O', 1, 'plus'),  ('A', 1, 'plus'),  ('C', 1, 'plus'),
        ('N', 2, 'plus'),  ('E', 2, 'plus'),  ('O', 2, 'plus'),  ('A', 2, 'minus'), ('C', 2, 'minus'),
        ('N', 3, 'plus'),  ('E', 3, 'plus'),  ('O', 3, 'plus'),  ('A', 3, 'plus'),  ('C', 3, 'plus'),
        ('N', 4, 'plus'),  ('E', 4, 'plus'),  ('O', 4, 'minus'), ('A', 4, 'minus'), ('C', 4, 'plus'),
        ('N', 5, 'minus'), ('E', 5, 'plus'),  ('O', 5, 'minus'), ('A', 5, 'minus'), ('C', 5, 'plus'),
        ('N', 6, 'plus'),  ('E', 6, 'plus'),  ('O', 6, 'plus'),  ('A', 6, 'plus'),  ('C', 6, 'minus'),
        # Questions 61-90
        ('N', 1, 'plus'),  ('E', 1, 'minus'), ('O', 1, 'plus'),  ('A', 1, 'plus'),  ('C', 1, 'plus'),
        ('N', 2, 'plus'),  ('E', 2, 'minus'), ('O', 2, 'minus'), ('A', 2, 'minus'), ('C', 2, 'minus'),
        ('N', 3, 'plus'),  ('E', 3, 'plus'),  ('O', 3, 'minus'), ('A', 3, 'minus'), ('C', 3, 'minus'),
        ('N', 4, 'plus'),  ('E', 4, 'plus'),  ('O', 4, 'minus'), ('A', 4, 'minus'), ('C', 4, 'minus'),
        ('N', 5, 'minus'), ('E', 5, 'plus'),  ('O', 5, 'minus'), ('A', 5, 'minus'), ('C', 5, 'minus'),
        ('N', 6, 'plus'),  ('E', 6, 'plus'),  ('O', 6, 'minus'), ('A', 6, 'minus'), ('C', 6, 'minus'),
        # Questions 91-120
        ('N', 1, 'plus'),  ('E', 1, 'minus'), ('O', 1, 'plus'),  ('A', 1, 'minus'), ('C', 1, 'plus'),
        ('N', 2, 'minus'), ('E', 2, 'minus'), ('O', 2, 'minus'), ('A', 2, 'minus'), ('C', 2, 'minus'),
        ('N', 3, 'minus'), ('E', 3, 'minus'), ('O', 3, 'minus'), ('A', 3, 'minus'), ('C', 3, 'minus'),
        ('N', 4, 'minus'), ('E', 4, 'minus'), ('O', 4, 'minus'), ('A', 4, 'minus'), ('C', 4, 'minus'),
        ('N', 5, 'minus'), ('E', 5, 'plus'),  ('O', 5, 'minus'), ('A', 5, 'minus'), ('C', 5, 'minus'),
        ('N', 6, 'minus'), ('E', 6, 'plus'),  ('O', 6, 'minus'), ('A', 6, 'minus'), ('C', 6, 'minus'),
    ]

    # German answer text -> numeric score (from bigfive-web de/choices.ts)
    SCORE_PLUS = {
        "Sehr unzutreffend": 1, "Unzutreffend": 2,
        "Weder zutreffend noch unzutreffend": 3,
        "Zutreffend": 4, "Sehr zutreffend": 5,
    }
    SCORE_MINUS = {
        "Sehr unzutreffend": 5, "Unzutreffend": 4,
        "Weder zutreffend noch unzutreffend": 3,
        "Zutreffend": 2, "Sehr zutreffend": 1,
    }

    # Fetch ordered question groups with options to identify attention check
    questions = get_survey_questions(survey_id)

    b5_question_ids = []
    attention_check_id = None
    attention_check_answer_idx = None

    for q in questions.data:
        if q["type"] != "single_choice_list":
            continue
        opts = q["options"]
        sub_prompts = [sq["prompt"] for sq in opts.get("questions", [])]
        # Detect attention check group (contains "Bitte wähle" instruction)
        attn_indices = [i for i, p in enumerate(sub_prompts) if "Bitte wähle" in p]
        if attn_indices:
            attention_check_id = q["id"]
            attention_check_answer_idx = attn_indices[0]
        else:
            b5_question_ids.append(q["id"])

    df = df.copy()

    # Expand grouped responses into individual scored columns
    scores = []
    attn_answers = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Scoring Big Five responses"):
        all_answers = []
        for qid in b5_question_ids:
            response = row.get(qid)
            if isinstance(response, list):
                all_answers.extend(response)
            elif isinstance(response, dict):
                all_answers.extend([response[str(j)] for j in range(len(response))])

        # Extract attention check answer
        if attention_check_id is not None:
            attn_response = row.get(attention_check_id)
            if isinstance(attn_response, list) and len(attn_response) > attention_check_answer_idx:
                attn_answers.append(attn_response[attention_check_answer_idx])
            elif isinstance(attn_response, dict):
                attn_answers.append(attn_response.get(str(attention_check_answer_idx)))
            else:
                attn_answers.append(None)
        else:
            attn_answers.append(None)

        if len(all_answers) != 120:
            scores.append([None] * 120)
            continue

        row_scores = []
        for j, answer in enumerate(all_answers):
            domain, facet, keyed = B5_QUESTIONS[j]
            score_map = SCORE_PLUS if keyed == 'plus' else SCORE_MINUS
            row_scores.append(score_map.get(answer))
        scores.append(row_scores)

    b5_cols = [f'b5_q{i+1}' for i in range(120)]
    scores_df = pd.DataFrame(scores, index=df.index, columns=b5_cols)
    df = df.join(scores_df)
    df['b5_attention_check'] = attn_answers

    # Convert to numeric
    for col in b5_cols:
        df[col] = pd.to_numeric(df[col])

    # Domain scores (sum and average over 24 questions each)
    for domain in ['N', 'E', 'O', 'A', 'C']:
        domain_cols = [f'b5_q{j+1}' for j in range(120) if B5_QUESTIONS[j][0] == domain]
        df[f'b5_{domain}'] = df[domain_cols].sum(axis=1)
        df[f'b5_{domain}_avg'] = df[domain_cols].mean(axis=1)

    # Facet scores (sum over 4 questions each)
    for domain in ['N', 'E', 'O', 'A', 'C']:
        for facet in range(1, 7):
            facet_cols = [f'b5_q{j+1}' for j in range(120)
                          if B5_QUESTIONS[j][0] == domain and B5_QUESTIONS[j][1] == facet]
            df[f'b5_{domain}_f{facet}'] = df[facet_cols].sum(axis=1)

    if clean:
        old_len = len(df)
        df = df.dropna(subset=b5_cols)
        dropped_incomplete = old_len - len(df)

        # Drop rows that failed the attention check ("Bitte wähle Unzutreffend")
        attn_fail_mask = df['b5_attention_check'] != 'Unzutreffend'
        df = df[~attn_fail_mask]
        dropped_attn = attn_fail_mask.sum()

        same_value_mask = df[b5_cols].nunique(axis=1) == 1
        df = df[~same_value_mask]
        dropped_careless = same_value_mask.sum()

        print(f"Dropped {dropped_incomplete} rows with incomplete Big Five responses")
        print(f"Dropped {dropped_attn} rows that failed attention check")
        print(f"Dropped {dropped_careless} rows where all Big Five answers are identical")

    return df


    
    