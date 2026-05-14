import datetime
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.python import BranchPythonOperator

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime.datetime(2025, 1, 1),
    'retries': 1,
}


def trenuj_model(**kwargs):
    data_path = '/opt/airflow/data/new_data.csv'
    models_dir = '/opt/airflow/models'

    df = pd.read_csv(data_path)
    X = df.drop('target', axis=1)
    y = df['target']

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = os.path.join(models_dir, f'rf_model_{timestamp}.pkl')
    joblib.dump(model, model_path)

    kwargs['ti'].xcom_push(key='new_model_path', value=model_path)
    return model_path


def waliduj_i_porownaj(**kwargs):
    ti = kwargs['ti']
    new_model_path = ti.xcom_pull(task_ids='trenuj', key='new_model_path')

    new_model = joblib.load(new_model_path)

    # Wczytuje zbiór walidacyjny
    val_df = pd.read_csv('/opt/airflow/data/validation_data.csv')
    X_val = val_df.drop('target', axis=1)
    y_val = val_df['target']

    # Accuracy
    new_acc = accuracy_score(y_val, new_model.predict(X_val))

    prod_model_path = '/opt/airflow/models/production/production_model.pkl'
    if os.path.exists(prod_model_path):
        prod_model = joblib.load(prod_model_path)
        prod_acc = accuracy_score(y_val, prod_model.predict(X_val))
    else:
        prod_acc = -1.0

    if new_acc > prod_acc:
        os.makedirs('/opt/airflow/models/production', exist_ok=True)
        joblib.dump(new_model, prod_model_path)
        print(f'Nowy model wdrożony do produkcji (accuracy: {new_acc:.3f} > stary: {prod_acc:.3f})')
        return 'wdroz_model'
    else:
        print(f'Nowy model NIE jest lepszy (acc: {new_acc:.3f} <= stary: {prod_acc:.3f}), pozostawiam stary')
        return 'koniec'


def komunikat_wdrozenia():
    print('Model produkcyjny został zaktualizowany!')
    return 'Wdrożenie zakończone sukcesem.'


def koniec():
    print('Brak zmian w modelu produkcyjnym.')


with DAG(
        dag_id='retrain_model_with_validation',
        default_args=default_args,
        description='Retrenowanie z walidacją i warunkowym wdrożeniem',
        schedule_interval='@daily',
        catchup=False,
) as dag:
    trenuj = PythonOperator(
        task_id='trenuj',
        python_callable=trenuj_model,
    )

    waliduj = BranchPythonOperator(
        task_id='waliduj_i_decyduj',
        python_callable=waliduj_i_porownaj,
    )

    wdroz = PythonOperator(
        task_id='wdroz_model',
        python_callable=komunikat_wdrozenia,
    )

    zakoncz = PythonOperator(
        task_id='koniec',
        python_callable=koniec,
    )

    # Ustalenie przepływu
    trenuj >> waliduj >> [wdroz, zakoncz]