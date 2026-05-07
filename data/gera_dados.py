import pandas as pd
import numpy as np
from faker import Faker
from faker.providers import person, date_time
import random
from datetime import datetime, timedelta

fake = Faker('pt_BR')
np.random.seed(42)
random.seed(42)
NUM_FUNCIONARIOS = 2000


SETORES = {
    'Operações':      {'coordenador': 'Carlos Silva',    'risco': 0.7},
    'Administrativo': {'coordenador': 'Ana Souza',      'risco': 0.3},
    'TI':             {'coordenador': 'Pedro Alves',    'risco': 0.4},
    'RH':             {'coordenador': 'Juliana Costa',  'risco': 0.2},
    'Financeiro':     {'coordenador': 'Roberto Lima',   'risco': 0.35},
    'Logística':      {'coordenador': 'Fernanda Nunes', 'risco': 0.65},
    'Vendas':         {'coordenador': 'Marcos Dias',    'risco': 0.55},
    'Manutenção':     {'coordenador': 'Ricardo Borges', 'risco': 0.75},
    'Operações':  {'coordenador': 'Carlos Silva',    'risco': 0.85},
    'Logística':  {'coordenador': 'Fernanda Nunes',  'risco': 0.80},
    'Manutenção': {'coordenador': 'Ricardo Borges',  'risco': 0.90},
    'Vendas':     {'coordenador': 'Marcos Dias',     'risco': 0.75},
}


funcionarios = []
for i in range(NUM_FUNCIONARIOS):
    setor = random.choice(list(SETORES.keys()))
    genero = random.choice(['M', 'F'])
    idade = int(np.random.normal(35, 10))
    idade = max(18, min(65, idade))  # limitar entre 18 e 65
    admissao = fake.date_between(start_date='-8y', end_date='-1m')
    salario = round(random.uniform(1500, 8000), 2)
    risco_setor = SETORES[setor]['risco']
    prob_demissao = (
    risco_setor * 0.5 +
    (idade < 25) * 0.25 +
    (salario < 2500) * 0.2 +
    (random.random() * 0.1)
)
    prob_demissao = min(prob_demissao, 0.95)
    funcionarios.append({
        'id': i + 1,
        'nome': fake.name_male() if genero == 'M' else fake.name_female(),
        'genero': genero,
        'idade': idade,
        'setor': setor,
        'coordenador': SETORES[setor]['coordenador'],
        'salario': salario,
        'data_admissao': admissao,
        'ativo': random.random() > prob_demissao,
    })

df_func = pd.DataFrame(funcionarios)
df_func.to_csv('data/funcionarios.csv', index=False)
print(f'{len(df_func)} funcionários gerados!')


atestados = []
for _, func in df_func.iterrows():
    risco = SETORES[func['setor']]['risco']
    num_atestados = np.random.poisson(risco * 5)
    for _ in range(num_atestados):
        data_at = fake.date_between(
            start_date=func['data_admissao'], end_date='today')
        dias = random.choices([1,2,3,5,7,15],[0.4,0.2,0.2,0.1,0.07,0.03])[0]
        atestados.append({
            'funcionario_id': func['id'],
            'setor': func['setor'],
            'data': data_at,
            'dias_afastamento': dias,
            'cid': random.choice(['J00','M54','F41','Z76','K29']),
        })

df_at = pd.DataFrame(atestados)
df_at.to_csv('data/atestados.csv', index=False)
print(f'{len(df_at)} atestados gerados!')


demissoes = []
inativos = df_func[df_func['ativo'] == False]
for _, func in inativos.iterrows():
    data_dem = fake.date_between(
        start_date=func['data_admissao'], end_date='today')
    demissoes.append({
        'funcionario_id': func['id'],
        'setor': func['setor'],
        'genero': func['genero'],
        'idade': func['idade'],
        'data_demissao': data_dem,
        'tipo': random.choices(
            ['voluntaria','involuntaria','acordo'],
            [0.5, 0.35, 0.15])[0],
    })

df_dem = pd.DataFrame(demissoes)
df_dem.to_csv('data/demissoes.csv', index=False)
print(f'{len(df_dem)} demissões geradas!')
