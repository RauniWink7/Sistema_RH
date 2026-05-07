from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title='API People Analytics RH')

# Carregar modelo e encoders ao iniciar a API
modelo   = joblib.load('models/modelo_turnover.pkl')
features = joblib.load('models/features.pkl')
le_gen   = joblib.load('models/le_genero.pkl')
le_set   = joblib.load('models/le_setor.pkl')

class Funcionario(BaseModel):
    idade:               int
    genero:              str    # 'M' ou 'F'
    setor:               str    # nome do setor
    salario:             float
    tempo_empresa:       int    # em dias
    n_atestados:         int
    total_dias_atestado: int

@app.get('/')
def root():
    return {'status': 'API funcionando!'}

@app.post('/prever')
def prever_turnover(dados: Funcionario):
    genero_enc = le_gen.transform([dados.genero])[0]
    setor_enc  = le_set.transform([dados.setor])[0]

    # Calcular features derivadas (igual ao treino)
    media_dias_atestado = (
        dados.total_dias_atestado / dados.n_atestados
        if dados.n_atestados > 0 else 0
    )
    taxa_atestado = dados.n_atestados / (dados.tempo_empresa / 30 + 1)
    jovem         = int(dados.idade < 26)
    salario_baixo = int(dados.salario < 2500)
    tempo_curto   = int(dados.tempo_empresa < 365)

    X = pd.DataFrame([[
        dados.idade,
        genero_enc,
        setor_enc,
        dados.salario,
        dados.tempo_empresa,
        dados.n_atestados,
        dados.total_dias_atestado,
        media_dias_atestado,
        taxa_atestado,
        jovem,
        salario_baixo,
        tempo_curto
    ]], columns=features)

    prob  = modelo.predict_proba(X)[0][1]
    risco = 'Alto' if prob > 0.45 else 'Médio' if prob > 0.25 else 'Baixo'

    return {
        'probabilidade_saida': round(float(prob), 4),
        'risco':               risco,
        'recomendacao':        f'Funcionário com risco {risco} de desligamento'
    }