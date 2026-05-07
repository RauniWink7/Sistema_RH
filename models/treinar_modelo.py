import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils import resample
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ── Carregar dados ──
df_func = pd.read_csv('data/funcionarios.csv')
df_at   = pd.read_csv('data/atestados.csv')

# ── Contar atestados por funcionário ──
at_por_func = df_at.groupby('funcionario_id').agg(
    n_atestados=('dias_afastamento', 'count'),
    total_dias_atestado=('dias_afastamento', 'sum'),
    media_dias_atestado=('dias_afastamento', 'mean')
).reset_index()

# ── Juntar com funcionários ──
df = df_func.merge(at_por_func, left_on='id', right_on='funcionario_id', how='left')
df['n_atestados']         = df['n_atestados'].fillna(0)
df['total_dias_atestado'] = df['total_dias_atestado'].fillna(0)
df['media_dias_atestado'] = df['media_dias_atestado'].fillna(0)

# ── Novas features mais informativas ──
df['data_admissao'] = pd.to_datetime(df['data_admissao'])
df['tempo_empresa'] = (pd.Timestamp.today() - df['data_admissao']).dt.days

# Taxa de atestados por tempo de empresa (quanto mais alta, pior)
df['taxa_atestado'] = df['n_atestados'] / (df['tempo_empresa'] / 30 + 1)

# Faixa de risco por idade
df['jovem'] = (df['idade'] < 26).astype(int)

# Salário baixo (abaixo de 2500)
df['salario_baixo'] = (df['salario'] < 2500).astype(int)

# Pouco tempo de empresa (menos de 1 ano)
df['tempo_curto'] = (df['tempo_empresa'] < 365).astype(int)

# Target
df['target'] = (~df['ativo']).astype(int)

print(f"Total de registros: {len(df)}")
print(f"Ativos:   {df['target'].value_counts()[0]}")
print(f"Demitidos:{df['target'].value_counts()[1]}")

# ── Codificar variáveis categóricas ──
le_genero = LabelEncoder()
le_setor  = LabelEncoder()

df['genero_enc'] = le_genero.fit_transform(df['genero'])
df['setor_enc']  = le_setor.fit_transform(df['setor'])

joblib.dump(le_genero, 'models/le_genero.pkl')
joblib.dump(le_setor,  'models/le_setor.pkl')

# ── Features melhoradas ──
FEATURES = [
    'idade', 'genero_enc', 'setor_enc', 'salario',
    'tempo_empresa', 'n_atestados', 'total_dias_atestado',
    'media_dias_atestado', 'taxa_atestado',
    'jovem', 'salario_baixo', 'tempo_curto'
]

X = df[FEATURES]
y = df['target']

# ── Balancear os dados com oversampling ──
# Junta X e y para fazer o resample
df_treino = X.copy()
df_treino['target'] = y

majoritaria  = df_treino[df_treino['target'] == 0]
minoritaria  = df_treino[df_treino['target'] == 1]

# Aumenta a classe minoritária para igualar a majoritária
minoritaria_upsampled = resample(
    minoritaria,
    replace=True,
    n_samples=len(majoritaria),
    random_state=42
)

df_balanceado = pd.concat([majoritaria, minoritaria_upsampled])
df_balanceado = df_balanceado.sample(frac=1, random_state=42)  # embaralha

X_bal = df_balanceado[FEATURES]
y_bal = df_balanceado['target']

print(f"\nApós balanceamento:")
print(f"Ativos:   {y_bal.value_counts()[0]}")
print(f"Demitidos:{y_bal.value_counts()[1]}")

# ── Dividir em treino e teste ──
X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=0.2, random_state=42, stratify=y_bal
)

# ── Treinar com Gradient Boosting (mais poderoso que Random Forest) ──
modelo = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42
)
modelo.fit(X_train, y_train)

# ── Avaliação ──
y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]

print('\n=== RELATÓRIO DE CLASSIFICAÇÃO ===')
print(classification_report(y_test, y_pred, target_names=['Ativo', 'Demitido']))
print(f'ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}')

# Cross-validation para confirmar
cv_scores = cross_val_score(modelo, X_bal, y_bal, cv=5, scoring='roc_auc')
print(f'ROC-AUC Cross-Validation: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')

# ── Matriz de Confusão ──
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ativo', 'Demitido'],
            yticklabels=['Ativo', 'Demitido'])
plt.title('Matriz de Confusão')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png')
plt.close()

# ── Salvar modelo ──
joblib.dump(modelo,   'models/modelo_turnover.pkl')
joblib.dump(FEATURES, 'models/features.pkl')
print('\nModelo salvo com sucesso!')

# ── Importância das features ──
plt.figure(figsize=(8, 6))
importancias = pd.Series(modelo.feature_importances_, index=FEATURES)
importancias.sort_values().plot(kind='barh', color='steelblue')
plt.title('Importância das Features')
plt.tight_layout()
plt.savefig('models/feature_importance.png')
plt.close()
print('Gráficos salvos!')