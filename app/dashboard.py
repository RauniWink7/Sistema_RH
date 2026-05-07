import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests

st.set_page_config(
    page_title="People Analytics RH",
    page_icon="👥",
    layout="wide"
)

# ── Estilo customizado ──
st.markdown("""
    <style>
        .metric-card {
            background-color: #1F4E79;
            padding: 20px;
            border-radius: 10px;
            color: white;
            text-align: center;
        }
        .risco-alto   { color: #FF4B4B; font-weight: bold; font-size: 1.3em; }
        .risco-medio  { color: #FFA500; font-weight: bold; font-size: 1.3em; }
        .risco-baixo  { color: #00C853; font-weight: bold; font-size: 1.3em; }
    </style>
""", unsafe_allow_html=True)


# ── Carregar dados ──
@st.cache_data
def load_data():
    df_func = pd.read_csv('data/funcionarios.csv', parse_dates=['data_admissao'])
    df_at   = pd.read_csv('data/atestados.csv',    parse_dates=['data'])
    df_dem  = pd.read_csv('data/demissoes.csv',    parse_dates=['data_demissao'])
    return df_func, df_at, df_dem

df_func, df_at, df_dem = load_data()

# ── Cabeçalho ──
st.title("👥 People Analytics — Sistema de RH")
st.markdown("---")

# ── Abas ──
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Visão Geral",
    "🏥 Atestados",
    "🚪 Turnover",
    "🤖 Previsão IA"
])


# ════════════════════════════════════════════
#  ABA 1 — VISÃO GERAL
# ════════════════════════════════════════════
with tab1:
    st.header("📊 Indicadores Gerais")

    total_func   = len(df_func)
    total_ativos = int(df_func['ativo'].sum())
    total_inativos = total_func - total_ativos
    taxa_turnover = round((total_inativos / total_func) * 100, 1)
    total_atestados = len(df_at)
    total_dias_at   = int(df_at['dias_afastamento'].sum())

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("👤 Total Funcionários", total_func)
    col2.metric("✅ Ativos",             total_ativos)
    col3.metric("🚪 Desligamentos",      total_inativos)
    col4.metric("📉 Taxa de Turnover",   f"{taxa_turnover}%")
    col5.metric("🏥 Total Atestados",    total_atestados)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        dist_setor = df_func.groupby('setor').size().reset_index(name='total')
        fig = px.bar(
            dist_setor.sort_values('total', ascending=False),
            x='setor', y='total',
            title='Funcionários por Setor',
            color='total',
            color_continuous_scale='Blues',
            labels={'setor': 'Setor', 'total': 'Funcionários'}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        genero_dist = df_func['genero'].value_counts().reset_index()
        genero_dist.columns = ['genero', 'total']
        genero_dist['genero'] = genero_dist['genero'].map({'M': 'Masculino', 'F': 'Feminino'})
        fig2 = px.pie(
            genero_dist, names='genero', values='total',
            title='Distribuição por Gênero',
            color_discrete_sequence=['#1F4E79', '#00B0F0']
        )
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        df_func['faixa_etaria'] = pd.cut(
            df_func['idade'],
            bins=[17, 25, 35, 45, 55, 65],
            labels=['18-25', '26-35', '36-45', '46-55', '56-65']
        )
        faixa = df_func['faixa_etaria'].value_counts().sort_index().reset_index()
        faixa.columns = ['faixa', 'total']
        fig3 = px.bar(
            faixa, x='faixa', y='total',
            title='Distribuição por Faixa Etária',
            color_discrete_sequence=['#2E75B6'],
            labels={'faixa': 'Faixa Etária', 'total': 'Funcionários'}
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        turnover_setor = df_func.groupby('setor').agg(
            total=('ativo', 'count'),
            inativos=('ativo', lambda x: (~x).sum())
        ).reset_index()
        turnover_setor['taxa'] = round((turnover_setor['inativos'] / turnover_setor['total']) * 100, 1)
        fig4 = px.bar(
            turnover_setor.sort_values('taxa', ascending=False),
            x='setor', y='taxa',
            title='Taxa de Turnover por Setor (%)',
            color='taxa',
            color_continuous_scale='Reds',
            labels={'setor': 'Setor', 'taxa': 'Turnover (%)'}
        )
        st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════
#  ABA 2 — ATESTADOS
# ════════════════════════════════════════════
with tab2:
    st.header("🏥 Análise de Atestados Médicos")

    # KPIs
    media_dias = round(df_at['dias_afastamento'].mean(), 1)
    setor_mais = df_at.groupby('setor').size().idxmax()
    col1, col2, col3 = st.columns(3)
    col1.metric("📋 Total de Atestados",      len(df_at))
    col2.metric("📅 Média de Dias Afastado",  f"{media_dias} dias")
    col3.metric("⚠️ Setor Mais Problemático", setor_mais)

    st.markdown("---")

    # Filtro de setor
    setores_opcoes = ["Todos"] + sorted(df_at['setor'].unique().tolist())
    setor_filtro = st.selectbox("Filtrar por Setor", setores_opcoes, key="filtro_at")
    df_at_filtrado = df_at if setor_filtro == "Todos" else df_at[df_at['setor'] == setor_filtro]

    col_a, col_b = st.columns(2)

    with col_a:
        at_setor = df_at_filtrado.groupby('setor').agg(
            total_atestados=('dias_afastamento', 'count'),
            total_dias=('dias_afastamento', 'sum')
        ).reset_index().sort_values('total_atestados', ascending=False)

        fig = px.bar(
            at_setor, x='setor', y='total_atestados',
            title='Total de Atestados por Setor',
            color='total_dias',
            color_continuous_scale='Blues',
            labels={'setor': 'Setor', 'total_atestados': 'Atestados', 'total_dias': 'Dias Afastados'}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        at_dias = df_at_filtrado.groupby('setor')['dias_afastamento'].sum().reset_index()
        at_dias.columns = ['setor', 'total_dias']
        fig2 = px.bar(
            at_dias.sort_values('total_dias', ascending=False),
            x='setor', y='total_dias',
            title='Total de Dias Afastados por Setor',
            color='total_dias',
            color_continuous_scale='Oranges',
            labels={'setor': 'Setor', 'total_dias': 'Dias Afastados'}
        )
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        # Atestados por mês
        df_at_filtrado = df_at_filtrado.copy()
        df_at_filtrado['mes'] = df_at_filtrado['data'].dt.to_period('M').astype(str)
        at_mes = df_at_filtrado.groupby('mes').size().reset_index(name='total')
        at_mes = at_mes.sort_values('mes').tail(24)  # últimos 24 meses
        fig3 = px.line(
            at_mes, x='mes', y='total',
            title='Atestados por Mês (últimos 24 meses)',
            markers=True,
            labels={'mes': 'Mês', 'total': 'Atestados'},
            color_discrete_sequence=['#1F4E79']
        )
        fig3.update_xaxes(tickangle=45)
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        # Distribuição por dias de afastamento
        fig4 = px.histogram(
            df_at_filtrado, x='dias_afastamento',
            title='Distribuição de Dias de Afastamento',
            nbins=15,
            color_discrete_sequence=['#2E75B6'],
            labels={'dias_afastamento': 'Dias de Afastamento', 'count': 'Frequência'}
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Juntar com dados de funcionários para análise por gênero/idade
    st.markdown("---")
    st.subheader("📊 Perfil de quem mais se ausenta")

    df_at_func = df_at_filtrado.merge(
        df_func[['id', 'genero', 'idade']],
        left_on='funcionario_id', right_on='id', how='left'
    )

    col_e, col_f = st.columns(2)

    with col_e:
        at_genero = df_at_func.groupby('genero').size().reset_index(name='total')
        at_genero['genero'] = at_genero['genero'].map({'M': 'Masculino', 'F': 'Feminino'})
        fig5 = px.pie(
            at_genero, names='genero', values='total',
            title='Atestados por Gênero',
            color_discrete_sequence=['#1F4E79', '#00B0F0']
        )
        st.plotly_chart(fig5, use_container_width=True)

    with col_f:
        df_at_func['faixa'] = pd.cut(
            df_at_func['idade'],
            bins=[17, 25, 35, 45, 55, 65],
            labels=['18-25', '26-35', '36-45', '46-55', '56-65']
        )
        at_faixa = df_at_func.groupby('faixa', observed=True).size().reset_index(name='total')
        fig6 = px.bar(
            at_faixa, x='faixa', y='total',
            title='Atestados por Faixa Etária',
            color_discrete_sequence=['#2E75B6'],
            labels={'faixa': 'Faixa Etária', 'total': 'Atestados'}
        )
        st.plotly_chart(fig6, use_container_width=True)

    # Tabela detalhada
    st.markdown("---")
    st.subheader("📋 Ranking de Setores por Impacto")
    tabela = df_at.groupby('setor').agg(
        total_atestados=('dias_afastamento', 'count'),
        total_dias=('dias_afastamento', 'sum'),
        media_dias=('dias_afastamento', 'mean')
    ).reset_index().sort_values('total_atestados', ascending=False)
    tabela['media_dias'] = tabela['media_dias'].round(1)
    tabela.columns = ['Setor', 'Total Atestados', 'Total Dias Afastados', 'Média Dias por Atestado']
    st.dataframe(tabela, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════
#  ABA 3 — TURNOVER
# ════════════════════════════════════════════
with tab3:
    st.header("🚪 Análise de Turnover e Desligamentos")

    # KPIs
    total_dem     = len(df_dem)
    vol_pct       = round((df_dem['tipo'] == 'voluntaria').sum() / total_dem * 100, 1)
    setor_mais_dem = df_dem['setor'].value_counts().idxmax()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🚪 Total Desligamentos",     total_dem)
    col2.metric("✋ Demissões Voluntárias",    f"{vol_pct}%")
    col3.metric("⚠️ Setor com Mais Saídas",   setor_mais_dem)
    col4.metric("📉 Taxa Geral de Turnover",   f"{round(total_dem / len(df_func) * 100, 1)}%")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        dem_setor = df_dem['setor'].value_counts().reset_index()
        dem_setor.columns = ['setor', 'total']
        fig = px.bar(
            dem_setor, x='setor', y='total',
            title='Desligamentos por Setor',
            color='total',
            color_continuous_scale='Reds',
            labels={'setor': 'Setor', 'total': 'Desligamentos'}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        tipo_dem = df_dem['tipo'].value_counts().reset_index()
        tipo_dem.columns = ['tipo', 'total']
        tipo_dem['tipo'] = tipo_dem['tipo'].map({
            'voluntaria':   'Voluntária',
            'involuntaria': 'Involuntária',
            'acordo':       'Acordo'
        })
        fig2 = px.pie(
            tipo_dem, names='tipo', values='total',
            title='Tipo de Desligamento',
            color_discrete_sequence=['#1F4E79', '#2E75B6', '#00B0F0']
        )
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        dem_genero = df_dem['genero'].value_counts().reset_index()
        dem_genero.columns = ['genero', 'total']
        dem_genero['genero'] = dem_genero['genero'].map({'M': 'Masculino', 'F': 'Feminino'})
        fig3 = px.pie(
            dem_genero, names='genero', values='total',
            title='Desligamentos por Gênero',
            color_discrete_sequence=['#1F4E79', '#00B0F0']
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        df_dem['faixa'] = pd.cut(
            df_dem['idade'],
            bins=[17, 25, 35, 45, 55, 65],
            labels=['18-25', '26-35', '36-45', '46-55', '56-65']
        )
        dem_faixa = df_dem.groupby('faixa', observed=True).size().reset_index(name='total')
        fig4 = px.bar(
            dem_faixa, x='faixa', y='total',
            title='Desligamentos por Faixa Etária',
            color_discrete_sequence=['#C00000'],
            labels={'faixa': 'Faixa Etária', 'total': 'Desligamentos'}
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Evolução temporal
    st.markdown("---")
    st.subheader("📅 Evolução de Desligamentos ao Longo do Tempo")
    df_dem['mes'] = df_dem['data_demissao'].dt.to_period('M').astype(str)
    dem_mes = df_dem.groupby('mes').size().reset_index(name='total')
    dem_mes = dem_mes.sort_values('mes').tail(24)
    fig5 = px.area(
        dem_mes, x='mes', y='total',
        title='Desligamentos por Mês (últimos 24 meses)',
        color_discrete_sequence=['#C00000'],
        labels={'mes': 'Mês', 'total': 'Desligamentos'}
    )
    fig5.update_xaxes(tickangle=45)
    st.plotly_chart(fig5, use_container_width=True)

    # Comparativo turnover vs atestados por setor
    st.markdown("---")
    st.subheader("⚠️ Setores Mais Problemáticos — Visão Combinada")

    at_setor_r  = df_at.groupby('setor').size().reset_index(name='atestados')
    dem_setor_r = df_dem.groupby('setor').size().reset_index(name='demissoes')
    combinado   = at_setor_r.merge(dem_setor_r, on='setor', how='outer').fillna(0)

    fig6 = go.Figure()
    fig6.add_trace(go.Bar(name='Atestados',   x=combinado['setor'], y=combinado['atestados'],  marker_color='#2E75B6'))
    fig6.add_trace(go.Bar(name='Demissões',   x=combinado['setor'], y=combinado['demissoes'],  marker_color='#C00000'))
    fig6.update_layout(
        barmode='group',
        title='Atestados vs Demissões por Setor',
        xaxis_title='Setor',
        yaxis_title='Quantidade',
        legend_title='Indicador'
    )
    st.plotly_chart(fig6, use_container_width=True)

    # Tabela resumo
    st.markdown("---")
    st.subheader("📋 Tabela Resumo por Setor")
    func_setor  = df_func.groupby('setor').agg(total=('ativo','count'), ativos=('ativo','sum')).reset_index()
    func_setor['inativos'] = func_setor['total'] - func_setor['ativos']
    func_setor['turnover'] = (func_setor['inativos'] / func_setor['total'] * 100).round(1)
    resumo = func_setor.merge(at_setor_r, on='setor', how='left').fillna(0)
    resumo.columns = ['Setor','Total','Ativos','Desligados','Turnover (%)','Atestados']
    resumo = resumo.sort_values('Turnover (%)', ascending=False)
    st.dataframe(resumo, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════
#  ABA 4 — PREVISÃO IA
# ════════════════════════════════════════════
with tab4:
    st.header("🤖 Previsão de Risco de Desligamento")
    st.info("Preencha os dados do funcionário abaixo para obter a previsão do modelo de Machine Learning.")

    col1, col2 = st.columns(2)

    with col1:
        idade   = st.slider("Idade", 18, 65, 30)
        genero  = st.selectbox("Gênero", ["M", "F"], format_func=lambda x: "Masculino" if x == "M" else "Feminino")
        setor   = st.selectbox("Setor", sorted(df_func['setor'].unique()))
        salario = st.number_input("Salário (R$)", min_value=1500.0, max_value=15000.0, value=3000.0, step=100.0)

    with col2:
        tempo   = st.number_input("Tempo de Empresa (dias)", min_value=30, max_value=3650, value=365)
        n_at    = st.slider("Número de Atestados", 0, 30, 2)
        dias_at = st.slider("Total de Dias Afastado", 0, 90, 3)

    st.markdown("---")

    if st.button("🔍 Prever Risco de Desligamento", type="primary", use_container_width=True):
        payload = {
            "idade":               idade,
            "genero":              genero,
            "setor":               setor,
            "salario":             salario,
            "tempo_empresa":       tempo,
            "n_atestados":         n_at,
            "total_dias_atestado": dias_at
        }
        try:
            resp   = requests.post("http://localhost:8000/prever", json=payload, timeout=5)
            result = resp.json()

            prob  = result['probabilidade_saida'] * 100
            risco = result['risco']

            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("📊 Probabilidade de Saída", f"{prob:.1f}%")
            col_r2.metric("⚠️ Nível de Risco", risco)
            col_r3.metric("💡 Recomendação", result.get('recomendacao', '—'))

            # Barra de progresso visual
            cor = "red" if risco == "Alto" else "orange" if risco == "Médio" else "green"
            st.markdown(f"""
                <div style="margin-top:20px;">
                    <p style="font-size:1.1em;">Probabilidade de desligamento:</p>
                    <div style="background:#eee; border-radius:10px; height:30px; width:100%;">
                        <div style="background:{cor}; width:{prob:.1f}%; height:30px; border-radius:10px;
                                    display:flex; align-items:center; justify-content:center; color:white; font-weight:bold;">
                            {prob:.1f}%
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            if risco == "Alto":
                st.error("🔴 RISCO ALTO — Recomenda-se ação imediata: conversa com o coordenador, revisão de benefícios ou remanejamento de setor.")
            elif risco == "Médio":
                st.warning("🟡 RISCO MÉDIO — Monitorar de perto. Considerar pesquisa de clima ou feedback individual.")
            else:
                st.success("🟢 RISCO BAIXO — Funcionário estável. Manter acompanhamento padrão.")

        except requests.exceptions.ConnectionError:
            st.error("❌ API não encontrada! Certifique-se de que a API está rodando com o comando:  uvicorn app.api:app --reload")
        except Exception as e:
            st.error(f"❌ Erro inesperado: {e}")