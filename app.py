from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

# 1. Leitura robusta do CSV (mesma pasta do app.py, com fallback para data/)
BASE_DIR = Path(__file__).resolve().parent
candidatos_csv = [
    BASE_DIR / "ecommerce_estatistica.csv",
    BASE_DIR / "data" / "ecommerce_estatistica.csv",
]
csv_path = next((p for p in candidatos_csv if p.exists()), candidatos_csv[0])

df = pd.read_csv(csv_path)
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

generos = sorted(df["Gênero"].dropna().unique())
temporadas = sorted(df["Temporada"].dropna().unique())

app = Dash(__name__)
app.title = "Dashboard E-commerce — Módulo 23"
server = app.server  # exposto para deploy (ex.: gunicorn app:server)

app.layout = html.Div(
    style={"maxWidth": "1200px", "margin": "0 auto", "padding": "24px", "fontFamily": "Arial, sans-serif"},
    children=[
        html.H1("Análise Exploratória de E-commerce (Dash)"),
        html.P(
            "Filtre os dados para explorar distribuição de preços, vendas, correlações, marcas e descontos."
        ),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px", "marginBottom": "24px"},
            children=[
                html.Div(
                    children=[
                        html.Label("Gênero"),
                        dcc.Dropdown(
                            id="filtro-genero",
                            options=[{"label": g, "value": g} for g in generos],
                            value=generos,
                            multi=True,
                        ),
                    ]
                ),
                html.Div(
                    children=[
                        html.Label("Temporada"),
                        dcc.Dropdown(
                            id="filtro-temporada",
                            options=[{"label": t, "value": t} for t in temporadas],
                            value=temporadas,
                            multi=True,
                        ),
                    ]
                ),
            ],
        ),
        dcc.Graph(id="fig-histograma"),
        dcc.Graph(id="fig-dispersao"),
        dcc.Graph(id="fig-heatmap"),
        dcc.Graph(id="fig-barras"),
        dcc.Graph(id="fig-pizza"),
        dcc.Graph(id="fig-densidade"),
        dcc.Graph(id="fig-regressao"),
    ],
)


@app.callback(
    Output("fig-histograma", "figure"),
    Output("fig-dispersao", "figure"),
    Output("fig-heatmap", "figure"),
    Output("fig-barras", "figure"),
    Output("fig-pizza", "figure"),
    Output("fig-densidade", "figure"),
    Output("fig-regressao", "figure"),
    Input("filtro-genero", "value"),
    Input("filtro-temporada", "value"),
)
def atualizar_graficos(generos_sel, temporadas_sel):
    dff = df.copy()
    if generos_sel:
        dff = dff[dff["Gênero"].isin(generos_sel)]
    if temporadas_sel:
        dff = dff[dff["Temporada"].isin(temporadas_sel)]
    if dff.empty:
        dff = df.copy()

    # 1. Histograma de Preços
    fig_hist = px.histogram(
        dff,
        x="Preço",
        nbins=20,
        title="Distribuição de Preços dos Produtos",
        labels={"Preço": "Preço (R$)", "count": "Frequência de Produtos"},
    )

    # 2. Dispersão (Preço vs. Qtd_Vendidos_Cod em escala log)
    dff_disp = dff[dff["Qtd_Vendidos_Cod"] > 0]
    fig_disp = px.scatter(
        dff_disp,
        x="Preço",
        y="Qtd_Vendidos_Cod",
        color="Gênero",
        log_y=True,
        opacity=0.75,
        title="Relação entre Preço e Quantidade Vendida (Escala Log)",
        labels={"Preço": "Preço (R$)", "Qtd_Vendidos_Cod": "Quantidade Vendida Codificada (log)"},
    )

    # 3. Mapa de Calor (Correlação de Pearson)
    cols_corr = [
        "Nota",
        "N_Avaliações",
        "Desconto",
        "Preço",
        "Qtd_Vendidos_Cod",
        "Marca_Freq",
        "Material_Freq",
    ]
    corr = dff[cols_corr].corr()
    fig_heat = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Mapa de Calor de Correlação (Pearson)",
    )

    # 4. Barras (Top 10 Marcas)
    top_marcas = dff["Marca"].value_counts().head(10).sort_values()
    fig_bar = px.bar(
        x=top_marcas.values,
        y=top_marcas.index,
        orientation="h",
        title="Top 10 Marcas com Maior Quantidade de Produtos",
        labels={"x": "Quantidade de Produtos", "y": "Marca"},
    )

    # 5. Pizza (Participação por Gênero com agrupamento < 3% em Outros)
    genero_counts = dff["Gênero"].value_counts()
    mask_top = (genero_counts / genero_counts.sum()) >= 0.03
    top_genero = genero_counts[mask_top]
    outros = genero_counts[~mask_top].sum()
    if outros > 0:
        top_genero = pd.concat([top_genero, pd.Series({"Outros": outros})])
    fig_pie = px.pie(
        values=top_genero.values,
        names=top_genero.index,
        title="Participação Percentual de Produtos por Gênero",
    )

    # 6. Densidade (KDE aproximado via histograma normalizado / curva suavizada)
    desc = dff["Desconto"].dropna().to_numpy(dtype=float)
    if len(desc) > 1 and np.std(desc) > 0:
        grid = np.linspace(desc.min(), desc.max(), 200)
        bw = 1.06 * np.std(desc) * (len(desc) ** (-1 / 5))
        bw = max(bw, 1e-6)
        kde = np.exp(-0.5 * ((grid[:, None] - desc[None, :]) / bw) ** 2).sum(axis=1) / (
            len(desc) * bw * np.sqrt(2 * np.pi)
        )
    else:
        grid, kde = desc, np.zeros_like(desc)
    fig_kde = go.Figure()
    fig_kde.add_trace(go.Scatter(x=grid, y=kde, fill="tozeroy", name="Densidade"))
    fig_kde.update_layout(
        title="Densidade da Distribuição de Descontos",
        xaxis_title="Desconto (%)",
        yaxis_title="Densidade",
    )

    # 7. Regressão Linear (N_Avaliações_MinMax vs. Qtd_Vendidos_Cod)
    fig_reg = px.scatter(
        dff,
        x="N_Avaliações_MinMax",
        y="Qtd_Vendidos_Cod",
        trendline="ols",
        opacity=0.6,
        title="Regressão Linear: Avaliações Normalizadas vs. Quantidade Vendida",
        labels={
            "N_Avaliações_MinMax": "Número de Avaliações (N_Avaliações_MinMax)",
            "Qtd_Vendidos_Cod": "Quantidade Vendida Codificada",
        },
    )

    return fig_hist, fig_disp, fig_heat, fig_bar, fig_pie, fig_kde, fig_reg


if __name__ == "__main__":
    app.run(debug=True)