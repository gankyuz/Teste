import streamlit as st
import pystac_client
import stackstac
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import numpy as np
import folium
from streamlit_folium import st_folium
from folium.plugins import Draw

# --- Configuração da Página ---
st.set_page_config(page_title="Monitoramento de Manguezais", layout="wide")

st.title("🌱 Monitoramento de Manguezais via Satélite (Sentinel-2)")
st.markdown("""
**Instruções:**
1. Use as ferramentas de desenho no mapa (quadrado preto) para selecionar uma área.
2. Clique em 'Processar' para gerar a análise.
""")

# --- Função Principal de Processamento ---

@st.cache_data(ttl=3600)
def get_sentinel_data(bbox):
    """
    Busca dados Sentinel-2, baixa bandas Red, NIR e Green,
    e calcula NDVI (Vegetação) e NDWI (Água).
    """
    # 1. Conectar ao Catálogo Público (Earth Search AWS)
    URL = "https://earth-search.aws.element84.com/v1"
    catalog = pystac_client.Client.open(URL)

    # 2. Busca de imagens (Filtros: Data e Nuvens)
    # Dica: Ajuste as datas conforme a necessidade do projeto
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2023-08-01/2023-11-30", 
        query={"eo:cloud_cover": {"lt": 20}} # Max 20% de nuvens
    )
    
    items = search.item_collection()
    
    if not len(items):
        return None, None, None

    # Seleciona o item mais recente
    selected_item = items[0]

    # 3. Carregamento Lazy (Preguiçoso)
    # Baixamos Red, NIR (para NDVI) e Green (para NDWI)
    # IMPORTANTE: removemos dtype="float32" para evitar erros de escala
    da = stackstac.stack(
        selected_item,
        assets=["red", "nir", "green"], 
        bounds=bbox,
        epsg=4326, 
        resolution=0.0001, # ~10m
        fill_value=np.nan
    )
    
    da = da.squeeze() # Remove dimensão de tempo

    # 4. Preparação das Bandas (Conversão para float32 para economizar memória no cálculo)
    nir = da.sel(band="nir").astype("float32")
    red = da.sel(band="red").astype("float32")
    green = da.sel(band="green").astype("float32")
    
    # 5. Cálculo do NDVI (Saúde da Vegetação)
    # Fórmula: (NIR - Red) / (NIR + Red)
    den_ndvi = nir + red
    ndvi = xr.where(den_ndvi == 0, np.nan, (nir - red) / den_ndvi)

    # 6. Cálculo do NDWI (Índice de Água Diferença Normalizada)
    # Fórmula de McFeeters: (Green - NIR) / (Green + NIR)
    # Isso ajuda a diferenciar água barrenta de solo exposto
    den_ndwi = green + nir
    ndwi = xr.where(den_ndwi == 0, np.nan, (green - nir) / den_ndwi)
    
    # O .compute() dispara o download real e o processamento paralelo
    return ndvi.compute(), ndwi.compute(), selected_item

# --- Interface: Mapa de Seleção ---

# Centralizado no litoral norte do Brasil (região de mangues)
m = folium.Map(location=[-0.87, -46.63], zoom_start=10)

draw = Draw(
    export=True,
    position="topleft",
    draw_options={
        "polyline": False,
        "polygon": False,
        "circle": False,
        "marker": False,
        "circlemarker": False,
        "rectangle": True, # Força o usuário a desenhar retângulos (BBOX)
    },
)
draw.add_to(m)

st.subheader("1. Seleção da Área de Estudo")
output = st_folium(m, width=1000, height=500)

# --- Lógica de Execução ---

if output and output.get("all_drawings"):
    last_drawing = output["all_drawings"][-1]
    coords = last_drawing["geometry"]["coordinates"][0]
    
    # Extrair BBOX [min_lon, min_lat, max_lon, max_lat]
    lons = [p[0] for p in coords]
    lats = [p[1] for p in coords]
    bbox = [min(lons), min(lats), max(lons), max(lats)]
    
    st.info(f"Coordenadas selecionadas: {bbox}")

    if st.button("🚀 Processar Análise Ambiental"):
        with st.spinner('Baixando imagens, corrigindo refletância e calculando índices...'):
            try:
                ndvi_data, ndwi_data, metadata = get_sentinel_data(bbox)
                
                if ndvi_data is None:
                    st.error("⚠️ Nenhuma imagem limpa encontrada para esta área nesta data. Tente uma área maior ou mude o período.")
                else:
                    st.success(f"Sucesso! Imagem capturada em: {metadata.datetime.date()}")
                    
                    # Layout de colunas para os mapas
                    col1, col2 = st.columns(2)
                    
                    # === MAPA 1: NDVI (Saúde Vegetal) ===
                    with col1:
                        st.subheader("Saúde da Vegetação (NDVI)")
                        fig, ax = plt.subplots(figsize=(6, 6))
                        
                        # Plot NDVI
                        im = ndvi_data.plot.imshow(ax=ax, cmap="RdYlGn", vmin=-0.1, vmax=0.8, add_colorbar=False)
                        ax.axis("off")
                        ax.set_title("Gradiente de Vigor Vegetativo")
                        
                        # Colorbar explicativa
                        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05)
                        cbar.set_ticks([-0.1, 0.2, 0.5, 0.8])
                        cbar.set_ticklabels(['Água/Solo', 'Estresse', 'Saudável', 'Muito Denso'])
                        
                        st.pyplot(fig)

                    # === MAPA 2: Classificação Inteligente (Com Correção de Água) ===
                    with col2:
                        st.subheader("Classificação de Cobertura")
                        
                        # --- LÓGICA DE CORREÇÃO ---
                        # 1. Se NDWI > 0.0, é ÁGUA (Azul), ignorando o valor do NDVI.
                        # 2. Se não for água e NDVI < 0.25, é SOLO EXPOSTO (Vermelho).
                        # 3. O resto é VEGETAÇÃO (Verde).
                        
                        class_map = xr.where(ndwi_data > 0.0, 0,  # Classe 0: Água
                                    xr.where(ndvi_data < 0.25, 1, # Classe 1: Solo
                                             2))                  # Classe 2: Vegetação
                        
                        fig2, ax2 = plt.subplots(figsize=(6, 6))
                        
                        # Definição exata das cores para as classes 0, 1 e 2
                        cmap_classes = mcolors.ListedColormap(['#1f77b4', '#d62728', '#2ca02c']) 
                        bounds = [-0.5, 0.5, 1.5, 2.5]
                        norm = mcolors.BoundaryNorm(bounds, cmap_classes.N)
                        
                        ax2.imshow(class_map, cmap=cmap_classes, norm=norm)
                        ax2.axis("off")
                        ax2.set_title("Água vs. Solo vs. Mangue")
                        
                        # Legenda manual
                        patches = [
                            mpatches.Patch(color='#1f77b4', label='Água (Rios/Mar)'),
                            mpatches.Patch(color='#d62728', label='Solo Exposto / Lama'),
                            mpatches.Patch(color='#2ca02c', label='Vegetação (Mangue)')
                        ]
                        ax2.legend(handles=patches, loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=2)
                        
                        st.pyplot(fig2)

                    # === ESTATÍSTICAS ===
                    st.divider()
                    st.subheader("📊 Diagnóstico da Área")
                    
                    c_stat1, c_stat2 = st.columns([1, 2])
                    
                    with c_stat1:
                        # Cálculos de porcentagem
                        total_pixels = ndvi_data.size
                        pixels_solo = int((class_map == 1).sum())
                        pixels_veg = int((class_map == 2).sum())
                        
                        perc_solo = (pixels_solo / total_pixels) * 100
                        perc_veg = (pixels_veg / total_pixels) * 100
                        
                        st.metric("Cobertura Vegetal", f"{perc_veg:.1f}%")
                        st.metric("Solo Exposto / Lama", f"{perc_solo:.1f}%")
                        
                        if perc_solo > 30:
                            st.warning("⚠️ Alerta: Alta exposição de solo detectada.")
                    
                    with c_stat2:
                        # Histograma
                        fig3, ax3 = plt.subplots(figsize=(8, 3))
                        
                        # Plotamos o histograma apenas onde NÃO é água (usando o NDWI para filtrar)
                        # Isso deixa o gráfico mais "limpo", mostrando apenas a saúde da terra
                        valid_pixels = ndvi_data.where(ndwi_data <= 0.0).values.flatten()
                        valid_pixels = valid_pixels[~np.isnan(valid_pixels)] # remove NaNs
                        
                        ax3.hist(valid_pixels, bins=50, color='green', alpha=0.6, range=(-0.2, 1))
                        ax3.set_title("Distribuição de Saúde (Excluindo corpos d'água)")
                        ax3.set_xlabel("NDVI")
                        ax3.set_ylabel("Pixels")
                        ax3.axvline(0.25, color='red', linestyle='--', label='Limite Solo/Veg')
                        ax3.legend()
                        
                        st.pyplot(fig3)

            except Exception as e:
                st.error(f"Ocorreu um erro no processamento: {e}")
                st.write("Dica: Se o erro for de memória, tente selecionar uma área menor.")