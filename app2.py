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
**Nota:** O sistema aplica filtragem automática de nuvens usando a banda SCL.
""")

# --- Função Principal de Processamento ---

@st.cache_data(ttl=3600)
def get_sentinel_data(bbox):
    """
    Busca dados Sentinel-2, baixa bandas Red, NIR, Green e SCL,
    filtra nuvens/sombras e calcula NDVI (Vegetação) e NDWI (Água).
    """
    # 1. Conectar ao Catálogo Público (Earth Search AWS)
    URL = "https://earth-search.aws.element84.com/v1"
    catalog = pystac_client.Client.open(URL)

    # 2. Busca de imagens (Filtros: Data e Nuvens)
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2023-08-01/2023-11-30", 
        query={"eo:cloud_cover": {"lt": 20}}
    )
    
    items = search.item_collection()
    
    if not len(items):
        return None, None, None

    # Seleciona o item mais recente
    selected_item = items[0]

    # 3. Carregamento Lazy
    # --- ALTERAÇÃO 1: Adicionada a banda "scl" (Scene Classification) ---
    da = stackstac.stack(
        selected_item,
        assets=["red", "nir", "green", "scl"], 
        bounds=bbox,
        epsg=4326, 
        resolution=0.0001, # ~10m
        fill_value=np.nan
    )
    
    da = da.squeeze()

    # 4. Preparação das Bandas e Máscara de Nuvens
    # Convertemos para float32 para cálculo, exceto SCL que é inteira
    nir = da.sel(band="nir").astype("float32")
    red = da.sel(band="red").astype("float32")
    green = da.sel(band="green").astype("float32")
    scl = da.sel(band="scl").astype("uint8") # Banda de classificação

    # --- ALTERAÇÃO 2: Lógica de Filtragem SCL ---
    # Valores SCL Sentinel-2: 
    # 3=Sombra, 8-10=Nuvens, 1=Saturado/Defeito.
    # Queremos manter: 4 (Vegetação), 5 (Solo), 6 (Água), 7 (Não classificado)
    valid_pixels_mask = scl.isin([4, 5, 6, 7])
    
    # Aplicamos a máscara: Onde for False (nuvem), vira NaN
    nir = nir.where(valid_pixels_mask)
    red = red.where(valid_pixels_mask)
    green = green.where(valid_pixels_mask)
    
    # 5. Cálculo do NDVI (Saúde da Vegetação)
    den_ndvi = nir + red
    ndvi = xr.where(den_ndvi == 0, np.nan, (nir - red) / den_ndvi)
    # Clip para garantir intervalo matemático correto (-1 a 1)
    ndvi = ndvi.clip(-1, 1)

    # 6. Cálculo do NDWI (Índice de Água)
    den_ndwi = green + nir
    ndwi = xr.where(den_ndwi == 0, np.nan, (green - nir) / den_ndwi)
    ndwi = ndwi.clip(-1, 1)
    
    return ndvi.compute(), ndwi.compute(), selected_item

# --- Interface: Mapa de Seleção ---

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
        "rectangle": True,
    },
)
draw.add_to(m)

st.subheader("1. Seleção da Área de Estudo")
output = st_folium(m, width=1000, height=500)

# --- Lógica de Execução ---

if output and output.get("all_drawings"):
    last_drawing = output["all_drawings"][-1]
    coords = last_drawing["geometry"]["coordinates"][0]
    
    lons = [p[0] for p in coords]
    lats = [p[1] for p in coords]
    bbox = [min(lons), min(lats), max(lons), max(lats)]
    
    st.info(f"Coordenadas selecionadas: {bbox}")

    if st.button("🚀 Processar Análise Ambiental"):
        with st.spinner('Baixando dados, removendo nuvens e calculando índices...'):
            try:
                ndvi_data, ndwi_data, metadata = get_sentinel_data(bbox)
                
                if ndvi_data is None:
                    st.error("⚠️ Nenhuma imagem encontrada.")
                else:
                    st.success(f"Sucesso! Imagem de: {metadata.datetime.date()}")
                    
                    # Layout de colunas
                    col1, col2 = st.columns(2)
                    
                    # === MAPA 1: NDVI ===
                    with col1:
                        st.subheader("Saúde da Vegetação (NDVI)")
                        fig, ax = plt.subplots(figsize=(6, 6))
                        
                        # Definindo vmin/vmax inteligentes baseado nos dados (excluindo NaNs)
                        im = ndvi_data.plot.imshow(ax=ax, cmap="RdYlGn", vmin=-0.1, vmax=0.8, add_colorbar=False)
                        ax.axis("off")
                        ax.set_title("Gradiente de Vigor Vegetativo")
                        
                        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05)
                        cbar.set_ticks([-0.1, 0.2, 0.5, 0.8])
                        cbar.set_ticklabels(['Água/Solo', 'Estresse', 'Saudável', 'Muito Denso'])
                        
                        st.pyplot(fig)

                    # === MAPA 2: Classificação Inteligente ===
                    with col2:
                        st.subheader("Classificação de Cobertura")
                        
                        # Lógica de Classificação
                        # 1. NDWI > 0.05 -> Água (Ajuste para evitar lama úmida)
                        # 2. NDVI < 0.25 -> Solo
                        # 3. Resto -> Vegetação
                        class_map = xr.where(ndwi_data > 0.05, 0, 
                                    xr.where(ndvi_data < 0.25, 1, 
                                             2))
                        
                        # --- ALTERAÇÃO 3: Proteção contra Nuvens no Mapa Final ---
                        # Onde o NDVI é NaN (por causa da nuvem removida), o class_map deve ser NaN também
                        class_map = class_map.where(ndvi_data.notnull())

                        fig2, ax2 = plt.subplots(figsize=(6, 6))
                        
                        cmap_classes = mcolors.ListedColormap(['#1f77b4', '#d62728', '#2ca02c']) 
                        # Adiciona cor branca para o fundo/nuvens se necessário, mas o NaN fica transparente
                        bounds = [-0.5, 0.5, 1.5, 2.5]
                        norm = mcolors.BoundaryNorm(bounds, cmap_classes.N)
                        
                        ax2.imshow(class_map, cmap=cmap_classes, norm=norm, interpolation='nearest')
                        ax2.axis("off")
                        ax2.set_title("Água vs. Solo vs. Mangue")
                        
                        patches = [
                            mpatches.Patch(color='#1f77b4', label='Água'),
                            mpatches.Patch(color='#d62728', label='Solo Exposto / Lama'),
                            mpatches.Patch(color='#2ca02c', label='Vegetação')
                        ]
                        ax2.legend(handles=patches, loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=2)
                        
                        st.pyplot(fig2)

                    # === ESTATÍSTICAS ===
                    st.divider()
                    st.subheader("📊 Diagnóstico da Área")
                    
                    c_stat1, c_stat2 = st.columns([1, 2])
                    
                    with c_stat1:
                        # Cálculos ignorando NaNs
                        total_valid_pixels = int(ndvi_data.count()) # count conta apenas não-nulos
                        
                        if total_valid_pixels > 0:
                            pixels_solo = int((class_map == 1).sum())
                            pixels_veg = int((class_map == 2).sum())
                            pixels_agua = int((class_map == 0).sum())
                            
                            perc_solo = (pixels_solo / total_valid_pixels) * 100
                            perc_veg = (pixels_veg / total_valid_pixels) * 100
                            perc_agua = (pixels_agua / total_valid_pixels) * 100
                            
                            st.metric("Vegetação (Mangue)", f"{perc_veg:.1f}%")
                            st.metric("Solo Exposto / Lama", f"{perc_solo:.1f}%")
                            st.metric("Água", f"{perc_agua:.1f}%")
                            
                            if perc_solo > 30:
                                st.warning("⚠️ Alerta: Alta exposição de solo detectada.")
                        else:
                            st.warning("A área selecionada está totalmente coberta por nuvens ou sem dados.")
                    
                    with c_stat2:
                        fig3, ax3 = plt.subplots(figsize=(8, 3))
                        
                        # Histograma apenas de pixels válidos de terra (exclui água e nuvens)
                        valid_pixels = ndvi_data.where(ndwi_data <= 0.05).values.flatten()
                        valid_pixels = valid_pixels[~np.isnan(valid_pixels)]
                        
                        if len(valid_pixels) > 0:
                            ax3.hist(valid_pixels, bins=50, color='green', alpha=0.6, range=(-0.2, 1))
                            ax3.set_title("Distribuição de Saúde (Apenas Terra Firme)")
                            ax3.set_xlabel("NDVI")
                            ax3.set_ylabel("Contagem de Pixels")
                            ax3.axvline(0.25, color='red', linestyle='--', label='Limite Solo/Veg')
                            ax3.legend()
                            st.pyplot(fig3)
                        else:
                            st.write("Sem dados suficientes para histograma.")

            except Exception as e:
                st.error(f"Ocorreu um erro no processamento: {e}")