import base64
import io
import json
import re
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests
import streamlit as st
from google import genai
from PIL import Image, ImageOps

MODELO = "gemini-3.5-flash-lite"
ARCHIVO = Path(__file__).with_name("historial.csv")
COLUMNAS = ["Marca", "Producto", "Compra", "Venta", "Gastos",
            "Beneficio previsto", "Vendida", "Precio real"]
INSTRUCCIONES = """Ayudas a revender ropa en Vinted en España.
Responde en español, corto y claro. No tienes precios actuales de Vinted:
no inventes datos, y si no estás seguro dilo. Con una foto no puedes
garantizar que una prenda sea original."""
MAX_FOTOS = 6
VALORAR = """Analiza esta prenda a fondo, mirando todas las fotos si las hay:
1. Qué se ve: marca, tipo, color y talla si aparece.
2. Defectos visibles (manchas, roturas, desgaste) y en qué foto.
3. Qué revisar para saber si es original.
4. Demanda probable y si mi precio de venta parece realista (es una estimación).
5. Veredicto: comprar, regatear o pasar, con una nota de 0 a 10.
Si algo no se ve bien, dilo y pide la foto que falta."""


def preparar_foto(archivo):
    """Endereza, reduce y convierte a JPG (también quita la ubicación)."""
    imagen = ImageOps.exif_transpose(Image.open(io.BytesIO(archivo.getvalue())))
    imagen.thumbnail((1600, 1600))
    if imagen.mode != "RGB":
        fondo = Image.new("RGB", imagen.size, "white")
        imagen = imagen.convert("RGBA")
        fondo.paste(imagen, mask=imagen)
        imagen = fondo
    salida = io.BytesIO()
    imagen.save(salida, "JPEG", quality=85)
    return salida.getvalue()


def a_numero(valor):
    texto = str(valor or 0).replace("€", "").replace(" ", "")
    if "," in texto:
        texto = texto.replace(".", "").replace(",", ".")
    try:
        return max(float(texto), 0.0)
    except ValueError:
        return 0.0


def explicar(error):
    texto = str(error)
    if "429" in texto:
        return "Has llegado al límite gratis. Espera un poco y prueba otra vez."
    if "503" in texto:
        return "La IA está saturada. Prueba en un minuto."
    if "API key" in texto or "API_KEY" in texto:
        return "No encuentro tu clave o no es válida. Revisa la configuración de secretos."
    return f"No ha funcionado: {texto}"


def nueva_prenda():
    for campo in ("marca", "producto", "estado", "anuncio", "url_vinted"):
        st.session_state[campo] = ""
    st.session_state.compra = st.session_state.venta = st.session_state.gastos = 0.0
    st.session_state.chat = []
    st.session_state.anterior = None
    st.session_state.enviadas = []
    st.session_state["resultado_oportunidad"] = ""
    for campo in ("busqueda_visual", "busqueda_url", "analisis_visual", "datos_url_vinted", "comparacion_vinted"):
        st.session_state.pop(campo, None)
    st.session_state.ronda = st.session_state.get("ronda", 0) + 1


def cargar():
    if not ARCHIVO.exists():
        return pd.DataFrame(columns=COLUMNAS)
    try:
        datos = pd.read_csv(ARCHIVO, sep=";", decimal=",", encoding="utf-8-sig",
                            dtype={"Marca": str, "Producto": str})
        datos = datos[COLUMNAS].copy()
        for columna in ("Compra", "Venta", "Gastos", "Beneficio previsto", "Precio real"):
            datos[columna] = pd.to_numeric(datos[columna])
    except Exception:
        st.error("No puedo leer historial.csv. No lo toco: cámbiale el nombre "
                 "para empezar uno nuevo.")
        st.stop()
    datos["Vendida"] = datos["Vendida"].astype(str).str.lower().isin(
        ["true", "verdadero", "1", "1.0"])
    return datos.fillna({"Marca": "", "Producto": ""})


def guardar(datos):
    try:
        datos.to_csv(ARCHIVO, index=False, sep=";", decimal=",",
                     encoding="utf-8-sig")
        return True
    except PermissionError:
        st.error("No se pudo guardar. Cierra historial.csv si lo tienes en Excel.")
        return False


def rellenar():
    texto = st.session_state.anuncio.strip()
    if not texto:
        st.session_state.aviso = "Pega primero el texto del anuncio."
        return
    pregunta = ('Del anuncio de abajo saca los datos. Responde solo con JSON: '
                '{"marca": "", "modelo": "", "estado": "", "precio": 0}. '
                'Si un dato no aparece, déjalo vacío o en 0. No inventes.\n\n' + texto)
    try:
        cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
        respuesta = cliente.interactions.create(model=MODELO, input=pregunta)
        salida = respuesta.output_text
        datos = json.loads(salida[salida.index("{"):salida.rindex("}") + 1])
        for clave, campo in (("marca", "marca"), ("modelo", "producto"), ("estado", "estado")):
            st.session_state[campo] = str(datos.get(clave) or "")
        st.session_state.compra = a_numero(datos.get("precio"))
        st.session_state.aviso = "Datos rellenados. Revísalos."
    except Exception as error:
        st.session_state.aviso = explicar(error)


def identificar_prenda_por_foto(fotos_prenda):
    """Usa Gemini Vision para describir la prenda y crear términos de búsqueda."""
    if not fotos_prenda:
        st.session_state["analisis_visual"] = {
            "error": "Sube al menos una foto antes de identificar la prenda."
        }
        return

    instrucciones = """Analiza las fotos de una prenda para buscarla en tiendas de segunda mano.
Devuelve SOLO un JSON válido con estas claves: marca, tipo, modelo_probable,
color, detalles_visuales, busqueda_vinted, busqueda_modelo_web.
No inventes un modelo exacto. Si no puedes identificarlo, deja modelo_probable vacío.
La búsqueda Vinted debe ser corta y contener palabras útiles (marca, tipo, color,
detalles distintivos), sin frases largas. La búsqueda web puede incluir el posible modelo."""
    entrada = [{"type": "text", "text": instrucciones}]
    for _, contenido in fotos_prenda:
        entrada.append({"type": "image", "data": base64.b64encode(contenido).decode("utf-8"),
                        "mime_type": "image/jpeg"})
    try:
        cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
        with st.spinner("La IA está identificando la prenda a partir de las fotos..."):
            respuesta = cliente.interactions.create(model=MODELO, input=entrada)
        salida = respuesta.output_text
        datos = json.loads(salida[salida.index("{"):salida.rindex("}") + 1])
        busqueda = str(datos.get("busqueda_vinted") or "").strip()
        if not busqueda:
            busqueda = " ".join(str(datos.get(k) or "").strip()
                                for k in ("marca", "tipo", "color", "detalles_visuales")).strip()
        datos["busqueda_vinted"] = busqueda

        # Rellenar los campos principales con lo que la IA haya podido reconocer.
        marca_detectada = str(datos.get("marca") or "").strip()
        modelo_detectado = str(datos.get("modelo_probable") or "").strip()
        tipo_detectado = str(datos.get("tipo") or "").strip()
        color_detectado = str(datos.get("color") or "").strip()
        detalles_detectados = str(datos.get("detalles_visuales") or "").strip()

        if marca_detectada:
            st.session_state["marca"] = marca_detectada

        partes_producto = [modelo_detectado or tipo_detectado, color_detectado,
                           detalles_detectados]
        producto_detectado = " · ".join(x for x in partes_producto if x)
        if producto_detectado:
            st.session_state["producto"] = producto_detectado

        st.session_state["analisis_visual"] = datos
        st.session_state["busqueda_visual"] = busqueda
        st.session_state.pop("busqueda_url", None)
    except Exception as error:
        st.session_state["analisis_visual"] = {"error": explicar(error)}


def leer_url_vinted():
    """Intenta extraer título y descripción pública de un anuncio de Vinted."""
    url = st.session_state.get("url_vinted", "").strip()
    if not url.startswith(("https://www.vinted.es/", "https://vinted.es/")):
        st.session_state["datos_url_vinted"] = {"error": "Pega un enlace válido de Vinted España."}
        return
    try:
        respuesta = requests.get(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
            "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
        }, timeout=15)
        if respuesta.status_code != 200:
            raise ValueError(f"Vinted ha respondido con el código {respuesta.status_code}.")
        pagina = respuesta.text
        def meta(propiedad):
            patrones = [
                rf'<meta[^>]+property=["\']{re.escape(propiedad)}["\'][^>]+content=["\']([^"\']*)',
                rf'<meta[^>]+content=["\']([^"\']*)["\'][^>]+property=["\']{re.escape(propiedad)}["\']',
            ]
            for patron in patrones:
                hallado = re.search(patron, pagina, re.I)
                if hallado:
                    return hallado.group(1)
            return ""
        titulo = meta("og:title")
        descripcion = meta("og:description")
        imagen_url = meta("og:image")
        if not titulo:
            hallado = re.search(r"<title[^>]*>(.*?)</title>", pagina, re.I | re.S)
            titulo = hallado.group(1).strip() if hallado else ""
        titulo = re.sub(r"\s+", " ", titulo)
        descripcion = re.sub(r"\s+", " ", descripcion)
        if not titulo and not descripcion:
            raise ValueError("Vinted no ha dejado leer los datos del anuncio. Puede bloquear el acceso automático.")

        texto = " ".join(x for x in (titulo, descripcion) if x)
        datos_identificados = {}
        # Si Vinted publica la foto principal, Gemini también intenta reconocer la prenda por imagen.
        if imagen_url.startswith("https://"):
            try:
                foto_respuesta = requests.get(imagen_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
                foto_respuesta.raise_for_status()
                foto_jpg = preparar_foto(io.BytesIO(foto_respuesta.content))
                entrada = [{"type": "text", "text": (
                    "Identifica esta prenda para buscarla. Contexto del anuncio: " + texto +
                    "\nDevuelve solo JSON válido con marca, tipo, modelo_probable, color, "
                    "busqueda_vinted y busqueda_modelo_web. No inventes un modelo exacto.")},
                    {"type": "image", "data": base64.b64encode(foto_jpg).decode("utf-8"),
                     "mime_type": "image/jpeg"}]
                cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
                respuesta_ia = cliente.interactions.create(model=MODELO, input=entrada)
                salida_ia = respuesta_ia.output_text
                datos_identificados = json.loads(salida_ia[salida_ia.index("{"):salida_ia.rindex("}") + 1])
            except Exception:
                # El título y la descripción siguen siendo útiles aunque no se pueda leer la foto.
                datos_identificados = {}

        busqueda = str(datos_identificados.get("busqueda_vinted") or titulo or descripcion[:180]).strip()
        st.session_state["datos_url_vinted"] = {
            "titulo": titulo, "descripcion": descripcion, "url": url,
            "identificacion": datos_identificados
        }
        st.session_state["busqueda_url"] = busqueda
        st.session_state.pop("busqueda_visual", None)
    except Exception as error:
        st.session_state["datos_url_vinted"] = {"error": str(error), "url": url}


def comparar_precios_vinted():
    """Intenta leer precios visibles de resultados públicos de Vinted España."""
    visual = st.session_state.get("busqueda_visual", "").strip()
    datos_url = st.session_state.get("busqueda_url", "").strip()
    marca = st.session_state.get("marca", "").strip()
    producto = st.session_state.get("producto", "").strip()
    busqueda = visual or datos_url or " ".join(x for x in (marca, producto) if x).strip()
    if not busqueda:
        st.session_state["comparacion_vinted"] = {
            "error": "Primero identifica la prenda con una foto, pega un enlace de Vinted o escribe la marca/modelo."
        }
        return

    url = "https://www.vinted.es/catalog?" + urlencode({
        "search_text": busqueda, "order": "relevance"
    })
    try:
        respuesta = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
            },
            timeout=15,
        )
        if respuesta.status_code != 200:
            raise ValueError(f"Vinted ha respondido con el código {respuesta.status_code}.")

        html = respuesta.text
        # Busca importes en euros presentes en la página recibida.
        encontrados = re.findall(r"(?<![\w])([0-9]{1,4}(?:[.,][0-9]{1,2})?)\s*€", html)
        precios = []
        for valor in encontrados:
            numero = a_numero(valor)
            if 1 <= numero <= 2000 and numero not in precios:
                precios.append(numero)

        if len(precios) < 3:
            raise ValueError(
                "Vinted no ha mostrado suficientes precios legibles. Puede haber bloqueado la consulta."
            )

        # Limitamos el conjunto para evitar que textos ajenos a anuncios distorsionen la media.
        precios = precios[:40]
        media = sum(precios) / len(precios)
        st.session_state["venta"] = round(media, 2)
        st.session_state["comparacion_vinted"] = {
            "media": round(media, 2),
            "cantidad": len(precios),
            "precios": precios,
            "url": url,
        }
    except Exception as error:
        st.session_state["comparacion_vinted"] = {
            "error": str(error), "url": url
        }


def analizar_oportunidad(fotos_prenda):
    """Analiza la prenda, sus fotos y los números introducidos por el usuario."""
    prompt = f"""
{INSTRUCCIONES}

Analiza esta oportunidad de compra para revender en Vinted España.

Marca: {st.session_state.get('marca', '')}
Modelo o producto: {st.session_state.get('producto', '')}
Estado indicado: {st.session_state.get('estado', '')}
Precio de compra: {st.session_state.get('compra', 0)} €
Precio de venta estimado por el usuario: {st.session_state.get('venta', 0)} €
Otros gastos: {st.session_state.get('gastos', 0)} €

Quiero que respondas con estos apartados:
1. **Qué prenda parece ser:** marca, tipo, color y detalles visibles.
2. **Defectos:** manchas, roturas, desgaste u otros problemas. Di en qué foto se ven.
3. **Originalidad:** valoración orientativa de 0 a 10 y qué detalles habría que comprobar.
   No afirmes que es auténtica ni falsa si las fotos no lo permiten.
4. **Precio de reventa:** estima un rango razonable solo como orientación.
   No digas que has consultado Vinted ni inventes anuncios o precios actuales.
5. **Beneficio estimado:** calcula venta menos compra y gastos usando el precio de venta
   que he indicado. Si no he indicado precio de venta, dilo.
6. **Precio máximo de compra:** calcula cuánto podría pagar para intentar ganar al menos
   8 € después de los gastos, usando el precio de venta indicado.
7. **Veredicto:** COMPRAR, REGATEAR o PASAR.
8. **Nota de oportunidad:** de 0 a 10.
9. **Motivo:** explicación breve y clara.

Si faltan datos importantes, indícalo. No inventes información.
Responde en español y de forma ordenada.
"""

    entrada = [{"type": "text", "text": prompt}]
    for _, contenido in fotos_prenda:
        entrada.append({
            "type": "image",
            "data": base64.b64encode(contenido).decode("utf-8"),
            "mime_type": "image/jpeg"
        })

    try:
        cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
        with st.spinner("Gemini está analizando la prenda y sus fotos..."):
            respuesta = cliente.interactions.create(
                model=MODELO,
                input=entrada,
                system_instruction=INSTRUCCIONES
            )
        st.session_state["resultado_oportunidad"] = respuesta.output_text
    except Exception as error:
        st.error(explicar(error))


ESTILO = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3 {font-family:'Plus Jakarta Sans', 'Segoe UI', sans-serif;}
.block-container {max-width:1080px; padding:3.5rem 2rem 1rem;}
html, [data-testid="stMain"] {scroll-behavior:smooth;}
.barra {display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;
  padding:10px 12px 10px 22px; border-radius:999px; border:1px solid rgba(160,110,210,.35);
  background:rgba(160,110,210,.08);}
.logo {font-weight:800; font-size:1.25rem;} .logo span {color:#ff6b4a;}
.barra a {color:inherit !important; text-decoration:none !important; font-weight:600;
  font-size:.9rem; padding:8px 13px; border-radius:999px; display:inline-block;}
.barra a:hover {background:rgba(255,107,74,.18);}
.portada {display:flex; flex-wrap:wrap; gap:34px; align-items:center; margin-top:18px;
  padding:56px 46px; border-radius:36px; color:#fff;
  background:radial-gradient(circle at 85% 15%,#8b2f6b 0,transparent 45%),
             radial-gradient(circle at 10% 100%,#4a2a7a 0,transparent 50%), #24092a;}
.texto {flex:1 1 400px;}
.etiqueta {color:#ff8a65; font-weight:800; font-size:.75rem; letter-spacing:.14em;
  text-transform:uppercase;}
.titular {font-size:clamp(2.2rem,5vw,3.6rem); font-weight:800; line-height:1.06;
  letter-spacing:-.02em; margin:14px 0 18px;}
.sub {color:#e6d5ea; font-size:1.05rem; max-width:470px; margin-bottom:26px;}
.cta {display:inline-block; padding:13px 26px; border-radius:999px; font-weight:800;
  text-decoration:none !important; margin:0 10px 10px 0;}
.cta.uno {background:linear-gradient(90deg,#ff6b4a,#e8467c); color:#fff !important;}
.cta.dos {border:1px solid rgba(255,255,255,.35); color:#fff !important;}
.ejemplo {flex:0 1 290px; padding:26px; border-radius:28px; transform:rotate(2deg);
  background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.18);
  box-shadow:0 25px 60px rgba(0,0,0,.35);}
.fila {display:flex; justify-content:space-between; padding:11px 0;
  border-bottom:1px solid rgba(160,110,210,.28);}
.grande {font-size:3rem; font-weight:800; color:#ff7a57; line-height:1.2;}
.pasos {display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px;
  margin-top:22px;}
.paso {border-radius:26px; padding:24px; border:1px solid rgba(160,110,210,.3);
  background:linear-gradient(160deg,rgba(160,110,210,.14),rgba(255,107,74,.07));}
.paso i {font-style:normal; font-size:1.8rem;} .paso b {display:block; font-size:1.1rem; margin:8px 0 2px;}
.titulo {margin:100px 0 18px;} .titulo .etiqueta {color:#ff6b4a;}
.titulo div.nombre {font-size:2.3rem; font-weight:800; letter-spacing:-.02em; line-height:1.15;}
.titulo div.nota {opacity:.7;}
.resultado {border-radius:28px; padding:26px 28px; border:1px solid rgba(255,107,74,.45);
  background:linear-gradient(160deg,rgba(255,107,74,.13),rgba(160,110,210,.13));}
.veredicto {margin-top:18px; padding:13px; border-radius:999px; text-align:center; font-weight:800;}
.si {background:#1f9d6b; color:#fff;} .regatea {background:#f2b134; color:#2b1a00;}
.no {background:#d9435b; color:#fff;} .espera {background:rgba(160,110,210,.2);}
[class*="st-key-tarjeta"] {border-radius:28px !important; padding:26px !important;
  border:1px solid rgba(160,110,210,.3) !important; background:rgba(160,110,210,.06);}
[data-baseweb="input"], [data-baseweb="textarea"], [data-testid="stNumberInputContainer"],
[data-testid="stTextInputRootElement"], [data-testid="stFileUploaderDropzone"],
[data-testid="stExpander"] details, [data-testid="stChatInput"] > div {border-radius:18px !important;}
[data-testid="stMetric"] {border-radius:24px; padding:18px; text-align:center;
  border:1px solid rgba(160,110,210,.3); background:rgba(160,110,210,.09);}
.stButton button, .stLinkButton a {width:100%; border-radius:999px; border:0; padding:.65rem 1.2rem;
  font-weight:800; color:#fff !important; background:linear-gradient(90deg,#ff6b4a,#e8467c);
  transition:transform .15s, box-shadow .15s;}
.stButton button:hover, .stLinkButton a:hover {transform:translateY(-2px);
  box-shadow:0 10px 24px rgba(232,70,124,.35);}
.pie {margin-top:100px; border-radius:32px; padding:36px; text-align:center;
  background:#24092a; color:#e6d5ea;}
</style>"""

st.set_page_config(page_title="Resell SSI", page_icon="🛍️", layout="wide")
st.markdown(ESTILO, unsafe_allow_html=True)
st.markdown(
    '<div class="barra"><div class="logo">Resell <span>SSI</span></div><div>'
    '<a href="#prenda" target="_self">Prenda</a>'
    '<a href="#calcular" target="_self">Calcular</a>'
    '<a href="#buscar" target="_self">Buscar</a>'
    '<a href="#asesor" target="_self">Asesor IA</a>'
    '<a href="#inventario" target="_self">Inventario</a></div></div>'
    '<div class="portada"><div class="texto">'
    '<div class="etiqueta">Tu ayudante de reventa</div>'
    '<div class="titular">Compra con cabeza,<br>vende con margen.</div>'
    '<div class="sub">Calcula lo que ganas, pregunta a la IA y controla tus prendas '
    'en un solo sitio.</div>'
    '<a class="cta uno" href="#prenda" target="_self">Analizar una prenda</a>'
    '<a class="cta dos" href="#inventario" target="_self">Ver mi inventario</a></div>'
    '<div class="ejemplo"><div class="etiqueta">Ejemplo</div>'
    '<div class="grande">+17 €</div>'
    '<div class="fila"><span>Compra</span><b>15 €</b></div>'
    '<div class="fila"><span>Venta</span><b>35 €</b></div>'
    '<div class="fila"><span>Gastos</span><b>3 €</b></div></div></div>'
    '<div class="pasos">'
    '<div class="paso"><i>📸</i><b>Añade la prenda</b>Pega el anuncio o sube fotos.</div>'
    '<div class="paso"><i>✨</i><b>Analízala</b>Mira el margen y pregunta a la IA.</div>'
    '<div class="paso"><i>💸</i><b>Decide</b>Guarda, vende y mira lo que ganas.</div>'
    '</div>',
    unsafe_allow_html=True)


def seccion(titulo, ancla, etiqueta, texto):
    st.markdown(f'<div class="titulo" id="{ancla}"><div class="etiqueta">{etiqueta}</div>'
                f'<div class="nombre">{titulo}</div><div class="nota">{texto}</div></div>',
                unsafe_allow_html=True)
    return st.container()


st.session_state.setdefault("chat", [])
st.session_state.setdefault("anterior", None)
st.session_state.setdefault("enviadas", [])
st.session_state.setdefault("ronda", 0)
st.session_state.setdefault("resultado_oportunidad", "")

with seccion("La prenda", "prenda", "Paso 1", "Pega un anuncio o escribe los datos a mano."), \
        st.container(key="tarjeta_prenda"):
    st.button("🧹 Nueva prenda", on_click=nueva_prenda)

    with st.expander("📋 Pegar un anuncio"):
        st.text_area("Texto del anuncio", key="anuncio")
        st.button("Rellenar con la IA", on_click=rellenar)
        if st.session_state.get("aviso"):
            st.info(st.session_state.pop("aviso"))

    subidas = st.file_uploader(f"📸 Primero, sube fotos de la prenda (máximo {MAX_FOTOS})",
                               type=["jpg", "jpeg", "png", "webp"],
                               accept_multiple_files=True,
                               key=f"fotos_{st.session_state.ronda}")
    if len(subidas) > MAX_FOTOS:
        st.warning(f"Solo usaré las {MAX_FOTOS} primeras.")
    fotos = []
    columnas = st.columns(3)
    for i, archivo in enumerate(subidas[:MAX_FOTOS]):
        try:
            fotos.append((archivo.file_id, preparar_foto(archivo)))
            columnas[i % 3].image(fotos[-1][1], caption=f"Foto {i + 1}")
        except Exception:
            st.warning(f"No puedo abrir {archivo.name}.")

    if st.button("🧠 Analizar foto y rellenar los datos"):
        identificar_prenda_por_foto(fotos)
        st.rerun()

    analisis_visual = st.session_state.get("analisis_visual", {})
    if analisis_visual.get("error"):
        st.warning(analisis_visual["error"])
    elif analisis_visual:
        st.success("La IA ha analizado las fotos. Revisa los datos: el modelo puede ser una identificación probable.")
        st.write({k: v for k, v in analisis_visual.items()
                  if k not in ("busqueda_vinted", "busqueda_modelo_web") and v})
        busqueda_foto = analisis_visual.get("busqueda_vinted", "")
        busqueda_modelo = analisis_visual.get("busqueda_modelo_web", "")
        if busqueda_foto:
            st.link_button("Buscar prendas visualmente parecidas en Vinted",
                           "https://www.vinted.es/catalog?" + urlencode({"search_text": busqueda_foto, "order": "relevance"}))
        if busqueda_modelo:
            st.link_button("Buscar el posible modelo exacto en Google",
                           "https://www.google.com/search?" + urlencode({"q": busqueda_modelo}))

    col1, col2 = st.columns(2)
    marca = col1.text_input("Marca", key="marca")
    producto = col2.text_input("Nombre o modelo", key="producto")
    estado = st.text_input("Estado (nueva, poco uso, con manchas...)", key="estado")

    with st.expander("📋 Pegar un anuncio"):
        st.text_area("Texto del anuncio", key="anuncio")
        st.button("Rellenar con la IA", on_click=rellenar)
        if st.session_state.get("aviso"):
            st.info(st.session_state.pop("aviso"))

    with st.expander("🔗 Analizar un enlace de Vinted"):
        st.text_input("URL del anuncio", key="url_vinted", placeholder="https://www.vinted.es/items/...")
        if st.button("Leer datos del anuncio"):
            leer_url_vinted()
        datos_anuncio_url = st.session_state.get("datos_url_vinted", {})
        if datos_anuncio_url.get("error"):
            st.warning(datos_anuncio_url["error"])
            if datos_anuncio_url.get("url"):
                st.link_button("Abrir anuncio en Vinted", datos_anuncio_url["url"])
        elif datos_anuncio_url.get("titulo"):
            st.success("He podido leer información pública del anuncio.")
            st.write("**Título:**", datos_anuncio_url.get("titulo", "No disponible"))
            if datos_anuncio_url.get("descripcion"):
                st.write("**Descripción:**", datos_anuncio_url["descripcion"])
            identificacion_url = datos_anuncio_url.get("identificacion", {})
            if identificacion_url:
                st.write("**Identificación por foto del anuncio:**", identificacion_url)
            consulta_web = identificacion_url.get("busqueda_modelo_web") or datos_anuncio_url.get("titulo", "")
            st.link_button("Buscar esa prenda en Google",
                           "https://www.google.com/search?" + urlencode({"q": consulta_web}))
            st.caption("Se usa la información pública y, si Vinted deja acceder, su foto principal. No se puede garantizar el acceso a todos los datos ni identificar siempre el modelo exacto.")

with st.container():
    calcular = seccion("¿Cuánto ganas?", "calcular", "Calculadora", "El resultado cambia mientras escribes.")
    buscar = seccion("Encuentra prendas", "buscar", "Buscador", "Abre Vinted con tu búsqueda ya hecha.")
    chat = seccion("Pregunta a tu asesor", "asesor", "Inteligencia artificial", "Valora la prenda o escribe el anuncio.")
    historial = seccion("Tu inventario", "inventario", "Control", "Lo que has guardado y lo que has ganado.")
    resumen = historial.container()

    with calcular:
        datos_col, res_col = st.columns(2, gap="medium")
        with datos_col, st.container(key="tarjeta_numeros"):
            st.markdown("**Tus números**")
            st.button("🔎 Buscar precios similares en Vinted", on_click=comparar_precios_vinted)
            comparacion = st.session_state.get("comparacion_vinted", {})
            if comparacion.get("error"):
                st.warning(comparacion["error"])
                if comparacion.get("url"):
                    st.link_button("Abrir búsqueda en Vinted", comparacion["url"])
            elif comparacion.get("media"):
                st.success(
                    f"Media detectada: {comparacion['media']:.2f} € "
                    f"({comparacion['cantidad']} precios encontrados). "
                    "Se ha puesto en Venta estimada."
                )
                st.caption("La búsqueda puede usar la descripción obtenida de las fotos o del enlace. La lectura de precios no verifica que todos los anuncios sean realmente comparables ni que estén vendidos.")
            compra = st.number_input("Compra (€)", min_value=0.0, step=1.0, key="compra")
            venta = st.number_input("Venta estimada (€)", min_value=0.0, step=1.0, key="venta")
            gastos = st.number_input("Otros gastos (€)", min_value=0.0, step=0.5, key="gastos")
            minimo = st.number_input("Ganancia mínima (€)", min_value=0.0, value=8.0, step=1.0)

        coste = compra + gastos
        beneficio = venta - coste
        margen = beneficio / venta * 100 if venta > 0 else 0
        roi = f"{beneficio / coste * 100:.0f} %" if coste > 0 else "–"
        maximo = venta - gastos - minimo
        if venta == 0:
            clase, veredicto = "espera", "Pon el precio de venta"
        elif beneficio >= minimo:
            clase, veredicto = "si", "Cómprala"
        elif maximo > 0:
            clase, veredicto = "regatea", f"Regatea: no pagues más de {maximo:.2f} €"
        else:
            clase, veredicto = "no", "Pasa: no llegas a tu ganancia mínima"
        res_col.markdown(
            f'<div class="resultado"><div class="etiqueta">Beneficio estimado</div>'
            f'<div class="grande">{beneficio:.2f} €</div>'
            f'<div class="fila"><span>Ingresos</span><b>{venta:.2f} €</b></div>'
            f'<div class="fila"><span>Costes totales</span><b>{coste:.2f} €</b></div>'
            f'<div class="fila"><span>Margen sobre la venta</span><b>{margen:.0f} %</b></div>'
            f'<div class="fila"><span>Retorno (ROI)</span><b>{roi}</b></div>'
            f'<div class="veredicto {clase}">{veredicto}</div></div>',
            unsafe_allow_html=True)

        guardar_pulsado = st.button("Guardar en el historial")
        if guardar_pulsado and not (marca.strip() or producto.strip()):
            st.warning("Pon al menos la marca o el modelo.")
        elif guardar_pulsado:
            nueva = pd.DataFrame([[marca, producto, compra, venta, gastos,
                                   round(venta - compra - gastos, 2), False, None]],
                                 columns=COLUMNAS)
            anterior = cargar()
            datos = nueva if anterior.empty else pd.concat([anterior, nueva], ignore_index=True)
            if guardar(datos):
                st.success("Guardada.")

        with st.expander("Antes de comprar, revisa esto"):
            st.markdown("- Etiquetas, costuras y cremalleras\n"
                        "- Manchas, bolitas y zonas desgastadas\n"
                        "- Talla y medidas reales\n"
                        "- Precios de prendas parecidas")

    with buscar:
        texto = st.text_input("¿Qué buscas?", value=f"{marca} {producto}".strip())
        tope = st.number_input("Precio máximo (€, 0 = sin límite)", min_value=0.0, step=1.0)
        filtros = {"search_text": texto, "order": "newest_first"}
        if tope > 0:
            filtros["price_to"] = tope
        st.link_button("Ver anuncios en Vinted",
                       "https://www.vinted.es/catalog?" + urlencode(filtros))
        st.caption("Se abre Vinted con la búsqueda hecha. Cuando veas algo interesante, "
                   "pon sus datos arriba y sube una captura sin nombres ni caras.")

    with chat:
        mensaje = None
        a, b, c, d = st.columns(4)

        if a.button("Valorar prenda"):
            mensaje = VALORAR
        if b.button("Escribir anuncio"):
            mensaje = "Escribe el título y la descripción del anuncio para Vinted, sin inventar nada."
        if c.button("Nueva conversación"):
            st.session_state.chat = []
            st.session_state.anterior = None
            st.session_state.enviadas = []
            st.session_state["resultado_oportunidad"] = ""
        if d.button("Analizar oportunidad"):
            analizar_oportunidad(fotos)

        if st.session_state.get("resultado_oportunidad"):
            with st.expander("📊 Resultado del análisis de compra", expanded=True):
                st.markdown(st.session_state["resultado_oportunidad"])

        caja = st.container()
        escrito = st.chat_input("Escribe tu respuesta o pregunta")
        mensaje = escrito or mensaje

        with caja:
            for quien, texto_chat in st.session_state.chat:
                st.chat_message(quien).markdown(texto_chat)

            if mensaje:
                visible = "Valora esta prenda." if mensaje == VALORAR else mensaje
                st.chat_message("user").markdown(visible)
                datos_prenda = (f"Datos actuales: marca {marca}, modelo {producto}, "
                                f"estado {estado}, compra {compra} €, venta {venta} €, "
                                f"gastos {gastos} €.")
                entrada = [{"type": "text", "text": f"{datos_prenda}\n\n{mensaje}"}]
                nuevas = [(i, f) for i, f in fotos if i not in st.session_state.enviadas]
                for _, contenido in nuevas:
                    entrada.append({"type": "image",
                                    "data": base64.b64encode(contenido).decode(),
                                    "mime_type": "image/jpeg"})
                extra = {}
                if st.session_state.anterior:
                    extra["previous_interaction_id"] = st.session_state.anterior
                try:
                    with st.spinner("Pensando..."):
                        cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
                        respuesta = cliente.interactions.create(
                            model=MODELO, input=entrada,
                            system_instruction=INSTRUCCIONES, **extra)
                    st.chat_message("assistant").markdown(respuesta.output_text)
                    st.session_state.chat += [("user", visible),
                                              ("assistant", respuesta.output_text)]
                    st.session_state.anterior = respuesta.id
                    st.session_state.enviadas += [i for i, _ in nuevas]
                except Exception as error:
                    st.error(explicar(error))

    with historial:
        datos = cargar()
        if datos.empty:
            st.info("Todavía no has guardado ninguna prenda.")
        else:
            st.caption("Marca las vendidas, pon el precio real y pulsa Guardar cambios. "
                       "Para borrar una fila, selecciónala y pulsa Supr.")
            datos["Vendida"] = datos["Vendida"].astype(bool)
            datos["Precio real"] = pd.to_numeric(datos["Precio real"])
            editado = st.data_editor(
                datos, hide_index=True, num_rows="dynamic",
                disabled=["Beneficio previsto"])
            if st.button("Guardar cambios"):
                editado["Vendida"] = editado["Vendida"].eq(True)
                editado = editado.fillna({"Marca": "", "Producto": "", "Compra": 0,
                                          "Venta": 0, "Gastos": 0})
                editado["Beneficio previsto"] = (
                    editado["Venta"] - editado["Compra"] - editado["Gastos"]).round(2)
                if guardar(editado):
                    st.rerun()
            if (datos["Vendida"] & datos["Precio real"].isna()).any():
                st.warning("Hay prendas vendidas sin precio real: no cuentan en el total.")
            vendidas = datos[datos["Vendida"] & datos["Precio real"].notna()]
            ganado = (vendidas["Precio real"] - vendidas["Compra"] - vendidas["Gastos"]).sum()
            st.metric("Ganado de verdad", f"{ganado:.2f} €")

with resumen:
    datos = cargar()
    hechas = datos[datos["Vendida"] & datos["Precio real"].notna()]
    total = (hechas["Precio real"] - hechas["Compra"] - hechas["Gastos"]).sum()
    a, b, c = st.columns(3)
    a.metric("Prendas guardadas", len(datos))
    b.metric("Vendidas", int(datos["Vendida"].sum()))
    c.metric("Ganancia real", f"{total:.2f} €")

st.markdown('<div class="pie"><b>Resell SSI</b><br>Hecho en Elche · Las respuestas '
            'de la IA son orientativas</div>', unsafe_allow_html=True)
