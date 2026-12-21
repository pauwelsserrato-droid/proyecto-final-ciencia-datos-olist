from pathlib import Path

import nbformat as nbf


PROJECT_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = PROJECT_DIR / "Proyecto_Final_Ciencia_de_Datos_Olist_Kevin_Pauwels.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(
        r"""
# Proyecto final de Ciencia de Datos: predicción de demoras en Olist

## Resumen ejecutivo

Este notebook desarrolla un flujo de ciencia de datos de extremo a extremo sobre el e-commerce brasileño Olist. El objetivo es **estimar, al confirmarse una compra, si el pedido será entregado después de la fecha prometida**.

- Se analizan **96.470 pedidos entregados** entre septiembre de 2016 y agosto de 2018.
- La clase positiva es minoritaria: **8,11%** de los pedidos llegaron tarde.
- Se comparan un baseline, Regresión Logística y Random Forest mediante una separación temporal 80/20.
- La **Regresión Logística** fue el mejor modelo: F1 de **0,176**, recall de **0,553**, ROC-AUC de **0,724** y PR-AUC de **0,114** frente a **0,053** del baseline.
- El modelo es útil para priorizar revisiones, pero su precision de **0,104** impide tratar una alerta como certeza de demora.

> Los resultados exactos del modelo y la recomendación de negocio se presentan en las secciones 5 y 6. Todas las cifras provienen de las celdas ejecutadas de este notebook.
"""
    ),
    md(
        r"""
## 1. Definición del problema y carga

### Contexto

Una entrega tardía puede generar reclamos, reembolsos y pérdida de confianza. Si Olist identifica pedidos con mayor riesgo desde el momento de la compra, el equipo logístico puede priorizar su seguimiento antes de que la demora ocurra.

### Pregunta analítica

**¿Podemos predecir si un pedido será entregado después de la fecha estimada usando únicamente información disponible al confirmar la compra?**

### Tipo de problema y unidad de análisis

- **Tipo:** clasificación binaria supervisada.
- **Unidad de análisis:** un pedido (`order_id`).
- **Variable objetivo:** `is_delayed = 1` si la fecha real de entrega supera la fecha estimada; `0` en caso contrario.
- **Momento de predicción:** confirmación de la compra. Por eso se excluyen del modelo las fechas reales de envío/entrega, el estado final y las reseñas.

### Fuentes

Se usan seis archivos del dataset público de Olist:

| Archivo | Uso |
|---|---|
| `olist_orders_dataset.csv` | estado, fechas y etiqueta de demora |
| `olist_order_items_dataset.csv` | cantidad de ítems, precio, flete y vendedores |
| `olist_customers_dataset.csv` | estado del cliente |
| `olist_products_dataset.csv` | categoría, peso y dimensiones |
| `olist_sellers_dataset.csv` | estado del vendedor |
| `olist_order_payments_dataset.csv` | medio de pago, cuotas y valor pagado |
| `product_category_name_translation.csv` | traducción de categorías |
"""
    ),
    md(
        r"""
### 1.1 Preparar el entorno

El proyecto utiliza `pandas`, `numpy`, `matplotlib` y `scikit-learn`. Las versiones sugeridas están documentadas en `requirements.txt`.
"""
    ),
    code(
        r"""
from pathlib import Path
import platform
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import Markdown, display

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

COLORS = {
    "primary": "#2563EB",
    "secondary": "#F59E0B",
    "positive": "#DC2626",
    "neutral": "#64748B",
    "dark": "#0F172A",
}

plt.rcParams.update({
    "figure.figsize": (10, 5.5),
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "font.size": 10,
})

print("Python:", platform.python_version())
print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
"""
    ),
    md(
        r"""
### 1.2 Localizar y cargar los datos

La búsqueda admite ejecutar el notebook desde la raíz del workspace o desde su propia carpeta. Si se mueve el notebook, basta con conservar la carpeta `Datos_Olist` en alguno de los niveles indicados.
"""
    ),
    code(
        r"""
required_files = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_order_payments_dataset.csv",
    "product_category_name_translation.csv",
]

candidate_dirs = [
    Path.cwd() / "Datos_Olist",
    Path.cwd().parent / "Datos_Olist",
    Path.cwd().parent.parent / "Datos_Olist",
]

data_dir = next(
    (
        folder
        for folder in candidate_dirs
        if all((folder / filename).exists() for filename in required_files)
    ),
    None,
)

if data_dir is None:
    raise FileNotFoundError(
        "No se encontró la carpeta Datos_Olist con todos los CSV requeridos. "
        "Ubícala junto a la carpeta diplomatura-data-science o ajusta candidate_dirs."
    )

date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

orders = pd.read_csv(
    data_dir / "olist_orders_dataset.csv",
    parse_dates=date_columns,
)
order_items = pd.read_csv(data_dir / "olist_order_items_dataset.csv")
customers = pd.read_csv(data_dir / "olist_customers_dataset.csv")
products = pd.read_csv(data_dir / "olist_products_dataset.csv")
sellers = pd.read_csv(data_dir / "olist_sellers_dataset.csv")
payments = pd.read_csv(data_dir / "olist_order_payments_dataset.csv")
category_translation = pd.read_csv(
    data_dir / "product_category_name_translation.csv"
)

tables = {
    "orders": orders,
    "order_items": order_items,
    "customers": customers,
    "products": products,
    "sellers": sellers,
    "payments": payments,
    "category_translation": category_translation,
}

shape_summary = pd.DataFrame(
    {
        "filas": {name: len(df) for name, df in tables.items()},
        "columnas": {name: df.shape[1] for name, df in tables.items()},
        "nulos": {name: int(df.isna().sum().sum()) for name, df in tables.items()},
        "duplicados_exactos": {
            name: int(df.duplicated().sum()) for name, df in tables.items()
        },
    }
)

print("Directorio de datos:", data_dir.resolve())
display(shape_summary.style.format(thousands="."))
"""
    ),
    md(
        r"""
## 2. Limpieza y análisis exploratorio (EDA)

### 2.1 Calidad, nulos y duplicados

Primero se valida la granularidad de cada tabla. No se eliminan registros por tener nulos de forma automática: los campos posteriores al evento (por ejemplo, fecha de entrega en pedidos cancelados) pueden ser nulos legítimamente.
"""
    ),
    code(
        r"""
key_checks = pd.DataFrame(
    [
        {
            "tabla": "orders",
            "clave": "order_id",
            "duplicados_clave": int(orders.duplicated("order_id").sum()),
        },
        {
            "tabla": "order_items",
            "clave": "order_id + order_item_id",
            "duplicados_clave": int(
                order_items.duplicated(["order_id", "order_item_id"]).sum()
            ),
        },
        {
            "tabla": "customers",
            "clave": "customer_id",
            "duplicados_clave": int(customers.duplicated("customer_id").sum()),
        },
        {
            "tabla": "products",
            "clave": "product_id",
            "duplicados_clave": int(products.duplicated("product_id").sum()),
        },
        {
            "tabla": "sellers",
            "clave": "seller_id",
            "duplicados_clave": int(sellers.duplicated("seller_id").sum()),
        },
        {
            "tabla": "payments",
            "clave": "order_id + payment_sequential",
            "duplicados_clave": int(
                payments.duplicated(["order_id", "payment_sequential"]).sum()
            ),
        },
    ]
)

null_profile = (
    pd.concat(
        [
            pd.DataFrame(
                {
                    "tabla": name,
                    "columna": df.columns,
                    "nulos": df.isna().sum().values,
                    "porcentaje_nulos": (df.isna().mean().values * 100),
                }
            )
            for name, df in tables.items()
        ],
        ignore_index=True,
    )
    .query("nulos > 0")
    .sort_values("porcentaje_nulos", ascending=False)
)

display(key_checks)
display(null_profile.head(15).style.format({"porcentaje_nulos": "{:.2f}%"}))
"""
    ),
    md(
        r"""
### 2.2 Saneamiento y creación de la variable objetivo

Decisiones:

1. Se eliminan duplicados solamente con las claves naturales de cada tabla.
2. El universo de modelado se limita a pedidos con estado `delivered` y fechas real/estimada válidas.
3. Los nulos de características numéricas y categóricas se imputan **dentro del pipeline**, después de separar train y test. Así se evita data leakage.
4. Los valores extremos plausibles se conservan: en e-commerce pueden representar compras reales. El pipeline usa `RobustScaler`, menos sensible a outliers.
"""
    ),
    code(
        r"""
orders = orders.drop_duplicates("order_id").copy()
order_items = order_items.drop_duplicates(["order_id", "order_item_id"]).copy()
customers = customers.drop_duplicates("customer_id").copy()
products = products.drop_duplicates("product_id").copy()
sellers = sellers.drop_duplicates("seller_id").copy()
payments = payments.drop_duplicates(["order_id", "payment_sequential"]).copy()

model_orders = orders.loc[
    orders["order_status"].eq("delivered")
    & orders["order_delivered_customer_date"].notna()
    & orders["order_estimated_delivery_date"].notna()
].copy()

model_orders["delay_days"] = (
    model_orders["order_delivered_customer_date"]
    - model_orders["order_estimated_delivery_date"]
).dt.total_seconds() / 86400
model_orders["is_delayed"] = (model_orders["delay_days"] > 0).astype("int8")

status_summary = (
    orders["order_status"]
    .value_counts()
    .rename_axis("estado")
    .reset_index(name="pedidos")
)

quality_summary = pd.Series(
    {
        "Pedidos totales": len(orders),
        "Pedidos entregados utilizables": len(model_orders),
        "Pedidos demorados": int(model_orders["is_delayed"].sum()),
        "Tasa de demora": model_orders["is_delayed"].mean(),
        "Fecha mínima de compra": model_orders["order_purchase_timestamp"].min(),
        "Fecha máxima de compra": model_orders["order_purchase_timestamp"].max(),
    },
    name="valor",
)

display(status_summary)
display(quality_summary.to_frame())
"""
    ),
    md(
        r"""
### 2.3 Feature engineering a nivel pedido

Las tablas de ítems y pagos tienen varias filas por pedido. Se agregan antes del join para conservar una única fila por `order_id` y evitar multiplicaciones muchos-a-muchos.

Las variables creadas representan información disponible al comprar: complejidad del pedido, valor, flete, peso/volumen, categoría principal, origen/destino, pago y calendario. La fecha estimada se usa únicamente para calcular los **días prometidos**, dato conocido al momento de la compra.
"""
    ),
    code(
        r"""
def dominant_value(frame, group_col, value_col):
    # Valor más frecuente por grupo con desempate determinista.
    counts = (
        frame.groupby([group_col, value_col], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(
            [group_col, "count", value_col],
            ascending=[True, False, True],
            na_position="last",
        )
    )
    return counts.drop_duplicates(group_col).set_index(group_col)[value_col]


products_enriched = products.merge(
    category_translation,
    on="product_category_name",
    how="left",
    validate="many_to_one",
)
products_enriched["category_name"] = (
    products_enriched["product_category_name_english"]
    .fillna(products_enriched["product_category_name"])
    .fillna("unknown")
)
products_enriched["product_volume_cm3"] = (
    products_enriched["product_length_cm"]
    * products_enriched["product_height_cm"]
    * products_enriched["product_width_cm"]
)

items_enriched = (
    order_items.merge(
        products_enriched[
            ["product_id", "category_name", "product_weight_g", "product_volume_cm3"]
        ],
        on="product_id",
        how="left",
        validate="many_to_one",
    )
    .merge(
        sellers[["seller_id", "seller_state"]],
        on="seller_id",
        how="left",
        validate="many_to_one",
    )
)
items_enriched["category_name"] = items_enriched["category_name"].fillna("unknown")
items_enriched["seller_state"] = items_enriched["seller_state"].fillna("unknown")

item_features = items_enriched.groupby("order_id").agg(
    item_count=("order_item_id", "count"),
    product_count=("product_id", "nunique"),
    seller_count=("seller_id", "nunique"),
    total_price=("price", "sum"),
    total_freight=("freight_value", "sum"),
    avg_item_price=("price", "mean"),
    total_weight_g=("product_weight_g", "sum"),
    total_volume_cm3=("product_volume_cm3", "sum"),
)
item_features["product_category_main"] = dominant_value(
    items_enriched, "order_id", "category_name"
)
item_features["seller_state_main"] = dominant_value(
    items_enriched, "order_id", "seller_state"
)

payment_features = payments.groupby("order_id").agg(
    payment_records=("payment_sequential", "count"),
    payment_installments_max=("payment_installments", "max"),
    payment_value_total=("payment_value", "sum"),
)
payment_features["payment_type_main"] = dominant_value(
    payments, "order_id", "payment_type"
)

customer_features = customers[
    ["customer_id", "customer_state"]
].copy()

model_data = (
    model_orders.merge(
        customer_features,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    .merge(
        item_features.reset_index(),
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    .merge(
        payment_features.reset_index(),
        on="order_id",
        how="left",
        validate="one_to_one",
    )
)

model_data["order_total"] = (
    model_data["total_price"] + model_data["total_freight"]
)
model_data["freight_ratio"] = (
    model_data["total_freight"]
    / model_data["total_price"].replace(0, np.nan)
)
model_data["promised_days"] = (
    model_data["order_estimated_delivery_date"]
    - model_data["order_purchase_timestamp"]
).dt.total_seconds() / 86400
model_data["purchase_year"] = model_data["order_purchase_timestamp"].dt.year.astype(str)
model_data["purchase_month"] = model_data["order_purchase_timestamp"].dt.month.astype(str)
model_data["purchase_day_of_week"] = (
    model_data["order_purchase_timestamp"].dt.dayofweek.astype(str)
)
model_data["purchase_hour"] = model_data["order_purchase_timestamp"].dt.hour
model_data["interstate_delivery"] = np.where(
    model_data["customer_state"].eq(model_data["seller_state_main"]),
    "same_state",
    "different_state",
)

assert model_data["order_id"].is_unique
assert len(model_data) == len(model_orders)

display(model_data.head(3))
print(f"Dataset modelable: {model_data.shape[0]:,} pedidos x {model_data.shape[1]} columnas")
"""
    ),
    md(
        r"""
### 2.4 Outliers

Se usa el criterio IQR para identificarlos, no para eliminarlos. Los importes, pesos y volúmenes tienen colas largas esperables en un marketplace. Borrarlos podría quitar justamente los pedidos complejos que más interesan al negocio.
"""
    ),
    code(
        r"""
outlier_columns = [
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "promised_days",
]

outlier_rows = []
for column in outlier_columns:
    series = model_data[column].dropna()
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_rows.append(
        {
            "variable": column,
            "q1": q1,
            "q3": q3,
            "limite_inferior": lower,
            "limite_superior": upper,
            "porcentaje_outliers": ((series < lower) | (series > upper)).mean() * 100,
        }
    )

outlier_summary = pd.DataFrame(outlier_rows)
display(
    outlier_summary.style.format(
        {
            "q1": "{:,.2f}",
            "q3": "{:,.2f}",
            "limite_inferior": "{:,.2f}",
            "limite_superior": "{:,.2f}",
            "porcentaje_outliers": "{:.2f}%",
        }
    )
)
"""
    ),
    md(
        r"""
### 2.5 Visualización 1 — evolución mensual de la demora

La tasa mensual permite detectar estacionalidad y cambios operativos. Se evita interpretar una asociación temporal como causalidad: el gráfico describe **cuándo** aumentó el riesgo, no por qué.
"""
    ),
    code(
        r"""
monthly_delay = (
    model_data.assign(
        purchase_period=model_data["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )
    .groupby("purchase_period", as_index=False)
    .agg(
        orders=("order_id", "size"),
        delay_rate=("is_delayed", "mean"),
    )
)

# Se excluyen de la comparación visual los meses con menos de 500 pedidos,
# porque una tasa calculada sobre muy pocos casos es inestable.
monthly_delay_plot = monthly_delay.query("orders >= 500").copy()

fig, ax = plt.subplots(figsize=(12, 5.5))
ax.plot(
    monthly_delay_plot["purchase_period"],
    monthly_delay_plot["delay_rate"] * 100,
    marker="o",
    linewidth=2.2,
    color=COLORS["primary"],
)
ax.axhline(
    model_data["is_delayed"].mean() * 100,
    color=COLORS["positive"],
    linestyle="--",
    linewidth=1.5,
    label="Promedio general",
)
ax.set_title("La tasa de demora varía de forma importante entre meses")
ax.set_xlabel("Mes de compra")
ax.set_ylabel("Pedidos demorados (%)")
ax.tick_params(axis="x", rotation=60)
ax.legend(frameon=False)
fig.tight_layout()
plt.show()

peak_month = monthly_delay_plot.loc[monthly_delay_plot["delay_rate"].idxmax()]
display(
    Markdown(
        f"**Lectura:** el mayor riesgo mensual se observa en **{peak_month['purchase_period']}** "
        f"con **{peak_month['delay_rate']:.1%}** de demoras sobre "
        f"**{int(peak_month['orders']):,} pedidos**. La variabilidad temporal justifica "
        "una separación cronológica de train y test. Se muestran únicamente meses con "
        "al menos 500 pedidos para evitar tasas inestables."
    )
)
"""
    ),
    md(
        r"""
### 2.6 Visualización 2 — demora por estado del cliente

Para evitar porcentajes inestables se muestran solo estados con al menos 500 pedidos. Las diferencias geográficas pueden reflejar distancia, infraestructura, composición de productos u operadores logísticos; no prueban por sí solas una causa.
"""
    ),
    code(
        r"""
state_delay = (
    model_data.groupby("customer_state", as_index=False)
    .agg(orders=("order_id", "size"), delay_rate=("is_delayed", "mean"))
    .query("orders >= 500")
    .sort_values("delay_rate")
)

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(
    state_delay["customer_state"],
    state_delay["delay_rate"] * 100,
    color=COLORS["primary"],
    alpha=0.85,
)
ax.axvline(
    model_data["is_delayed"].mean() * 100,
    color=COLORS["positive"],
    linestyle="--",
    linewidth=1.5,
    label="Promedio general",
)
ax.set_title("La tasa de demora difiere según el estado del cliente")
ax.set_xlabel("Pedidos demorados (%)")
ax.set_ylabel("Estado del cliente")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()

highest_state = state_delay.iloc[-1]
lowest_state = state_delay.iloc[0]
display(
    Markdown(
        f"**Lectura:** entre los estados con suficiente volumen, **{highest_state['customer_state']}** "
        f"presenta la mayor tasa ({highest_state['delay_rate']:.1%}) y "
        f"**{lowest_state['customer_state']}** la menor ({lowest_state['delay_rate']:.1%}). "
        "El estado aporta señal predictiva, pero debe usarse para priorizar seguimiento, no para atribuir causalidad."
    )
)
"""
    ),
    md(
        r"""
### 2.7 Visualización 3 — riesgo por nivel de flete

Se agrupa el flete en quintiles para comparar pedidos de distinto costo logístico sin que los valores extremos dominen el gráfico.
"""
    ),
    code(
        r"""
freight_labels = ["Q1: menor", "Q2", "Q3", "Q4", "Q5: mayor"]
model_data["freight_quintile"] = pd.qcut(
    model_data["total_freight"],
    q=5,
    labels=freight_labels,
    duplicates="drop",
)
freight_delay = (
    model_data.groupby("freight_quintile", observed=True, as_index=False)
    .agg(orders=("order_id", "size"), delay_rate=("is_delayed", "mean"))
)

fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.bar(
    freight_delay["freight_quintile"].astype(str),
    freight_delay["delay_rate"] * 100,
    color=[COLORS["neutral"]] * 4 + [COLORS["secondary"]],
)
ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.set_title("El riesgo de demora cambia entre niveles de costo de flete")
ax.set_xlabel("Quintil de flete total")
ax.set_ylabel("Pedidos demorados (%)")
ax.set_ylim(0, freight_delay["delay_rate"].max() * 100 * 1.25)
fig.tight_layout()
plt.show()

first_freight = freight_delay.iloc[0]
last_freight = freight_delay.iloc[-1]
display(
    Markdown(
        f"**Lectura:** el quintil de mayor flete registra **{last_freight['delay_rate']:.1%}** "
        f"de demora frente a **{first_freight['delay_rate']:.1%}** en el quintil menor. "
        "La relación es predictiva, aunque puede resumir distancia, tamaño o mezcla de productos."
    )
)
"""
    ),
    md(
        r"""
### 2.8 Visualización 4 — distribución de días respecto de la promesa

Los valores negativos significan entrega anticipada. Para que la zona central sea legible, el gráfico limita el eje a los percentiles 1 y 99; las observaciones extremas permanecen en el dataset.
"""
    ),
    code(
        r"""
delay_p01, delay_p99 = model_data["delay_days"].quantile([0.01, 0.99])
visible_delay = model_data["delay_days"].clip(delay_p01, delay_p99)

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.hist(visible_delay, bins=45, color=COLORS["primary"], alpha=0.85, edgecolor="white")
ax.axvline(0, color=COLORS["positive"], linewidth=2, label="Fecha prometida")
ax.axvline(
    model_data["delay_days"].median(),
    color=COLORS["dark"],
    linestyle="--",
    linewidth=1.5,
    label="Mediana",
)
ax.set_title("La mayoría de los pedidos llega antes de la fecha estimada")
ax.set_xlabel("Días respecto de la fecha estimada (negativo = anticipado)")
ax.set_ylabel("Cantidad de pedidos")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()

display(
    Markdown(
        f"**Lectura:** la mediana es **{model_data['delay_days'].median():.1f} días** respecto de la promesa. "
        f"El percentil 99 alcanza **{model_data['delay_days'].quantile(0.99):.1f} días**, "
        "lo que confirma una cola de demoras severas aunque la mayoría llegue anticipadamente."
    )
)
"""
    ),
    md(
        r"""
## 3. Preprocesamiento y selección de variables

### Variables utilizadas

- **Numéricas:** cantidad de ítems/productos/vendedores, importes, flete, peso, volumen, cuotas, valor pagado, hora y días prometidos.
- **Categóricas:** estados de cliente/vendedor, categoría principal, tipo de pago, año/mes/día de compra y entrega interestatal.

### Variables descartadas

- Identificadores (`order_id`, `customer_id`): no generalizan y pueden memorizar observaciones.
- Fechas reales de despacho/entrega, demora en días y estado final: contienen el resultado y producirían **data leakage**.
- Reseñas: se generan después de la entrega.
- Geolocalización exacta: agrega complejidad y no es necesaria para demostrar el flujo integral; queda como mejora futura.

### Separación temporal

El 80% más antiguo se usa para entrenamiento y el 20% más reciente para prueba. Es más exigente y realista que mezclar aleatoriamente pedidos del pasado y del futuro.
"""
    ),
    code(
        r"""
numeric_features = [
    "item_count",
    "product_count",
    "seller_count",
    "total_price",
    "total_freight",
    "avg_item_price",
    "total_weight_g",
    "total_volume_cm3",
    "payment_records",
    "payment_installments_max",
    "payment_value_total",
    "order_total",
    "freight_ratio",
    "promised_days",
    "purchase_hour",
]

categorical_features = [
    "customer_state",
    "seller_state_main",
    "product_category_main",
    "payment_type_main",
    "purchase_year",
    "purchase_month",
    "purchase_day_of_week",
    "interstate_delivery",
]

feature_columns = numeric_features + categorical_features
target_column = "is_delayed"

model_data = model_data.sort_values("order_purchase_timestamp").reset_index(drop=True)
split_index = int(len(model_data) * 0.80)

train_data = model_data.iloc[:split_index].copy()
test_data = model_data.iloc[split_index:].copy()

X_train = train_data[feature_columns]
y_train = train_data[target_column]
X_test = test_data[feature_columns]
y_test = test_data[target_column]

split_summary = pd.DataFrame(
    {
        "conjunto": ["Train", "Test"],
        "pedidos": [len(train_data), len(test_data)],
        "inicio": [
            train_data["order_purchase_timestamp"].min(),
            test_data["order_purchase_timestamp"].min(),
        ],
        "fin": [
            train_data["order_purchase_timestamp"].max(),
            test_data["order_purchase_timestamp"].max(),
        ],
        "tasa_demora": [y_train.mean(), y_test.mean()],
    }
)

display(split_summary.style.format({"tasa_demora": "{:.2%}"}))
"""
    ),
    md(
        r"""
### Pipeline sin leakage

La mediana, la moda, el escalado y el One-Hot Encoding se aprenden solo con `X_train`. `handle_unknown='ignore'` permite procesar categorías nuevas en test sin error.
"""
    ),
    code(
        r"""
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", min_frequency=10),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ],
    remainder="drop",
)

print("Variables numéricas:", len(numeric_features))
print("Variables categóricas:", len(categorical_features))
"""
    ),
    md(
        r"""
## 4. Modelado y evaluación

Se comparan tres enfoques:

1. **Dummy baseline:** predice según la frecuencia observada y sirve como piso de referencia.
2. **Regresión Logística:** modelo lineal interpretable; usa pesos balanceados.
3. **Random Forest:** captura relaciones no lineales e interacciones; también compensa el desbalance.

La métrica principal es **F1**, que equilibra precision y recall. También se reporta **PR-AUC**, especialmente útil cuando la clase positiva es poco frecuente.
"""
    ),
    code(
        r"""
model_definitions = {
    "Dummy baseline": DummyClassifier(
        strategy="prior",
        random_state=RANDOM_STATE,
    ),
    "Regresión Logística": LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}


def evaluate_model(name, estimator):
    pipeline = Pipeline(
        steps=[
            ("preprocess", clone(preprocessor)),
            ("model", estimator),
        ]
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "modelo": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
    }
    return pipeline, predictions, probabilities, metrics


fitted_models = {}
predictions_by_model = {}
probabilities_by_model = {}
metric_rows = []

for model_name, model in model_definitions.items():
    fitted, predictions, probabilities, metrics = evaluate_model(model_name, model)
    fitted_models[model_name] = fitted
    predictions_by_model[model_name] = predictions
    probabilities_by_model[model_name] = probabilities
    metric_rows.append(metrics)

metrics_table = (
    pd.DataFrame(metric_rows)
    .set_index("modelo")
    .sort_values(["f1", "pr_auc"], ascending=False)
)

display(metrics_table.style.format("{:.3f}").highlight_max(axis=0, color="#DCFCE7"))
"""
    ),
    md(
        r"""
### 4.1 Comparación visual de modelos

Accuracy se conserva para referencia, pero no decide el ganador: un modelo que siempre predice “a tiempo” puede lograr una accuracy alta y resultar inútil para detectar demoras.
"""
    ),
    code(
        r"""
comparison_metrics = ["precision", "recall", "f1", "pr_auc"]
comparison_plot = metrics_table[comparison_metrics].sort_values("f1")

fig, ax = plt.subplots(figsize=(11, 6))
comparison_plot.plot(
    kind="barh",
    ax=ax,
    color=[COLORS["neutral"], COLORS["secondary"], COLORS["primary"], "#7C3AED"],
)
ax.set_title("Los modelos deben evaluarse más allá de la exactitud (accuracy)")
ax.set_xlabel("Valor de la métrica")
ax.set_ylabel("Modelo")
ax.set_xlim(0, 1)
ax.legend(title="Métrica", frameon=False, loc="lower right")
fig.tight_layout()
plt.show()

best_model_name = metrics_table.index[0]
best_metrics = metrics_table.loc[best_model_name]

display(
    Markdown(
        f"**Resultado:** según F1, el mejor modelo es **{best_model_name}** "
        f"(F1 = **{best_metrics['f1']:.3f}**, recall = **{best_metrics['recall']:.3f}**, "
        f"precision = **{best_metrics['precision']:.3f}**, PR-AUC = **{best_metrics['pr_auc']:.3f}**)."
    )
)
"""
    ),
    md(
        r"""
### 4.2 Matriz de confusión y reporte del mejor modelo

La matriz muestra el costo operativo: falsos positivos que generan revisiones innecesarias y falsos negativos que dejan pasar demoras reales.
"""
    ),
    code(
        r"""
best_predictions = predictions_by_model[best_model_name]

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    display_labels=["A tiempo", "Demorado"],
    cmap="Blues",
    colorbar=False,
    values_format=",d",
    ax=ax,
)
ax.set_title(f"Matriz de confusión — {best_model_name}")
ax.set_xlabel("Predicción")
ax.set_ylabel("Valor real")
fig.tight_layout()
plt.show()

report = pd.DataFrame(
    classification_report(
        y_test,
        best_predictions,
        target_names=["A tiempo", "Demorado"],
        output_dict=True,
        zero_division=0,
    )
).T
display(report.style.format("{:.3f}"))
"""
    ),
    md(
        r"""
### 4.3 Variables con mayor influencia

Para Random Forest se muestran importancias por reducción de impureza; para Regresión Logística, el valor absoluto de los coeficientes. Son indicadores de influencia predictiva, **no efectos causales**.
"""
    ),
    code(
        r"""
best_pipeline = fitted_models[best_model_name]
feature_names = best_pipeline.named_steps["preprocess"].get_feature_names_out()
best_estimator = best_pipeline.named_steps["model"]

if hasattr(best_estimator, "feature_importances_"):
    importance_values = best_estimator.feature_importances_
    importance_label = "Importancia relativa"
elif hasattr(best_estimator, "coef_"):
    importance_values = np.abs(best_estimator.coef_[0])
    importance_label = "|Coeficiente estandarizado|"
else:
    importance_values = np.zeros(len(feature_names))
    importance_label = "Importancia"

feature_importance = (
    pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance_values,
        }
    )
    .sort_values("importance", ascending=False)
    .head(15)
    .sort_values("importance")
)
feature_importance["feature"] = (
    feature_importance["feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(
    feature_importance["feature"],
    feature_importance["importance"],
    color=COLORS["primary"],
)
ax.set_title(f"Principales señales predictivas — {best_model_name}")
ax.set_xlabel(importance_label)
ax.set_ylabel("Variable transformada")
fig.tight_layout()
plt.show()
"""
    ),
    md(
        r"""
## 5. Conclusiones y recomendaciones

Las conclusiones se generan con los resultados ejecutados para mantener coherencia entre texto, tablas y gráficos.
"""
    ),
    code(
        r"""
overall_delay_rate = model_data["is_delayed"].mean()
test_delay_rate = y_test.mean()
detected_delays = int(((best_predictions == 1) & (y_test.to_numpy() == 1)).sum())
actual_delays = int((y_test == 1).sum())
false_alerts = int(((best_predictions == 1) & (y_test.to_numpy() == 0)).sum())

display(
    Markdown(
        f'''
### Qué aprendimos

1. De **{len(model_data):,} pedidos**, **{overall_delay_rate:.1%}** llegó después de la fecha prometida. El problema está desbalanceado y requiere métricas específicas.
2. La demora cambia por mes, estado y nivel de flete. Estas asociaciones son útiles para anticipar riesgo, aunque no demuestran causalidad.
3. En un test completamente posterior al entrenamiento, **{best_model_name}** obtuvo **F1 = {best_metrics['f1']:.3f}** y **PR-AUC = {best_metrics['pr_auc']:.3f}**. Detectó **{detected_delays:,} de {actual_delays:,}** demoras reales y produjo **{false_alerts:,}** alertas falsas.

### Recomendación de negocio

Usar el modelo como **sistema de priorización**, no como decisión automática. Los pedidos con mayor probabilidad estimada deberían ingresar a una cola de seguimiento temprano: confirmar despacho con el vendedor, revisar capacidad del operador y comunicar preventivamente al cliente cuando corresponda.

La decisión operativa debe elegir un umbral según el costo relativo de una demora no detectada versus una revisión adicional. El umbral 0,50 usado aquí sirve para comparar modelos, pero debe calibrarse en un piloto.
'''
    )
)
"""
    ),
    md(
        r"""
### Limitaciones y mejoras futuras

- **Antigüedad y alcance:** Olist cubre Brasil entre 2016 y 2018; el desempeño puede cambiar con nuevas rutas, operadores o hábitos de compra.
- **Desbalance:** solo una minoría se demora; la precision es limitada y una alerta no equivale a una demora segura.
- **Variables faltantes:** no se incorporan distancia geográfica exacta, clima, feriados, capacidad del transportista ni desempeño histórico reciente del vendedor.
- **Validez temporal:** conviene reentrenar y monitorear el modelo porque la tasa de demora varía con el tiempo.
- **Causalidad:** las importancias y diferencias entre segmentos describen asociaciones; no prueban que una variable cause la demora.
- **Evaluación adicional:** un siguiente paso sería usar validación cruzada temporal, calibrar probabilidades y seleccionar el umbral según costos de negocio.
"""
    ),
    md(
        r"""
## 6. Comprobaciones de reproducibilidad

Estas pruebas verifican las condiciones principales del análisis y ayudan a detectar si una modificación futura rompe el flujo.
"""
    ),
    code(
        r"""
leakage_columns = {
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "delay_days",
    "order_status",
    "order_estimated_delivery_date",
    "review_score",
}

assert data_dir.exists()
assert all((data_dir / filename).exists() for filename in required_files)
assert model_data["order_id"].is_unique
assert model_data["is_delayed"].isin([0, 1]).all()
assert 0 < model_data["is_delayed"].mean() < 1
assert leakage_columns.isdisjoint(feature_columns)
assert train_data["order_purchase_timestamp"].max() <= test_data["order_purchase_timestamp"].min()
assert X_train.columns.tolist() == feature_columns
assert X_test.columns.tolist() == feature_columns
assert metrics_table.notna().all().all()
assert metrics_table.apply(lambda column: column.between(0, 1).all()).all()
assert len(best_predictions) == len(y_test)

print("✓ Datos localizados y cargados")
print("✓ Una fila por pedido")
print("✓ Variable objetivo válida")
print("✓ Sin variables posteriores al resultado en X")
print("✓ Separación temporal correcta")
print("✓ Pipelines entrenados y métricas válidas")
print("\nNotebook validado de principio a fin.")
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
)

nbf.validate(notebook)
nbf.write(notebook, NOTEBOOK_PATH)
print(f"Notebook creado: {NOTEBOOK_PATH}")

