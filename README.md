# Proyecto final — Ciencia de Datos con Olist

Notebook integral de clasificación para anticipar pedidos con riesgo de entrega tardía.

## Archivos

- `Proyecto_Final_Ciencia_de_Datos_Olist_Kevin_Pauwels.ipynb`: entrega principal.
- `requirements.txt`: dependencias reproducibles.
- `build_notebook.py`: generador del notebook para conservar una fuente editable.

## Datos esperados

El notebook usa los CSV originales ubicados en `../../Datos_Olist`. No modifica los archivos fuente.

## Ejecución

Desde la raíz del workspace:

```powershell
& 'diplomatura-data-science\.venv\Scripts\python.exe' -m jupyter nbconvert `
  --execute --to notebook --inplace `
  'diplomatura-data-science\proyecto_final_olist_ml\Proyecto_Final_Ciencia_de_Datos_Olist_Kevin_Pauwels.ipynb'
```

Para instalar dependencias en otro entorno:

```powershell
python -m pip install -r requirements.txt
```
