
# Estimador de Propensión para Depósito a Plazo
### Alejandra Saldaña Rodríguez
---
 
Sistema de inferencia con regresión logística para predecir la propensión de un cliente a contratar un depósito a plazo, usando el dataset Bank Marketing (UCI).

Flujo implementado:
 
**Datos → Preprocesamiento → Entrenamiento → Persistencia → API → Inferencia → Frontend**

---

## Estructura del repo

```
project/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── inference.py
│   └── schemas.py
├── data/
│   └── bank-full.csv
├── docs/
│   ├── invalido.png
│   ├── rango.png
│   ├── valido.png
│   └── frontend.png
├── frontend/
│   ├── index.html
│   └── script.js
├── models/
│   └── bank_marketing_pipeline.joblib
├── training/
│   └── train.py
├── README.md
└── requirements.txt
```
 
---

## Cómo ejecutar
 
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python training/train.py
uvicorn app.main:app --reload
```
 
Luego abrir `frontend/index.html` en el navegador (con la API corriendo en `http://127.0.0.1:8000`).

---
 
## Variables utilizadas

**Numéricas:** `age`, `balance`, `campaign`  
**Categóricas:** `job`, `marital`, `education`, `housing`, `loan`  
**Variable objetivo:** `y` (`yes` / `no`)  

---

## Métricas del modelo
 
| Métrica | Valor |
|---|---|
| Accuracy | 0.6336 |
| Precision (yes) | 0.1879 |
| Recall (yes) | 0.6418 |
| F1-score (yes) | 0.2907 |

**Interpretación:**
 
La variable objetivo está desbalanceada. Aproximadamente 88% de los clientes son "no" y solo 12% son "yes". Por eso, no podemos tomar el accuracy por sí solo para entender si funciona el modelo. Esto es debido a que incluso si el modelo siempre predijera "no", tendría un 88% de accuracy sin en verdad aprendido a identificar a los clientes. El modelo tiene un accuracy del 63%, porque esta intentando detectar a los clientes "yes" en lugar de simplemente elegir a la clase mayoritaria.
 
La precision de 0.19 significa que, de cada 100 clientes que el modelo identifica como posibles compradores, solo 19 realmente contratan. Es una precisión baja y resulta en falsos positivos. Una de las razones para balancear el peso de las clases es para que el modelo le dé más importancia a la clase minoritaria y prediga más "yes".

El recall de 0.64 significa que el modelo logra detectar aproximadamente al 64% de los clientes que realmente terminan contratando. De cada 10 clientes que realmente tenían potencial, el modelo identifica alrededor de 6, por lo que esta métrica es importante para la solución
 
Para un banco, es preferible un recall alto aunque la precision baje, porque el costo de llamar a un cliente de más suele ser menor que el costo de perder a un cliente que sí iba a contratar. 
 
---

## Preguntas
 
**1. ¿Por qué el modelo se entrena fuera de la API y no dentro de `/predict`?**

El entrenamiento utiliza todo el dataset y puede tomar tiempo. Si se entrenara el modelo cada vez que alguien hace una solicitud a /predict, la API sería mucho más lenta y cada petición podría terminar utilizando un modelo diferente.
 
**2. ¿Por qué es importante usar en inferencia exactamente el mismo preprocesamiento que en entrenamiento?**
 
El modelo aprendió sus coeficientes usando datos transformados de una forma específica. Si en inferencia se transforma diferente, el modelo recibe datos con una forma distinta a la que aprendió lo que puede generar errores o predicciones sin sentido. 
 
**3. ¿Qué diferencia existe entre `predict()` y `predict_proba()` en este problema?**
 
predict() devuelve  la clase que el modelo considera más probable, en este caso 0 o 1. predict_proba() devuelve la probabilidad estimada para cada clase. 
 
**4. Si el modelo devuelve una probabilidad de 0.72, ¿qué significa ese valor y qué NO significa?**
 
Significa que, según los patrones aprendidos de clientes históricos con características similares, el modelo estima una probabilidad de 72% que el cliente pertenece a la clase "yes". No significa que hay un 72% de seguridad real sobre lo que en verdad va a hacer el cliente.
 
**5. ¿Por qué `duration` no debería utilizarse en este sistema si queremos predecir antes de contactar al cliente?**
 
`duration` es cuánto duró la llamada con el cliente, y ese dato no existe hasta después de haber hecho la llamada. El sistema necesita predecir la propensión antes de contactar al cliente, para decidir si vale la pena llamarlo o no. Si se incluyera `duration` sería usar información que no existe en el momento real de la predicción.
 
**6. ¿Qué ocurriría si mañana cambia la estructura de los datos enviados por el frontend?**
 
Si el frontend mandará datos de un tipo distinto o que estén incorrectos, Pydantic los rechazaría automáticamente con un error 422 antes de que lleguen al modelo. Si el cambio implica agregar o quitar variables que el modelo debe usar para realizar la predicción, se tendría que reentrenar el pipeline con esas columnas nuevas, porque el `ColumnTransformer` está definido específicamente sobre las columnas vistas durante el entrenamiento.
 
---

## Evidencia de funcionamiento
 
### Caso A — Inferencia válida
 
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "age": 54,
  "job": "technician",
  "marital": "married",
  "education": "secondary",
  "balance": 3200,
  "housing": "yes",
  "loan": "no",
  "campaign": 2
}'
```
 
Respuesta:
 
```json
{
  "prediction": "no",
  "probability": 0.3921,
  "classification": "Baja propensión"
}
```
 
![Caso válido](docs/valido.png)
 
### Caso B — Inferencia con error
 
**B.1 — Tipo de dato incorrecto** (`age` como texto en vez de número):
 
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "age": "hola",
  "job": "technician",
  "marital": "married",
  "education": "secondary",
  "balance": 3200,
  "housing": "yes",
  "loan": "no",
  "campaign": 2
}'
```
 
Respuesta:
 
```json
{
  "detail": [
    {
      "type": "int_parsing",
      "loc": ["body", "age"],
      "msg": "Input should be a valid integer, unable to parse string as an integer",
      "input": "hola"
    }
  ]
}
```
 
![Caso tipo incorrecto](docs/invalido.png)
 
**B.2 — Valor fuera de rango** (`age` negativo):
 
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "age": -10,
  "job": "technician",
  "marital": "married",
  "education": "secondary",
  "balance": 3200,
  "housing": "yes",
  "loan": "no",
  "campaign": 2
}'
```
 
Respuesta:
 
```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": ["body", "age"],
      "msg": "Input should be greater than or equal to 18",
      "input": -10,
      "ctx": { "ge": 18 }
    }
  ]
}
```
 
![Caso fuera de rango](docs/rango.png)
 
### Caso C — Frontend
 
El frontend captura los datos del formulario, llama a `POST /predict`, y muestra la probabilidad y clasificación devueltas por la API (el frontend no calcula nada por sí mismo).
 
![Frontend funcionando](docs/frontend.png)