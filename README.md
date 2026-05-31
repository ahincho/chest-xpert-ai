# Chest Xpert AI — Clasificador Multi-Etiqueta de Patologías Torácicas

Sistema de clasificación automática de 5 patologías en radiografías de tórax mediante Deep Learning, desarrollado con PyTorch y TorchXRayVision. Incluye notebook de entrenamiento, modelos exportados (PyTorch + ONNX) y diagramas de arquitectura.

**Resultado principal:** AUC = 0.869 [IC 95%: 0.844–0.893]

---

## Repositorios del proyecto

| Repositorio | Descripción |
|---|---|
| [`chest-xpert-ai`](https://github.com/ahincho/chest-xpert-ai) | Este repositorio — notebook, modelos y diagramas |
| [`chest-xpert-article`](https://github.com/ahincho/chest-xpert-article) | Artículo académico en LaTeX |
| [`chest-xpert-backend`](https://github.com/ahincho/chest-xpert-backend) | API REST con FastAPI + ONNX Runtime |
| [`chest-xpert-frontend`](https://github.com/ahincho/chest-xpert-frontend) | Aplicación web con Angular |

---

## Pipeline general

![Pipeline General](figures/01-pipeline-general.svg)

---

## Stack tecnológico

| Componente | Tecnología | Propósito |
|---|---|---|
| Framework | PyTorch 2.x | Entrenamiento y desarrollo del modelo |
| Backbone | TorchXRayVision | DenseNet121 preentrenado en 500k+ radiografías |
| Métricas | TorchMetrics | AUC-ROC multi-etiqueta (GPU-accelerated) |
| Exportación | ONNX + ONNX Runtime | Inferencia en producción (~50MB vs ~2GB PyTorch) |
| Tracking | Weights & Biases | Experimentos, sweeps y model registry |
| XAI | Grad-CAM | Mapas de calor para explicabilidad clínica |

---

## Dataset

**CheXpert** (Chest eXpert) — Stanford University, 2019.

- 224,316 radiografías de tórax de 65,240 pacientes
- Etiquetado automático mediante NLP sobre reportes radiológicos
- 5 patologías objetivo de la competencia oficial:

| Patología | Descripción | Urgencia clínica |
|---|---|---|
| Cardiomegaly | Corazón agrandado | Insuficiencia cardíaca |
| Edema | Líquido en pulmones | Emergencia respiratoria |
| Consolidation | Tejido pulmonar lleno de líquido | Neumonía activa |
| Atelectasis | Colapso parcial del pulmón | Intervención post-quirúrgica |
| Pleural Effusion | Líquido entre pulmón y pared torácica | Compresión pulmonar |

---

## Preparación de datos

![Preparación de Datos](figures/02-data-preparation.svg)

### Estrategia de manejo de incertidumbre

![Estrategias de Incertidumbre](figures/10-uncertainty-strategies.svg)

Se aplica la estrategia **U-Zeros** (reemplazar etiquetas inciertas -1 por 0), baseline conservadora del paper original. **Limitación reconocida:** U-Ones es superior para Atelectasis/Edema según Irvin et al. (2019).

### Filtrado de vistas

Solo vistas frontales (AP/PA): 191,027 muestras de entrenamiento, 202 de validación. Las vistas laterales (~15%) se eliminan para consistencia con el benchmark oficial.

---

## Arquitectura del modelo

![Arquitectura del Modelo](figures/03-model-architecture.svg)

- **Backbone**: DenseNet121 de TorchXRayVision (`densenet121-res224-all`), preentrenado en CheXpert + MIMIC-CXR + NIH (500k+ radiografías). Congelado durante entrenamiento.
- **Clasificador**: MLP 3 capas (1024→512→256→5) con ReLU y Dropout.
- **Salida**: Sigmoid independiente por clase (multi-label).

---

## Entrenamiento

![Bucle de Entrenamiento](figures/04-training-loop.svg)

| Parámetro | Valor |
|---|---|
| Optimizador | Adam (lr=0.001) |
| Loss | Binary Cross-Entropy |
| Métrica | MultilabelAUROC (macro) |
| Épocas máximas | 20 |
| Early Stopping | patience=5 |
| Batch size | 32 |
| GPU | NVIDIA A100-SXM4-40GB |

---

## Búsqueda de hiperparámetros

![Búsqueda de Hiperparámetros](figures/07-hyperparameter-search.svg)

W&B Sweeps con Grid Search: 3 learning rates × 3 épocas = 9 configuraciones. Mejor: `lr=0.001`, 5 épocas, AUC = 0.8745.

---

## Evaluación

![Pipeline de Evaluación](figures/06-evaluation-pipeline.svg)

| Métrica | Valor |
|---|---|
| AUC validación (backbone congelado) | **0.8690** [IC 95%: 0.8439–0.8931] |
| AUC validación (fine-tuned) | 0.8680 (sin mejora significativa) |
| AUC validación externa (NIH ChestX-ray14) | 0.7968 (caída 7.2%) |
| Mejor época | 6 (Early Stopping en época 11) |
| Mejora vs TensorFlow original | **+8.4%** (0.806 → 0.869) |

### Fairness

Auditoría de equidad con AUC desagregado por sexo. Gap detectado: 9.2% en Atelectasis (infradiagnóstico en mujeres), consistente con Seyyed-Kalantari et al. (2021).

### Explicabilidad

Grad-CAM verifica atención anatómica correcta en las 5 patologías. No se detectó shortcut learning.

### Validación externa

![Validación Externa](figures/12-external-validation.svg)

Evaluación contra NIH ChestX-ray14 (institución, equipo y población diferentes). Caída de 7.2% en AUC macro — domain shift moderado, aceptable para screening.

---

## Exportación a producción

![Exportación ONNX](figures/05-onnx-export.svg)

El modelo se exporta a ONNX con **normalización embebida** (prevención de training-serving skew). Acepta píxeles crudos [0, 255] directamente.

---

## Despliegue

![Flujo de Inferencia en Producción](figures/11-inference-production.svg)

![Arquitectura de Despliegue](figures/08-deployment-architecture.svg)

- **Frontend**: Angular — carga de radiografías y visualización de predicciones + Grad-CAM
- **Backend**: FastAPI — endpoints `/predict` (~20ms) y `/explain` (Grad-CAM)
- **Modelo**: ONNX Runtime (~50MB) sin dependencia de PyTorch

---

## Comparativa: TensorFlow vs PyTorch

![TensorFlow vs PyTorch](figures/09-tensorflow-vs-pytorch.svg)

El cambio de backbone de ImageNet a TorchXRayVision fue la mejora de mayor impacto: **+8.4% AUC** sin modificar la arquitectura del clasificador.

---

## Modelos disponibles

Los modelos entrenados están incluidos en este repositorio como respaldo. Útiles si no se tiene acceso a Google Colab Pro o a la GPU A100 utilizada durante el desarrollo.

| Archivo | Tipo | Entrada | Uso |
|---|---|---|---|
| `chest-xpert-densenet121-pytorch.pt` | PyTorch state_dict | Normalizado [-1024, 1024] | Reentrenamiento / fine-tuning |
| `chest-xpert-production-model.pt` | PyTorch state_dict | Píxeles crudos [0, 255] | Deploy con PyTorch |
| `chest-xpert-model.onnx` + `.onnx.data` | ONNX | Píxeles crudos [0, 255] | **Deploy en producción** |
| `chest-xpert-finetuned.pt` | PyTorch state_dict | Normalizado [-1024, 1024] | Fine-tuning (denseblock4) |
| `chest-xpert-finetuned.onnx` + `.onnx.data` | ONNX | Píxeles crudos [0, 255] | Deploy modelo fine-tuned |

### Uso rápido con ONNX Runtime

```python
import onnxruntime as ort
import numpy as np
from PIL import Image

session = ort.InferenceSession("models/chest-xpert-model.onnx")

img = Image.open("radiografia.jpg").convert('L').resize((224, 224))
img_array = np.array(img, dtype=np.float32)[None, None, :, :]  # (1, 1, 224, 224)

# No se necesita normalización — el modelo la hace internamente
predictions = session.run(['predictions'], {'image': img_array})[0][0]

classes = ['Cardiomegaly', 'Edema', 'Consolidation', 'Atelectasis', 'Pleural Effusion']
for name, prob in zip(classes, predictions):
    print(f"{name}: {prob:.4f} ({'POSITIVO' if prob > 0.5 else 'negativo'})")
```

---

## Estructura del repositorio

```
chest-xpert-ai/
├── notebooks/
│   ├── chest-xpert-pytorch.ipynb       # Notebook principal (PyTorch + TorchXRayVision)
│   └── chest-xpert-tensorflow.ipynb    # Notebook alternativo (TensorFlow baseline)
├── models/
│   ├── chest-xpert-densenet121-pytorch.pt   # Modelo PyTorch (reentrenamiento)
│   ├── chest-xpert-production-model.pt      # Modelo PyTorch (producción)
│   ├── chest-xpert-model.onnx               # Modelo ONNX (producción) ← usar este
│   ├── chest-xpert-model.onnx.data          # Datos externos del modelo ONNX
│   ├── chest-xpert-finetuned.pt             # Modelo fine-tuned (PyTorch)
│   ├── chest-xpert-finetuned.onnx           # Modelo fine-tuned (ONNX)
│   └── chest-xpert-finetuned.onnx.data      # Datos externos del fine-tuned ONNX
└── figures/
    ├── 01-pipeline-general.{mmd,svg}
    ├── 02-data-preparation.{mmd,svg}
    ├── 03-model-architecture.{mmd,svg}
    ├── 04-training-loop.{mmd,svg}
    ├── 05-onnx-export.{mmd,svg}
    ├── 06-evaluation-pipeline.{mmd,svg}
    ├── 07-hyperparameter-search.{mmd,svg}
    ├── 08-deployment-architecture.{mmd,svg}
    ├── 09-tensorflow-vs-pytorch.{mmd,svg}
    ├── 10-uncertainty-strategies.{mmd,svg}
    ├── 11-inference-production.{mmd,svg}
    ├── 12-external-validation.{mmd,svg}
    └── generate_plots.py
```

---

## Reproducibilidad

El notebook usa semilla fija (`RANDOM_SEED=42`), modo determinista de cuDNN y benchmark desactivado. Tiempo estimado de ejecución completa: ~15 min en A100, ~50 min en T4.

---

## Referencias

- Irvin, J., Rajpurkar, P., et al. (2019). *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison.* AAAI 2019.
- Cohen, J. P., et al. (2022). *TorchXRayVision: A library of chest X-ray datasets and models.* MIDL 2022.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
- Seyyed-Kalantari, L., et al. (2021). *Underdiagnosis bias of AI algorithms applied to chest radiographs.* Nature Medicine.
