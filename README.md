
# Fine-Tuning con Phi-3 Mini y PeruMedQA

## Taller Sesión 1: Ingeniería de aplicaciones generativas

Este repositorio contiene el notebook de la actividad práctica del curso Ingeniería de aplicaciones generativas, donde se realiza un fine-tuning avanzado sobre el modelo Microsoft Phi-3 Mini 4K Instruct utilizando el benchmark médico PeruMedQA.

---

### Datos
- **Autor:** Alexander Chavez Cabana
- **Curso:** Ingeniería de aplicaciones generativas - Angelo Castillo

---

## Descripción técnica

El objetivo de este proyecto es adaptar el modelo Phi-3 Mini a preguntas de opción múltiple del ámbito médico peruano, empleando técnicas modernas de ajuste eficiente:

- **Cuantización 4-bit (BitsAndBytes):** Reduce el uso de memoria y acelera el entrenamiento en GPU.
- **LoRA (Low-Rank Adapters):** Permite entrenar solo el 0.33% de los parámetros, haciendo el proceso mucho más eficiente.
- **Entrenamiento supervisado (SFTTrainer):** Utiliza el dataset PeruMedQA, transformado a formato conversacional (user → assistant), donde el modelo responde con la opción correcta (A, B, C, D o E).

El fine-tuning se realizó en Google Colab Pro con GPU A100, aprovechando soporte nativo de bf16 y optimizaciones de memoria.

---

## Flujo del notebook

1. **Instalación de dependencias:**
	- Se instalan versiones específicas de transformers, peft, accelerate, trl, bitsandbytes, datasets, huggingface-hub, safetensors, pandas, matplotlib y numpy (ver celdas iniciales del notebook).
2. **Carga y cuantización del modelo base:**
	- Se utiliza `AutoModelForCausalLM` con configuración BitsAndBytes para cargar Phi-3 Mini en 4-bit.
3. **Aplicación de LoRA:**
	- Se configura y aplica LoRA sobre módulos clave del modelo, reduciendo drásticamente los parámetros entrenables.
4. **Preparación y formateo del dataset:**
	- El dataset PeruMedQA se descarga y transforma a formato conversacional compatible con los nuevos estándares de la librería trl.
5. **Tokenización y plantilla de chat:**
	- Se ajusta el tokenizer y se verifica la estructura de entrada/salida.
6. **Configuración y entrenamiento supervisado:**
	- Se define la configuración de entrenamiento (SFTConfig) y se ejecuta el fine-tuning con SFTTrainer.
7. **Evaluación y resultados:**
	- El modelo se evalúa sobre 20 preguntas de prueba, alcanzando un accuracy del 85%.
8. **Exportación:**
	- Se comprimen y descargan los pesos adaptados (LoRA adapters) para su reutilización.

---

## Resultados

- **Accuracy en test:** 85% (17/20 preguntas correctas)
- **Parámetros entrenables:** 12.58M (0.33% del total)
- **Tiempo de entrenamiento:** ≈ 51 minutos en GPU A100

El modelo fine-tuneado demuestra la viabilidad de adaptar LLMs compactos a tareas especializadas del sector salud peruano con recursos computacionales moderados.

---

## Archivos incluidos

- `Fine_Tuning_con_Phi_3_Mini_PeruMedQA_IAG.ipynb`: Notebook principal con todo el flujo explicado y comentado paso a paso.

---

## Notas y recomendaciones

- El dataset PeruMedQA se descarga automáticamente desde GitHub en el notebook.
- Se recomienda ejecutar el notebook en un entorno con GPU (idealmente A100) para tiempos razonables de entrenamiento.
- Las versiones de las librerías están especificadas en la primera celda del notebook.
- El código está comentado y estructurado para facilitar su adaptación a otros datasets o modelos.

---